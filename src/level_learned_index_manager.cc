#include "learned_index/level_learned_index_manager.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace learned_index {
namespace {

constexpr std::size_t kDefaultBlockSize = 16 * 1024;

}  // namespace

LevelLearnedIndexManager::LevelLearnedIndexManager(
    std::uint32_t level, LSMLearnedIndexOptions options,
    std::shared_ptr<SSTLearnedIndexManager> sst_manager)
    : level_(level),
      options_(std::move(options)),
      sst_manager_(std::move(sst_manager)) {
  stats_.level = level_;
}

void LevelLearnedIndexManager::AddSSTFile(
    const std::string& file_name, const std::vector<std::uint64_t>& sorted_keys,
    std::size_t block_size_bytes) {
  if (sorted_keys.empty()) {
    return;
  }
  if (!options_.EnabledForLevel(level_)) {
    TrackFileMetadata(file_name, sorted_keys, block_size_bytes);
    return;
  }
  sst_manager_->RegisterSSTFile(level_, file_name, sorted_keys, block_size_bytes);
  TrackFileMetadata(file_name, sorted_keys, block_size_bytes);
}

void LevelLearnedIndexManager::RemoveSSTFile(const std::string& file_name) {
  if (sst_manager_) {
    sst_manager_->RemoveSSTFile(file_name);
  }
  LockGuard lock(mutex_);
  files_.erase(file_name);
  stats_.total_files = files_.size();
  stats_.files_with_learned_index =
      options_.EnabledForLevel(level_) ? files_.size() : 0;
}

LevelPrediction LevelLearnedIndexManager::Predict(std::uint64_t key) const {
  LevelPrediction candidate = PredictFromMetadata(key);
  candidate.level = level_;

  if (candidate.sst_file.empty()) {
    candidate.fallback = true;
    candidate.level_confidence = 0.0;
    candidate.block = {};
    RecordPredictionOutcome(false,
                            static_cast<double>(options_.max_prediction_error_bytes));
    return candidate;
  }

  auto prediction = sst_manager_->Predict(candidate.sst_file, key);
  if (!prediction) {
    candidate.fallback = true;
    candidate.level_confidence = 0.0;
    RecordPredictionOutcome(false,
                            static_cast<double>(options_.max_prediction_error_bytes));
    return candidate;
  }

  candidate.block = prediction->block;
  candidate.level_confidence =
      (candidate.level_confidence + prediction->confidence) / 2.0;
  candidate.fallback = prediction->fallback;

  double error = 0.0;
  if (candidate.block.predicted_start_key > candidate.block.predicted_end_key) {
    error = static_cast<double>(options_.max_prediction_error_bytes);
  } else if (key < candidate.block.predicted_start_key) {
    error =
        static_cast<double>(candidate.block.predicted_start_key - key);
  } else if (key > candidate.block.predicted_end_key) {
    error =
        static_cast<double>(key - candidate.block.predicted_end_key);
  }
  RecordPredictionOutcome(!candidate.fallback, error);
  return candidate;
}

void LevelLearnedIndexManager::OnCompaction(const CompactionEvent& event) {
  if (event.input_level == level_) {
    for (const auto& file : event.input_files) {
      RemoveSSTFile(file);
    }
  }
  if (event.output_level == level_) {
    for (const auto& file : event.output_files) {
      const auto sample_it = event.output_training_samples.find(file);
      if (sample_it == event.output_training_samples.end() ||
          sample_it->second.empty()) {
        continue;
      }
      std::size_t block_size = kDefaultBlockSize;
      if (auto size_it = event.output_block_sizes.find(file);
          size_it != event.output_block_sizes.end()) {
        block_size = size_it->second;
      }
      if (!sst_manager_->HasModel(file)) {
        sst_manager_->RegisterSSTFile(level_, file, sample_it->second, block_size);
      }
      TrackFileMetadata(file, sample_it->second, block_size);
    }
  }
}

LevelLearnedIndexStats LevelLearnedIndexManager::GetStats() const {
  ReadLock lock(mutex_);
  return stats_;
}

void LevelLearnedIndexManager::TrackFileMetadata(
    const std::string& file_name,
    const std::vector<std::uint64_t>& sorted_keys,
    std::size_t block_size_bytes) {
  TrackFileMetadata(file_name, sorted_keys.front(), sorted_keys.back(),
                    block_size_bytes);
  LockGuard lock(mutex_);
  stats_.last_training_duration_ms =
      static_cast<std::uint64_t>(sorted_keys.size());
}

void LevelLearnedIndexManager::TrackFileMetadata(const std::string& file_name,
                                                 std::uint64_t min_key,
                                                 std::uint64_t max_key,
                                                 std::size_t block_size_bytes) {
  LockGuard lock(mutex_);
  FileMetadata metadata;
  metadata.min_key = min_key;
  metadata.max_key = std::max(min_key, max_key);
  metadata.logical_size_bytes =
      block_size_bytes == 0 ? kDefaultBlockSize : block_size_bytes;
  files_[file_name] = metadata;
  stats_.total_files = files_.size();
  stats_.files_with_learned_index =
      options_.EnabledForLevel(level_) ? files_.size() : 0;
}

LevelPrediction LevelLearnedIndexManager::PredictFromMetadata(
    std::uint64_t key) const {
  LevelPrediction best;
  double best_distance = std::numeric_limits<double>::infinity();

  ReadLock lock(mutex_);
  for (const auto& [file, meta] : files_) {
    double distance = 0.0;
    if (key < meta.min_key) {
      distance = static_cast<double>(meta.min_key - key);
    } else if (key > meta.max_key) {
      distance = static_cast<double>(key - meta.max_key);
    }
    if (distance < best_distance) {
      best_distance = distance;
      best.sst_file = file;
      const double span =
          static_cast<double>(std::max<std::uint64_t>(1, meta.max_key - meta.min_key + 1));
      const double normalized_distance = std::min(1.0, distance / span);
      best.level_confidence = 1.0 - normalized_distance;
    }
  }

  if (best.sst_file.empty()) {
    best.fallback = true;
    best.level_confidence = 0.0;
  } else {
    best.fallback = false;
  }
  return best;
}

void LevelLearnedIndexManager::RecordPredictionOutcome(bool success,
                                                       double error) const {
  LockGuard lock(mutex_);
  stats_.total_queries += 1;
  if (success) {
    stats_.successful_predictions += 1;
  } else {
    stats_.fallback_queries += 1;
  }
  const double alpha = 0.1;
  stats_.average_prediction_error =
      (1.0 - alpha) * stats_.average_prediction_error + alpha * error;
}

}  // namespace learned_index
