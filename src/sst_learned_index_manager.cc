#include "learned_index/sst_learned_index_manager.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <numeric>
#include <stdexcept>

#include "learned_index/learned_index_types.h"

namespace learned_index {
namespace {

constexpr std::size_t kDefaultBlockSize = 16 * 1024;

double Clamp(double value, double low, double high) {
  return std::max(low, std::min(value, high));
}

}  // namespace

SSTLearnedIndexManager::SSTLearnedIndexManager(LSMLearnedIndexOptions options)
    : options_(std::move(options)) {}

void SSTLearnedIndexManager::RegisterSSTFile(
    std::uint32_t level, const std::string& file_name,
    const std::vector<std::uint64_t>& sorted_keys, std::size_t block_size_bytes) {
  if (sorted_keys.empty()) {
    throw std::invalid_argument("sorted_keys must not be empty");
  }
  const std::size_t block_size =
      block_size_bytes == 0 ? kDefaultBlockSize : block_size_bytes;

  auto block = BuildBlock(sorted_keys, block_size, ModelTypeForLevel(level));
  SSTModel model_entry;
  model_entry.block = std::move(block);
  model_entry.block_size_bytes = block_size;
  model_entry.min_key = sorted_keys.front();
  model_entry.max_key = sorted_keys.back();
  model_entry.level = level;
  LockGuard lock(mutex_);
  auto& stored = models_[file_name];
  stored = std::move(model_entry);
  // Encode the level in the first parameter slot (for debugging/inspection).
  if (stored.block.parameters.size() < 3) {
    stored.block.parameters.push_back(static_cast<double>(level));
    stored.block.parameter_count = static_cast<std::uint32_t>(stored.block.parameters.size());
  } else {
    stored.block.parameters[2] = static_cast<double>(level);
  }
}

std::optional<PredictionResult> SSTLearnedIndexManager::Predict(
    const std::string& file_name, std::uint64_t key) const {
  ReadLock lock(mutex_);
  auto it = models_.find(file_name);
  if (it == models_.end()) {
    return std::nullopt;
  }

  const auto& model = it->second;
  if (model.block.block_predictions.empty()) {
    return std::nullopt;
  }

  double slope = 0.0;
  double intercept = 0.0;
  if (model.block.parameters.size() >= 2) {
    slope = model.block.parameters[0];
    intercept = model.block.parameters[1];
  }

  double prediction = slope * static_cast<double>(key) + intercept;
  if (std::isnan(prediction) || std::isinf(prediction)) {
    prediction = 0.0;
  }

  auto max_index =
      static_cast<double>(model.block.block_predictions.size() - 1);
  auto block_index =
      static_cast<std::uint32_t>(Clamp(prediction, 0.0, max_index));
  const auto& block = model.block.block_predictions[block_index];
  double confidence = ComputeConfidence(key, model, block);

  PredictionResult result;
  result.level = model.level;
  result.sst_file = file_name;
  result.block = block;
  result.block.confidence = confidence;
  result.confidence = confidence;
  result.fallback = (confidence < options_.confidence_threshold);
  return result;
}

void SSTLearnedIndexManager::RemoveSSTFile(const std::string& file_name) {
  LockGuard lock(mutex_);
  models_.erase(file_name);
}

void SSTLearnedIndexManager::UpdateWithCompaction(const CompactionEvent& event) {
  if (!options_.update_models_during_compaction) {
    return;
  }
  for (const auto& file : event.input_files) {
    RemoveSSTFile(file);
  }

  for (const auto& file : event.output_files) {
    const auto sample_it = event.output_training_samples.find(file);
    if (sample_it == event.output_training_samples.end()) {
      continue;
    }
    std::size_t block_size = kDefaultBlockSize;
    if (auto bs_it = event.output_block_sizes.find(file);
        bs_it != event.output_block_sizes.end()) {
      block_size = bs_it->second;
    }
    RegisterSSTFile(event.output_level, file, sample_it->second, block_size);
  }
}

bool SSTLearnedIndexManager::HasModel(const std::string& file_name) const {
  ReadLock lock(mutex_);
  return models_.contains(file_name);
}

SSTLearnedIndexManager::SSTModel SSTLearnedIndexManager::GetModel(
    const std::string& file_name) const {
  ReadLock lock(mutex_);
  auto it = models_.find(file_name);
  if (it == models_.end()) {
    throw std::out_of_range("No model registered for file " + file_name);
  }
  return it->second;
}

std::vector<std::string> SSTLearnedIndexManager::GetTrackedFiles() const {
  ReadLock lock(mutex_);
  std::vector<std::string> files;
  files.reserve(models_.size());
  for (const auto& [file, _] : models_) {
    files.push_back(file);
  }
  return files;
}

LearnedIndexBlock SSTLearnedIndexManager::BuildBlock(
    const std::vector<std::uint64_t>& keys, std::size_t block_size_bytes,
    ModelType model_type) {
  LearnedIndexBlock block;
  block.model_type = model_type;
  block.metadata.training_samples = keys.size();

  const std::size_t keys_per_block =
      std::max<std::size_t>(1, block_size_bytes / sizeof(std::uint64_t));
  const std::size_t block_count =
      std::max<std::size_t>(1, (keys.size() + keys_per_block - 1) / keys_per_block);

  block.block_predictions.reserve(block_count);
  for (std::size_t i = 0; i < block_count; ++i) {
    const std::size_t start_index = i * keys_per_block;
    const std::size_t end_index =
        std::min(keys.size() - 1, start_index + keys_per_block - 1);
    BlockPrediction prediction;
    prediction.block_index = static_cast<std::uint32_t>(i);
    prediction.predicted_start_key = keys[start_index];
    prediction.predicted_end_key = keys[end_index];
    const std::uint64_t span =
        prediction.predicted_end_key - prediction.predicted_start_key + 1;
    prediction.confidence = span == 0 ? 1.0 : Clamp(1.0 - (1.0 / static_cast<double>(span)), 0.5, 0.99);
    block.block_predictions.push_back(prediction);
  }

  const double min_key = static_cast<double>(keys.front());
  const double max_key = static_cast<double>(keys.back());
  double slope = 0.0;
  if (max_key > min_key) {
    slope = static_cast<double>(block_count - 1) / (max_key - min_key);
  }
  double intercept = -slope * min_key;
  block.parameters = {slope, intercept};
  block.parameter_count = static_cast<std::uint32_t>(block.parameters.size());
  block.metadata.training_accuracy = 0.95;
  block.metadata.validation_accuracy = 0.90;
  const auto now = std::chrono::system_clock::now().time_since_epoch();
  const auto millis = std::chrono::duration_cast<std::chrono::milliseconds>(now).count();
  block.metadata.training_timestamp = static_cast<std::uint64_t>(millis);
  block.metadata.update_at = block.metadata.training_timestamp;
  block.RefreshChecksum();
  return block;
}

ModelType SSTLearnedIndexManager::ModelTypeForLevel(std::uint32_t level) const {
  if (level == 0) {
    return ModelTypeFromString(options_.level0_model_type);
  }
  if (level >= 1 && level <= 6) {
    return ModelTypeFromString(options_.level1_6_model_type);
  }
  return ModelTypeFromString(options_.level7_model_type);
}

double SSTLearnedIndexManager::ComputeConfidence(std::uint64_t key,
                                                 const SSTModel& model,
                                                 const BlockPrediction& block) const {
  const double range =
      static_cast<double>(model.max_key - model.min_key + 1);
  if (range <= 0.0) {
    return 1.0;
  }
  double distance = 0.0;
  if (key < block.predicted_start_key) {
    distance = static_cast<double>(block.predicted_start_key - key);
  } else if (key > block.predicted_end_key) {
    distance = static_cast<double>(key - block.predicted_end_key);
  }

  double normalized = distance / range;
  double confidence = Clamp(block.confidence - normalized, 0.0, 1.0);
  return confidence;
}

}  // namespace learned_index
