#pragma once

#include <memory>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include "learned_index/compaction.h"
#include "learned_index/learned_index_options.h"
#include "learned_index/learned_index_types.h"
#include "learned_index/sst_learned_index_manager.h"

namespace learned_index {

class LevelLearnedIndexManager {
 public:
  LevelLearnedIndexManager(std::uint32_t level, LSMLearnedIndexOptions options,
                           std::shared_ptr<SSTLearnedIndexManager> sst_manager);

  void AddSSTFile(const std::string& file_name,
                  const std::vector<std::uint64_t>& sorted_keys,
                  std::size_t block_size_bytes);
  void RemoveSSTFile(const std::string& file_name);
  LevelPrediction Predict(std::uint64_t key) const;
  void OnCompaction(const CompactionEvent& event);
  LevelLearnedIndexStats GetStats() const;
  std::uint32_t level() const { return level_; }

 private:
  struct FileMetadata {
    std::uint64_t min_key = 0;
    std::uint64_t max_key = 0;
    std::size_t logical_size_bytes = 0;
  };

  using Mutex = std::shared_mutex;
  using LockGuard = std::unique_lock<Mutex>;
  using ReadLock = std::shared_lock<Mutex>;

  void TrackFileMetadata(const std::string& file_name,
                         const std::vector<std::uint64_t>& sorted_keys,
                         std::size_t block_size_bytes);
  void TrackFileMetadata(const std::string& file_name,
                         std::uint64_t min_key, std::uint64_t max_key,
                         std::size_t block_size_bytes);
  LevelPrediction PredictFromMetadata(std::uint64_t key) const;
  void RecordPredictionOutcome(bool success, double error) const;

  std::uint32_t level_;
  LSMLearnedIndexOptions options_;
  std::shared_ptr<SSTLearnedIndexManager> sst_manager_;
  mutable Mutex mutex_;
  std::unordered_map<std::string, FileMetadata> files_;
  mutable LevelLearnedIndexStats stats_;
};

}  // namespace learned_index
