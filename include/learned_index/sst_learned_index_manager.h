#pragma once

#include <memory>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include "learned_index/compaction.h"
#include "learned_index/learned_index_options.h"
#include "learned_index/learned_index_types.h"

namespace learned_index {

class SSTLearnedIndexManager {
 public:
  explicit SSTLearnedIndexManager(LSMLearnedIndexOptions options);

  struct SSTModel {
    LearnedIndexBlock block;
    std::size_t block_size_bytes = 0;
    std::uint64_t min_key = 0;
    std::uint64_t max_key = 0;
    std::uint32_t level = 0;
  };

  void RegisterSSTFile(std::uint32_t level, const std::string& file_name,
                       const std::vector<std::uint64_t>& sorted_keys,
                       std::size_t block_size_bytes);

  std::optional<PredictionResult> Predict(const std::string& file_name,
                                          std::uint64_t key) const;

  void RemoveSSTFile(const std::string& file_name);
  void UpdateWithCompaction(const CompactionEvent& event);
  bool HasModel(const std::string& file_name) const;
  SSTModel GetModel(const std::string& file_name) const;
  std::vector<std::string> GetTrackedFiles() const;

 private:
  using Mutex = std::shared_mutex;
  using LockGuard = std::unique_lock<Mutex>;
  using ReadLock = std::shared_lock<Mutex>;

  static LearnedIndexBlock BuildBlock(const std::vector<std::uint64_t>& keys,
                                      std::size_t block_size_bytes,
                                      ModelType model_type);
  ModelType ModelTypeForLevel(std::uint32_t level) const;

  double ComputeConfidence(std::uint64_t key, const SSTModel& model,
                           const BlockPrediction& block) const;

  LSMLearnedIndexOptions options_;
  mutable Mutex mutex_;
  std::unordered_map<std::string, SSTModel> models_;
};

}  // namespace learned_index
