#pragma once

#include <memory>
#include <mutex>
#include <shared_mutex>
#include <vector>

#include "learned_index/compaction.h"
#include "learned_index/learned_index_options.h"
#include "learned_index/learned_index_types.h"
#include "learned_index/level_learned_index_manager.h"

namespace learned_index {

class GlobalLearnedIndexManager {
 public:
  explicit GlobalLearnedIndexManager(LSMLearnedIndexOptions options);

  void RegisterLevelManager(
      const std::shared_ptr<LevelLearnedIndexManager>& manager);

  QueryPlan Predict(std::uint64_t key) const;
  void OnCompaction(const CompactionEvent& event);
  std::vector<LevelLearnedIndexStats> CollectStats() const;
  std::size_t LevelCount() const;

 private:
  using Mutex = std::shared_mutex;
  using ReadLock = std::shared_lock<Mutex>;
  using LockGuard = std::unique_lock<Mutex>;

  LSMLearnedIndexOptions options_;
  std::vector<std::shared_ptr<LevelLearnedIndexManager>> level_managers_;
  mutable Mutex mutex_;
};

}  // namespace learned_index
