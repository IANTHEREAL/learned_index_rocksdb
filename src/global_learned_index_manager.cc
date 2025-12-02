#include "learned_index/global_learned_index_manager.h"

#include <algorithm>

namespace learned_index {

GlobalLearnedIndexManager::GlobalLearnedIndexManager(
    LSMLearnedIndexOptions options)
    : options_(std::move(options)) {}

void GlobalLearnedIndexManager::RegisterLevelManager(
    const std::shared_ptr<LevelLearnedIndexManager>& manager) {
  LockGuard lock(mutex_);
  level_managers_.push_back(manager);
  std::sort(level_managers_.begin(), level_managers_.end(),
            [](const std::shared_ptr<LevelLearnedIndexManager>& lhs,
               const std::shared_ptr<LevelLearnedIndexManager>& rhs) {
              return lhs->level() < rhs->level();
            });
}

QueryPlan GlobalLearnedIndexManager::Predict(std::uint64_t key) const {
  QueryPlan plan;
  plan.fallback_to_traditional_index = true;

  ReadLock lock(mutex_);
  double best_confidence = -1.0;
  for (const auto& manager : level_managers_) {
    if (!options_.EnabledForLevel(static_cast<int>(manager->level()))) {
      continue;
    }
    auto prediction = manager->Predict(key);
    double confidence = prediction.level_confidence;
    if (confidence > best_confidence) {
      best_confidence = confidence;
      plan.predicted_level = prediction.level;
      plan.predicted_sst_file = prediction.sst_file;
      plan.predicted_block = prediction.block;
      plan.overall_confidence = confidence;
      plan.fallback_to_traditional_index = prediction.fallback;
    }
  }
  return plan;
}

void GlobalLearnedIndexManager::OnCompaction(const CompactionEvent& event) {
  ReadLock lock(mutex_);
  for (const auto& manager : level_managers_) {
    manager->OnCompaction(event);
  }
}

std::vector<LevelLearnedIndexStats> GlobalLearnedIndexManager::CollectStats() const {
  ReadLock lock(mutex_);
  std::vector<LevelLearnedIndexStats> stats;
  stats.reserve(level_managers_.size());
  for (const auto& manager : level_managers_) {
    stats.push_back(manager->GetStats());
  }
  return stats;
}

std::size_t GlobalLearnedIndexManager::LevelCount() const {
  ReadLock lock(mutex_);
  return level_managers_.size();
}

}  // namespace learned_index
