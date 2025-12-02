#include "learned_index/rocksdb_integration.h"

#include <sstream>

namespace learned_index {

LearnedIndexQueryEngine::LearnedIndexQueryEngine(
    std::shared_ptr<GlobalLearnedIndexManager> manager)
    : manager_(std::move(manager)) {}

RocksDBQueryPlan LearnedIndexQueryEngine::BuildGetPlan(std::uint64_t internal_key) {
  RocksDBQueryPlan plan;
  if (!manager_) {
    return plan;
  }
  plan.learned = manager_->Predict(internal_key);
  std::ostringstream oss;
  if (plan.learned.fallback_to_traditional_index ||
      plan.learned.predicted_sst_file.empty()) {
    oss << "fallback:binary-search";
    plan.execution_hints.push_back(oss.str());
  } else {
    oss << "seek:L" << plan.learned.predicted_level << ":"
        << plan.learned.predicted_sst_file
        << ":block#" << plan.learned.predicted_block.block_index;
    plan.execution_hints.push_back(oss.str());
    if (plan.learned.overall_confidence < 0.8) {
      plan.execution_hints.push_back("validate-with-traditional-index");
    }
  }
  return plan;
}

void LearnedIndexQueryEngine::OnCompaction(const CompactionEvent& event) {
  if (manager_) {
    manager_->OnCompaction(event);
  }
}

MockRocksDB::MockRocksDB(std::shared_ptr<LearnedIndexQueryEngine> engine)
    : engine_(std::move(engine)) {}

std::string MockRocksDB::Get(std::uint64_t key) {
  if (!engine_) {
    return "engine-missing";
  }
  auto plan = engine_->BuildGetPlan(key);
  executed_steps_.insert(executed_steps_.end(), plan.execution_hints.begin(),
                         plan.execution_hints.end());
  if (plan.learned.fallback_to_traditional_index ||
      plan.learned.predicted_sst_file.empty()) {
    return "fallback-result";
  }
  std::ostringstream oss;
  oss << "level-" << plan.learned.predicted_level << ":"
      << plan.learned.predicted_sst_file << ":block-"
      << plan.learned.predicted_block.block_index;
  return oss.str();
}

void MockRocksDB::SimulateCompaction(const CompactionEvent& event) {
  if (engine_) {
    engine_->OnCompaction(event);
  }
}

}  // namespace learned_index
