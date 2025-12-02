#pragma once

#include <memory>
#include <string>
#include <vector>

#include "learned_index/compaction.h"
#include "learned_index/global_learned_index_manager.h"

namespace learned_index {

struct RocksDBQueryPlan {
  QueryPlan learned;
  std::vector<std::string> execution_hints;
};

class LearnedIndexQueryEngine {
 public:
  explicit LearnedIndexQueryEngine(
      std::shared_ptr<GlobalLearnedIndexManager> manager);

  RocksDBQueryPlan BuildGetPlan(std::uint64_t internal_key);
  void OnCompaction(const CompactionEvent& event);

 private:
  std::shared_ptr<GlobalLearnedIndexManager> manager_;
};

class MockRocksDB {
 public:
  explicit MockRocksDB(std::shared_ptr<LearnedIndexQueryEngine> engine);

  std::string Get(std::uint64_t key);
  void SimulateCompaction(const CompactionEvent& event);
  const std::vector<std::string>& executed_steps() const { return executed_steps_; }

 private:
  std::shared_ptr<LearnedIndexQueryEngine> engine_;
  std::vector<std::string> executed_steps_;
};

}  // namespace learned_index
