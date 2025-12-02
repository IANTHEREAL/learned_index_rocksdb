#include <gtest/gtest.h>

#include <memory>
#include <string>
#include <vector>

#include "learned_index/compaction.h"
#include "learned_index/global_learned_index_manager.h"
#include "learned_index/learned_index_options.h"
#include "learned_index/learned_index_types.h"
#include "learned_index/level_learned_index_manager.h"
#include "learned_index/rocksdb_integration.h"
#include "learned_index/sst_learned_index_manager.h"

namespace learned_index {
namespace {

std::vector<std::uint64_t> GenerateKeys(std::uint64_t start, std::size_t count,
                                        std::uint64_t step) {
  std::vector<std::uint64_t> keys;
  keys.reserve(count);
  for (std::size_t i = 0; i < count; ++i) {
    keys.push_back(start + static_cast<std::uint64_t>(i) * step);
  }
  return keys;
}

TEST(LearnedIndexTypesTest, SerializationRoundTrip) {
  LearnedIndexBlock block;
  block.model_type = ModelType::kLinear;
  block.parameters = {1.5, -0.25};
  block.parameter_count = 2;
  block.metadata.training_samples = 512;
  block.metadata.training_accuracy = 0.97;
  block.metadata.validation_accuracy = 0.93;
  block.metadata.training_timestamp = 12345;
  block.metadata.update_at = 12350;
  block.block_predictions.push_back(
      BlockPrediction{0, 0, 1000, 0.95});
  block.block_predictions.push_back(
      BlockPrediction{1, 1001, 2000, 0.90});

  auto bytes = block.Serialize();
  auto decoded = LearnedIndexBlock::Deserialize(bytes);

  EXPECT_EQ(decoded.parameters.size(), block.parameters.size());
  EXPECT_EQ(decoded.block_predictions.size(), block.block_predictions.size());
  EXPECT_NEAR(decoded.parameters[0], block.parameters[0], 1e-9);
  EXPECT_TRUE(decoded.VerifyChecksum());
}

TEST(SSTLearnedIndexManagerTest, PredictsBlockWithHighConfidence) {
  auto options = LSMLearnedIndexOptions::Default();
  SSTLearnedIndexManager manager(options);
  auto keys = GenerateKeys(/*start=*/0, /*count=*/1024, /*step=*/16);

  manager.RegisterSSTFile(/*level=*/1, "00001.sst", keys, 4096);
  constexpr std::uint64_t target_key = 4096;
  auto result = manager.Predict("00001.sst", /*key=*/target_key);
  ASSERT_TRUE(result.has_value());
  EXPECT_FALSE(result->fallback);
  EXPECT_GE(result->confidence, options.confidence_threshold);
  EXPECT_LE(result->block.predicted_start_key, target_key);
  EXPECT_GE(result->block.predicted_end_key, target_key);
}

TEST(LevelLearnedIndexManagerTest, ChoosesCorrectFile) {
  auto options = LSMLearnedIndexOptions::Default();
  auto sst_manager = std::make_shared<SSTLearnedIndexManager>(options);
  LevelLearnedIndexManager manager(/*level=*/1, options, sst_manager);

  manager.AddSSTFile("L1_A.sst", GenerateKeys(0, 256, 4), 4096);
  manager.AddSSTFile("L1_B.sst", GenerateKeys(10000, 256, 4), 4096);

  auto prediction = manager.Predict(10100);
  EXPECT_EQ(prediction.sst_file, "L1_B.sst");
  EXPECT_FALSE(prediction.fallback);
}

TEST(GlobalLearnedIndexManagerTest, RoutesAcrossLevels) {
  auto options = LSMLearnedIndexOptions::Default();
  auto sst_manager = std::make_shared<SSTLearnedIndexManager>(options);

  auto level1 = std::make_shared<LevelLearnedIndexManager>(1, options, sst_manager);
  auto level7 = std::make_shared<LevelLearnedIndexManager>(7, options, sst_manager);

  level1->AddSSTFile("L1_A.sst", GenerateKeys(0, 512, 4), 4096);
  level7->AddSSTFile("L7_Z.sst", GenerateKeys(200000, 1024, 4), 4096);

  GlobalLearnedIndexManager global(options);
  global.RegisterLevelManager(level1);
  global.RegisterLevelManager(level7);

  auto plan = global.Predict(200640);
  EXPECT_EQ(plan.predicted_level, 7u);
  EXPECT_EQ(plan.predicted_sst_file, "L7_Z.sst");
}

TEST(GlobalLearnedIndexManagerTest, CompactionUpdatesModels) {
  auto options = LSMLearnedIndexOptions::Default();
  auto sst_manager = std::make_shared<SSTLearnedIndexManager>(options);

  auto level1 = std::make_shared<LevelLearnedIndexManager>(1, options, sst_manager);
  auto level2 = std::make_shared<LevelLearnedIndexManager>(2, options, sst_manager);

  level1->AddSSTFile("L1_A.sst", GenerateKeys(0, 256, 4), 4096);

  GlobalLearnedIndexManager global(options);
  global.RegisterLevelManager(level1);
  global.RegisterLevelManager(level2);

  CompactionEvent event;
  event.input_level = 1;
  event.output_level = 2;
  event.input_files = {"L1_A.sst"};
  event.output_files = {"L2_A.sst"};
  event.output_training_samples["L2_A.sst"] = GenerateKeys(5000, 256, 4);
  event.output_block_sizes["L2_A.sst"] = 4096;

  sst_manager->UpdateWithCompaction(event);
  global.OnCompaction(event);

  auto plan = global.Predict(5200);
  EXPECT_EQ(plan.predicted_level, 2u);
  EXPECT_EQ(plan.predicted_sst_file, "L2_A.sst");
}

TEST(RocksDBIntegrationTest, QueryEngineProducesHints) {
  auto options = LSMLearnedIndexOptions::Default();
  auto sst_manager = std::make_shared<SSTLearnedIndexManager>(options);

  auto level1 = std::make_shared<LevelLearnedIndexManager>(1, options, sst_manager);
  level1->AddSSTFile("L1_A.sst", GenerateKeys(0, 512, 4), 4096);

  auto global = std::make_shared<GlobalLearnedIndexManager>(options);
  global->RegisterLevelManager(level1);

  auto engine = std::make_shared<LearnedIndexQueryEngine>(global);
  MockRocksDB db(engine);

  const auto plan = engine->BuildGetPlan(600);
  ASSERT_FALSE(plan.learned.predicted_sst_file.empty());
  ASSERT_FALSE(plan.execution_hints.empty());
  EXPECT_NE(plan.execution_hints[0].find("seek"), std::string::npos);

  auto result = db.Get(600);
  EXPECT_NE(result.find("level-1"), std::string::npos);
  EXPECT_FALSE(db.executed_steps().empty());
}

}  // namespace
}  // namespace learned_index
