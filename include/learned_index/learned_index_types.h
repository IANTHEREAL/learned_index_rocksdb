#pragma once

#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace learned_index {

enum class ModelType : std::uint32_t {
  kLinear = 0,
  kNeuralNetwork = 1,
  kHybrid = 2,
};

ModelType ModelTypeFromString(const std::string& value);
std::string ModelTypeToString(ModelType type);

struct ModelMetadata {
  std::uint64_t training_samples = 0;
  double training_accuracy = 0.0;
  double validation_accuracy = 0.0;
  std::uint64_t training_timestamp = 0;
  std::uint64_t update_at = 0;
};

struct BlockPrediction {
  std::uint32_t block_index = 0;
  std::uint64_t predicted_start_key = 0;
  std::uint64_t predicted_end_key = 0;
  double confidence = 0.0;
};

struct LearnedIndexBlock {
  static constexpr std::uint32_t kMagicNumber = 0x4c494458;  // "LIDX"

  std::uint32_t magic_number = kMagicNumber;
  std::uint32_t version = 1;
  ModelType model_type = ModelType::kLinear;
  std::uint32_t feature_dimensions = 1;
  std::uint32_t parameter_count = 0;
  std::vector<double> parameters;
  ModelMetadata metadata;
  std::vector<BlockPrediction> block_predictions;
  std::uint32_t checksum = 0;

  void RefreshChecksum();
  [[nodiscard]] bool VerifyChecksum() const;
  [[nodiscard]] std::vector<std::uint8_t> Serialize() const;
  static LearnedIndexBlock Deserialize(const std::vector<std::uint8_t>& buffer);
};

struct PredictionResult {
  std::uint32_t level = 0;
  std::string sst_file;
  BlockPrediction block;
  double confidence = 0.0;
  bool fallback = true;
};

struct LevelPrediction {
  std::uint32_t level = 0;
  std::string sst_file;
  BlockPrediction block;
  double level_confidence = 0.0;
  bool fallback = true;
};

struct QueryPlan {
  std::uint32_t predicted_level = 0;
  std::string predicted_sst_file;
  BlockPrediction predicted_block;
  double overall_confidence = 0.0;
  bool fallback_to_traditional_index = true;
};

struct LevelLearnedIndexStats {
  std::uint32_t level = 0;
  std::uint64_t total_files = 0;
  std::uint64_t files_with_learned_index = 0;
  std::uint64_t total_queries = 0;
  std::uint64_t successful_predictions = 0;
  std::uint64_t fallback_queries = 0;
  double average_prediction_error = 0.0;
  std::uint64_t last_training_duration_ms = 0;
  std::uint64_t update_at = 0;
};

}  // namespace learned_index
