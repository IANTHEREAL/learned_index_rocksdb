#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace learned_index {

struct LSMLearnedIndexOptions {
  // Enable learned indexes for specific LSM levels.
  bool enable_for_level0 = false;
  bool enable_for_level1_6 = true;
  bool enable_for_level7 = true;

  // Model selection knobs.
  std::string level0_model_type = "linear";
  std::string level1_6_model_type = "neural_net";
  std::string level7_model_type = "neural_net";

  // SST file integration options.
  bool embed_models_in_sst = true;
  bool cache_sst_models = true;
  std::size_t max_sst_cache_size = 1000;

  // Compaction behaviour.
  bool update_models_during_compaction = true;
  bool incremental_model_updates = true;
  std::uint64_t model_update_batch_size = 1000;

  // Prediction knobs.
  double confidence_threshold = 0.8;
  std::uint64_t max_prediction_error_bytes = 4096;
  bool enable_batch_predictions = true;
  std::size_t max_batch_size = 100;

  double level_zero_overlap_tolerance = 0.15;
  std::uint64_t update_at = 0;

  [[nodiscard]] bool EnabledForLevel(int level) const;
  void Validate() const;
  static LSMLearnedIndexOptions Default();
};

}  // namespace learned_index
