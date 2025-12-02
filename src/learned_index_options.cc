#include "learned_index/learned_index_options.h"

#include <sstream>
#include <stdexcept>

namespace learned_index {

bool LSMLearnedIndexOptions::EnabledForLevel(int level) const {
  if (level < 0) {
    return false;
  }
  if (level == 0) {
    return enable_for_level0;
  }
  if (level >= 1 && level <= 6) {
    return enable_for_level1_6;
  }
  return enable_for_level7;
}

void LSMLearnedIndexOptions::Validate() const {
  auto require_positive = [](std::size_t value, const char* name) {
    if (value == 0) {
      std::ostringstream oss;
      oss << name << " must be greater than zero";
      throw std::invalid_argument(oss.str());
    }
  };

  if (confidence_threshold <= 0.0 || confidence_threshold > 1.0) {
    throw std::invalid_argument("confidence_threshold must be in (0, 1]");
  }
  if (level_zero_overlap_tolerance < 0.0 || level_zero_overlap_tolerance > 1.0) {
    throw std::invalid_argument("level_zero_overlap_tolerance must be in [0, 1]");
  }
  if (model_update_batch_size == 0) {
    throw std::invalid_argument("model_update_batch_size must be > 0");
  }
  if (max_prediction_error_bytes == 0) {
    throw std::invalid_argument("max_prediction_error_bytes must be > 0");
  }
  require_positive(max_batch_size, "max_batch_size");
  if (cache_sst_models && max_sst_cache_size == 0) {
    throw std::invalid_argument("max_sst_cache_size must be > 0 when caching is enabled");
  }
}

LSMLearnedIndexOptions LSMLearnedIndexOptions::Default() {
  return LSMLearnedIndexOptions{};
}

}  // namespace learned_index
