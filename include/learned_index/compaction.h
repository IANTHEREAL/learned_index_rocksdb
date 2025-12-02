#pragma once

#include <chrono>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace learned_index {

struct CompactionEvent {
  std::uint32_t input_level = 0;
  std::uint32_t output_level = 0;
  std::vector<std::string> input_files;
  std::vector<std::string> output_files;
  std::unordered_map<std::string, std::vector<std::uint64_t>> output_training_samples;
  std::unordered_map<std::string, std::size_t> output_block_sizes;
  bool success = true;
  bool incremental = true;
  std::chrono::steady_clock::time_point start_time{};
  std::chrono::steady_clock::time_point end_time{};
};

struct ModelUpdateContext {
  std::string reason;
  std::uint64_t applied_at_unix_seconds = 0;
  std::size_t updated_models = 0;
  double average_training_error = 0.0;
};

}  // namespace learned_index
