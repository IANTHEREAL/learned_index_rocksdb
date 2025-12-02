#include "learned_index/learned_index_types.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstring>
#include <span>
#include <stdexcept>
#include <string_view>

namespace learned_index {
namespace {

constexpr std::uint32_t kFNVOffset = 2166136261u;
constexpr std::uint32_t kFNVPrime = 16777619u;

template <typename T>
void AppendPod(std::vector<std::uint8_t>& buffer, T value) {
  std::array<std::uint8_t, sizeof(T)> bytes{};
  std::memcpy(bytes.data(), &value, bytes.size());
  buffer.insert(buffer.end(), bytes.begin(), bytes.end());
}

template <typename T>
T ReadPod(const std::vector<std::uint8_t>& buffer, std::size_t* offset) {
  if (*offset + sizeof(T) > buffer.size()) {
    throw std::runtime_error("corrupted learned index block");
  }
  T value{};
  std::memcpy(&value, buffer.data() + *offset, sizeof(T));
  *offset += sizeof(T);
  return value;
}

std::uint32_t ComputeChecksum(std::span<const std::uint8_t> data) {
  std::uint32_t hash = kFNVOffset;
  for (std::uint8_t byte : data) {
    hash ^= byte;
    hash *= kFNVPrime;
  }
  return hash;
}

std::vector<std::uint8_t> SerializeWithoutChecksum(const LearnedIndexBlock& block) {
  std::vector<std::uint8_t> buffer;
  buffer.reserve(64 + block.parameters.size() * sizeof(double) +
                 block.block_predictions.size() * sizeof(BlockPrediction));

  AppendPod(buffer, block.magic_number);
  AppendPod(buffer, block.version);
  AppendPod(buffer, static_cast<std::uint32_t>(block.model_type));
  AppendPod(buffer, block.feature_dimensions);
  AppendPod(buffer, block.parameter_count);

  AppendPod(buffer, block.metadata.training_samples);
  AppendPod(buffer, block.metadata.training_accuracy);
  AppendPod(buffer, block.metadata.validation_accuracy);
  AppendPod(buffer, block.metadata.training_timestamp);
  AppendPod(buffer, block.metadata.update_at);

  AppendPod<std::uint32_t>(buffer, static_cast<std::uint32_t>(block.parameters.size()));
  for (double parameter : block.parameters) {
    AppendPod(buffer, parameter);
  }

  AppendPod<std::uint32_t>(buffer,
      static_cast<std::uint32_t>(block.block_predictions.size()));
  for (const auto& prediction : block.block_predictions) {
    AppendPod(buffer, prediction.block_index);
    AppendPod(buffer, prediction.predicted_start_key);
    AppendPod(buffer, prediction.predicted_end_key);
    AppendPod(buffer, prediction.confidence);
  }

  return buffer;
}

}  // namespace

ModelType ModelTypeFromString(const std::string& value) {
  std::string lower(value.size(), '\0');
  std::transform(value.begin(), value.end(), lower.begin(),
                 [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  if (lower == "linear") {
    return ModelType::kLinear;
  }
  if (lower == "neural_net" || lower == "neuralnetwork" || lower == "neural") {
    return ModelType::kNeuralNetwork;
  }
  if (lower == "hybrid") {
    return ModelType::kHybrid;
  }
  throw std::invalid_argument("Unknown model type: " + value);
}

std::string ModelTypeToString(ModelType type) {
  switch (type) {
    case ModelType::kLinear:
      return "linear";
    case ModelType::kNeuralNetwork:
      return "neural_net";
    case ModelType::kHybrid:
      return "hybrid";
  }
  return "linear";
}

void LearnedIndexBlock::RefreshChecksum() {
  auto buffer = SerializeWithoutChecksum(*this);
  checksum = ComputeChecksum(buffer);
}

bool LearnedIndexBlock::VerifyChecksum() const {
  auto buffer = SerializeWithoutChecksum(*this);
  return checksum == ComputeChecksum(buffer);
}

std::vector<std::uint8_t> LearnedIndexBlock::Serialize() const {
  LearnedIndexBlock copy = *this;
  copy.RefreshChecksum();
  auto buffer = SerializeWithoutChecksum(copy);
  AppendPod(buffer, copy.checksum);
  return buffer;
}

LearnedIndexBlock LearnedIndexBlock::Deserialize(const std::vector<std::uint8_t>& buffer) {
  LearnedIndexBlock block;
  std::size_t offset = 0;

  block.magic_number = ReadPod<std::uint32_t>(buffer, &offset);
  if (block.magic_number != LearnedIndexBlock::kMagicNumber) {
    throw std::runtime_error("Invalid magic number in learned index block");
  }

  block.version = ReadPod<std::uint32_t>(buffer, &offset);
  block.model_type =
      static_cast<ModelType>(ReadPod<std::uint32_t>(buffer, &offset));
  block.feature_dimensions = ReadPod<std::uint32_t>(buffer, &offset);
  block.parameter_count = ReadPod<std::uint32_t>(buffer, &offset);

  block.metadata.training_samples = ReadPod<std::uint64_t>(buffer, &offset);
  block.metadata.training_accuracy = ReadPod<double>(buffer, &offset);
  block.metadata.validation_accuracy = ReadPod<double>(buffer, &offset);
  block.metadata.training_timestamp = ReadPod<std::uint64_t>(buffer, &offset);
  block.metadata.update_at = ReadPod<std::uint64_t>(buffer, &offset);

  auto parameter_size = ReadPod<std::uint32_t>(buffer, &offset);
  block.parameters.resize(parameter_size);
  for (std::uint32_t i = 0; i < parameter_size; ++i) {
    block.parameters[i] = ReadPod<double>(buffer, &offset);
  }

  auto block_prediction_count = ReadPod<std::uint32_t>(buffer, &offset);
  block.block_predictions.resize(block_prediction_count);
  for (std::uint32_t i = 0; i < block_prediction_count; ++i) {
    auto& prediction = block.block_predictions[i];
    prediction.block_index = ReadPod<std::uint32_t>(buffer, &offset);
    prediction.predicted_start_key = ReadPod<std::uint64_t>(buffer, &offset);
    prediction.predicted_end_key = ReadPod<std::uint64_t>(buffer, &offset);
    prediction.confidence = ReadPod<double>(buffer, &offset);
  }

  block.checksum = ReadPod<std::uint32_t>(buffer, &offset);
  if (!block.VerifyChecksum()) {
    throw std::runtime_error("Checksum mismatch for learned index block");
  }

  return block;
}

}  // namespace learned_index
