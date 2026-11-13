#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace quantization_reference {

constexpr std::int32_t kInt8Minimum = -128;
constexpr std::int32_t kInt8Maximum = 127;

struct QuantizationParameters {
    float scale = 1.0f;
    std::int32_t zero_point = 0;
};

inline void validate_parameters(QuantizationParameters parameters) {
    if (!(parameters.scale > 0.0f) || !std::isfinite(parameters.scale)) {
        throw std::invalid_argument("scale must be positive and finite");
    }
    if (parameters.zero_point < kInt8Minimum || parameters.zero_point > kInt8Maximum) {
        throw std::invalid_argument("zero_point must fit in signed INT8");
    }
}

inline std::int32_t clamp_int32(std::int64_t value, std::int32_t low, std::int32_t high) {
    if (value < low) return low;
    if (value > high) return high;
    return static_cast<std::int32_t>(value);
}

inline QuantizationParameters symmetric_parameters(const std::vector<float>& input) {
    float maximum_absolute_value = 0.0f;
    for (float value : input) {
        if (!std::isfinite(value)) throw std::invalid_argument("input must contain finite values");
        maximum_absolute_value = std::max(maximum_absolute_value, std::abs(value));
    }
    // A zero tensor has no useful range. scale=1 keeps its quantized code at zero.
    return {maximum_absolute_value == 0.0f ? 1.0f : maximum_absolute_value / kInt8Maximum, 0};
}

inline QuantizationParameters asymmetric_parameters(const std::vector<float>& input) {
    if (input.empty()) return {1.0f, 0};
    float minimum = std::numeric_limits<float>::infinity();
    float maximum = -std::numeric_limits<float>::infinity();
    for (float value : input) {
        if (!std::isfinite(value)) throw std::invalid_argument("input must contain finite values");
        minimum = std::min(minimum, value);
        maximum = std::max(maximum, value);
    }
    const float range = maximum - minimum;
    if (range == 0.0f) return {1.0f, 0};
    const float scale = range / static_cast<float>(kInt8Maximum - kInt8Minimum);
    const auto rounded_zero_point = static_cast<std::int64_t>(std::nearbyint(kInt8Minimum - minimum / scale));
    return {scale, clamp_int32(rounded_zero_point, kInt8Minimum, kInt8Maximum)};
}

inline std::int8_t clamp_int8(std::int32_t value) {
    return static_cast<std::int8_t>(clamp_int32(value, kInt8Minimum, kInt8Maximum));
}

inline std::int8_t quantize_one(float value, float scale, std::int32_t zero_point) {
    validate_parameters({scale, zero_point});
    if (!std::isfinite(value)) throw std::invalid_argument("input must contain finite values");
    const float transformed = value / scale + static_cast<float>(zero_point);
    const auto rounded = static_cast<std::int64_t>(std::nearbyint(static_cast<double>(transformed)));
    return clamp_int8(clamp_int32(rounded, kInt8Minimum, kInt8Maximum));
}

inline void quantize(const std::vector<float>& input, std::vector<std::int8_t>& output,
                     float scale, std::int32_t zero_point) {
    output.resize(input.size());
    for (size_t i = 0; i < input.size(); ++i) output[i] = quantize_one(input[i], scale, zero_point);
}

inline void quantize(const std::vector<float>& input, std::vector<std::int8_t>& output,
                     QuantizationParameters parameters) {
    validate_parameters(parameters);
    quantize(input, output, parameters.scale, parameters.zero_point);
}

inline void dequantize(const std::vector<std::int8_t>& input, std::vector<float>& output,
                       float scale, std::int32_t zero_point) {
    validate_parameters({scale, zero_point});
    output.resize(input.size());
    for (size_t i = 0; i < input.size(); ++i) output[i] = scale * (static_cast<float>(input[i]) - zero_point);
}

inline void dequantize(const std::vector<std::int8_t>& input, std::vector<float>& output,
                       QuantizationParameters parameters) {
    validate_parameters(parameters);
    dequantize(input, output, parameters.scale, parameters.zero_point);
}

struct ErrorMetrics {
    double max_absolute_error = 0.0;
    double max_relative_error = 0.0;
    double mean_squared_error = 0.0;
};

inline ErrorMetrics error_metrics(const std::vector<float>& original,
                                  const std::vector<float>& reconstructed) {
    if (original.size() != reconstructed.size()) throw std::invalid_argument("metric vectors differ in size");
    ErrorMetrics result;
    if (original.empty()) return result;
    double squared_sum = 0.0;
    for (size_t i = 0; i < original.size(); ++i) {
        const double error = static_cast<double>(reconstructed[i]) - original[i];
        result.max_absolute_error = std::max(result.max_absolute_error, std::abs(error));
        result.max_relative_error = std::max(result.max_relative_error,
            std::abs(error) / std::max(std::abs(static_cast<double>(original[i])), 1e-12));
        squared_sum += error * error;
    }
    result.mean_squared_error = squared_sum / static_cast<double>(original.size());
    return result;
}

inline size_t mismatch_count(const std::vector<std::int8_t>& actual,
                             const std::vector<std::int8_t>& expected) {
    if (actual.size() != expected.size()) throw std::invalid_argument("mismatch vectors differ in size");
    size_t mismatches = 0;
    for (size_t i = 0; i < actual.size(); ++i) if (actual[i] != expected[i]) ++mismatches;
    return mismatches;
}

}  // namespace quantization_reference
