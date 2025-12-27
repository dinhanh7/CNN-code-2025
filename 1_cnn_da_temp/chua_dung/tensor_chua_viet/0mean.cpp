/**
 * @file mean.cpp
 * @brief Mean (Average) operation for quantized int8 tensors
 * 
 * Implements global average pooling over spatial dimensions.
 * Used for feature summarization before classification in EfficientNetV2B0.
 */

#include <cstdint>
#include <algorithm>
#include "tensor_ops.h"

/**
 * @brief Computes mean over specified axes (typically spatial dimensions)
 * 
 * Used in EfficientNetV2B0 for:
 * - Global Average Pooling before final classification
 *   Reduces [N,H,W,C] → [N,1,1,C] or [N,C]
 * - Squeeze operation in SE blocks: [N,H,W,C] → [N,1,1,C]
 * 
 * The operation:
 * 1. Sums all values over spatial dimensions (H,W)
 * 2. Divides by number of elements to get average
 * 3. Applies quantization scaling
 * 4. Clips to valid range
 * 
 * @param input_data Input feature maps [N,H,W,C]
 * @param input_dims Input tensor dimensions
 * @param axis Array of axes to reduce over (usually [1,2] for H,W)
 * @param num_axis Number of axes to reduce
 * @param output_data Output tensor [N,1,1,C] or [N,C]
 * @param output_dims Output tensor dimensions
 * @param params Quantization parameters
 */
void Mean(const int8_t* input_data, const int* input_dims,
          const int* axis, int num_axis,
          int8_t* output_data, const int* output_dims,
          const MeanParams& params) {
    
    // Extract dimensions (assuming global average pooling over H,W)
    const int batches = input_dims[0];   // Batch size
    const int height = input_dims[1];    // Spatial height
    const int width = input_dims[2];     // Spatial width
    const int channels = input_dims[3];  // Channel depth
    
    // Global average pooling: average over spatial dimensions
    for (int batch = 0; batch < batches; ++batch) {
        for (int channel = 0; channel < channels; ++channel) {
            
            // Accumulate sum over spatial dimensions
            int64_t sum = 0;  // Use 64-bit to prevent overflow
            int count = 0;
            
            for (int h = 0; h < height; ++h) {
                for (int w = 0; w < width; ++w) {
                    // Get input value with zero-point correction
                    int32_t input_val = input_data[((batch * height + h) * width + w) * channels + channel];
                    sum += input_val + params.input_offset;
                    count++;
                }
            }
            
            // Calculate average (count = height * width)
            int32_t mean_val = static_cast<int32_t>(sum / count);
            
            // Apply output quantization
            mean_val = MultiplyByQuantizedMultiplier(mean_val, params.output_multiplier, params.output_shift);
            mean_val += params.output_offset;
            
            // Clip to activation range
            mean_val = std::max(mean_val, params.quantized_activation_min);
            mean_val = std::min(mean_val, params.quantized_activation_max);
            
            // Store result (output layout: [batch, channel])
            output_data[batch * channels + channel] = static_cast<int8_t>(mean_val);
        }
    }
}
