/**
 * @file conv2d.cpp
 * @brief 2D Convolution operation for quantized int8 tensors
 * 
 * Implements standard 2D convolution with bias addition and quantization.
 * Used extensively in EfficientNetV2B0 for feature extraction layers.
 * Supports configurable stride, padding, and dilation parameters.
 */

#include <cstdint>
#include <algorithm>
#include <cmath>
#include "tensor_ops.h"

/**
 * @brief Performs 2D convolution: output = conv2d(input, weights) + bias
 * 
 * This is the core convolution operation used throughout EfficientNetV2B0:
 * - Stem convolution (32 filters, 3x3, stride=2)
 * - Expansion convolutions in MBConv blocks
 * - Projection convolutions for channel reduction
 * - Final top convolution (1280 filters)
 * 
 * The operation includes:
 * 1. Sliding window convolution with configurable stride/padding
 * 2. Bias addition (if provided)
 * 3. Quantization scaling and offset application
 * 4. Activation clipping to valid range
 * 
 * @param input_data Input feature map tensor [N,H,W,C_in]
 * @param input_dims Input tensor dimensions
 * @param filter_data Convolution kernel weights [C_out,K_h,K_w,C_in]
 * @param filter_dims Filter tensor dimensions
 * @param bias_data Bias values [C_out] (can be NULL)
 * @param bias_dims Bias tensor dimensions
 * @param output_data Output feature map buffer [N,H_out,W_out,C_out]
 * @param output_dims Output tensor dimensions
 * @param params Quantization and convolution parameters
 */
void Conv2D(const int8_t* input_data, const int* input_dims,
           const int8_t* filter_data, const int* filter_dims,
           const int32_t* bias_data, const int* bias_dims,
           int8_t* output_data, const int* output_dims,
           const Conv2DParams& params) {
    
    // Extract tensor dimensions
    const int batches = input_dims[0];        // Batch size (usually 1 for inference)
    const int input_height = input_dims[1];   // Input height
    const int input_width = input_dims[2];    // Input width
    const int input_depth = input_dims[3];    // Input channels
    
    const int output_height = output_dims[1]; // Output height
    const int output_width = output_dims[2];  // Output width
    const int output_depth = output_dims[3];  // Output channels
    
    const int filter_height = filter_dims[1]; // Kernel height
    const int filter_width = filter_dims[2];  // Kernel width
    
    // Iterate over all output positions
    for (int batch = 0; batch < batches; ++batch) {
        for (int out_y = 0; out_y < output_height; ++out_y) {
            for (int out_x = 0; out_x < output_width; ++out_x) {
                for (int out_channel = 0; out_channel < output_depth; ++out_channel) {
                    
                    // Accumulator for convolution sum (32-bit to prevent overflow)
                    int32_t acc = 0;
                    
                    // Convolve over kernel window
                    for (int filter_y = 0; filter_y < filter_height; ++filter_y) {
                        for (int filter_x = 0; filter_x < filter_width; ++filter_x) {
                            for (int in_channel = 0; in_channel < input_depth; ++in_channel) {
                                
                                // Calculate input position with stride and padding
                                const int in_x = out_x * params.stride_width + filter_x - params.pad_width;
                                const int in_y = out_y * params.stride_height + filter_y - params.pad_height;
                                
                                // Check bounds (implements zero-padding)
                                if (in_x >= 0 && in_x < input_width && in_y >= 0 && in_y < input_height) {
                                    
                                    // Get quantized input and filter values
                                    int32_t input_val = input_data[((batch * input_height + in_y) * input_width + in_x) * input_depth + in_channel];
                                    int32_t filter_val = filter_data[((out_channel * filter_height + filter_y) * filter_width + filter_x) * input_depth + in_channel];
                                    
                                    // Apply zero-point offsets and accumulate
                                    acc += (input_val + params.input_offset) * (filter_val + params.weights_offset);
                                }
                            }
                        }
                    }
                    
                    // Add bias if provided
                    if (bias_data) {
                        acc += bias_data[out_channel];
                    }
                    
                    // Apply output quantization: scale and shift
                    acc = MultiplyByQuantizedMultiplier(acc, params.output_multiplier, params.output_shift);
                    
                    // Add output zero-point offset
                    acc += params.output_offset;
                    
                    // Clip to activation range (usually [-128, 127] for int8)
                    acc = std::max(acc, params.quantized_activation_min);
                    acc = std::min(acc, params.quantized_activation_max);
                    
                    // Store quantized result
                    output_data[((batch * output_height + out_y) * output_width + out_x) * output_depth + out_channel] = static_cast<int8_t>(acc);
                }
            }
        }
    }
}
