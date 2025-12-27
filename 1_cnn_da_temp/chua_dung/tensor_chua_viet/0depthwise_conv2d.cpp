/**
 * @file depthwise_conv2d.cpp
 * @brief Depthwise 2D Convolution operation for quantized int8 tensors
 * 
 * Implements depthwise separable convolution used in MobileNet architectures.
 * Each input channel is convolved independently with its own filter,
 * making it computationally efficient for mobile deployment.
 */

#include <cstdint>
#include <algorithm>
#include "tensor_ops.h"

/**
 * @brief Performs depthwise 2D convolution with channel-wise filtering
 * 
 * Used in EfficientNetV2B0 MBConv blocks for efficient spatial filtering:
 * - Depthwise convolution in all MBConv blocks (3x3 kernels)
 * - Reduces computation compared to standard convolution
 * - Each input channel has its own filter weights
 * 
 * Operation flow:
 * 1. For each input channel, apply its dedicated filter
 * 2. Optionally expand channels by depth_multiplier (usually 1)
 * 3. Add bias and apply quantization
 * 4. Clip to activation range
 * 
 * @param input_data Input feature map [N,H,W,C_in]
 * @param input_dims Input tensor dimensions
 * @param filter_data Depthwise filters [K_h,K_w,C_in,depth_multiplier]
 * @param filter_dims Filter tensor dimensions
 * @param bias_data Bias values [C_in * depth_multiplier]
 * @param bias_dims Bias tensor dimensions
 * @param output_data Output feature map [N,H_out,W_out,C_in*depth_multiplier]
 * @param output_dims Output tensor dimensions
 * @param params Quantization and convolution parameters
 */
void DepthwiseConv2D(const int8_t* input_data, const int* input_dims,
                    const int8_t* filter_data, const int* filter_dims,
                    const int32_t* bias_data, const int* bias_dims,
                    int8_t* output_data, const int* output_dims,
                    const DepthwiseParams& params) {
    
    // Extract tensor dimensions
    const int batches = input_dims[0];
    const int input_height = input_dims[1];
    const int input_width = input_dims[2];
    const int input_depth = input_dims[3];
    
    const int output_height = output_dims[1];
    const int output_width = output_dims[2];
    const int output_depth = output_dims[3];
    
    const int filter_height = filter_dims[1];
    const int filter_width = filter_dims[2];
    
    // Process each output position
    for (int batch = 0; batch < batches; ++batch) {
        for (int out_y = 0; out_y < output_height; ++out_y) {
            for (int out_x = 0; out_x < output_width; ++out_x) {
                
                // Process each input channel independently
                for (int in_channel = 0; in_channel < input_depth; ++in_channel) {
                    
                    // Apply depth multiplier (channel expansion)
                    for (int m = 0; m < params.depth_multiplier; ++m) {
                        const int output_channel = m + in_channel * params.depth_multiplier;
                        int32_t acc = 0;
                        
                        // Convolve with channel-specific filter
                        for (int filter_y = 0; filter_y < filter_height; ++filter_y) {
                            for (int filter_x = 0; filter_x < filter_width; ++filter_x) {
                                
                                // Calculate input position
                                const int in_x = out_x * params.stride_width + filter_x - params.pad_width;
                                const int in_y = out_y * params.stride_height + filter_y - params.pad_height;
                                
                                // Check bounds (zero-padding)
                                if (in_x >= 0 && in_x < input_width && in_y >= 0 && in_y < input_height) {
                                    
                                    // Get input and corresponding filter weight
                                    int32_t input_val = input_data[((batch * input_height + in_y) * input_width + in_x) * input_depth + in_channel];
                                    int32_t filter_val = filter_data[((filter_y * filter_width + filter_x) * input_depth + in_channel) * params.depth_multiplier + m];
                                    
                                    // Apply zero-point correction and accumulate
                                    acc += (input_val + params.input_offset) * (filter_val + params.weights_offset);
                                }
                            }
                        }
                        
                        // Add bias if provided
                        if (bias_data) {
                            acc += bias_data[output_channel];
                        }
                        
                        // Apply quantization scaling
                        acc = MultiplyByQuantizedMultiplier(acc, params.output_multiplier, params.output_shift);
                        acc += params.output_offset;
                        
                        // Clip to valid range
                        acc = std::max(acc, params.quantized_activation_min);
                        acc = std::min(acc, params.quantized_activation_max);
                        
                        // Store result
                        output_data[((batch * output_height + out_y) * output_width + out_x) * output_depth + output_channel] = static_cast<int8_t>(acc);
                    }
                }
            }
        }
    }
}
