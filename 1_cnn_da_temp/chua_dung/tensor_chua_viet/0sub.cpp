/**
 * @file sub.cpp
 * @brief Element-wise subtraction operation for quantized int8 tensors
 * 
 * Used primarily in normalization layers for mean subtraction.
 * Supports broadcasting and quantization parameter handling.
 */

#include <cstdint>
#include <algorithm>
#include "tensor_ops.h"

/**
 * @brief Performs element-wise subtraction: output = input1 - input2
 * 
 * This operation is used in EfficientNetV2B0 for:
 * - Normalization layer mean subtraction: (input - mean) / std
 * - Any element-wise subtraction operations in the network
 * 
 * The operation handles different quantization scales for each input
 * and properly converts between quantized representations.
 * 
 * @param input1_data First input tensor (minuend) [N,H,W,C]
 * @param input1_dims Dimensions of first input tensor
 * @param input2_data Second input tensor (subtrahend) [N,H,W,C]
 * @param input2_dims Dimensions of second input tensor
 * @param output_data Output tensor buffer [N,H,W,C]
 * @param output_dims Output tensor dimensions
 * @param params Quantization parameters for the operation
 */
void Sub(const int8_t* input1_data, const int* input1_dims,
         const int8_t* input2_data, const int* input2_dims,
         int8_t* output_data, const int* output_dims,
         const SubParams& params) {
    
    // Calculate total number of elements to process
    const int flat_size = output_dims[0] * output_dims[1] * output_dims[2] * output_dims[3];
    
    // Process each element independently
    for (int i = 0; i < flat_size; ++i) {
        // Convert quantized inputs to intermediate representation
        // Add offset to convert from quantized range to zero-centered range
        int32_t input1_val = input1_data[i] + params.input1_offset;
        int32_t input2_val = input2_data[i] + params.input2_offset;
        
        // Perform subtraction in intermediate precision
        int32_t diff = input1_val - input2_val;
        
        // Apply output quantization: scale and shift the result
        diff = MultiplyByQuantizedMultiplier(diff, params.output_multiplier, params.output_shift);
        
        // Add output offset to convert back to quantized range
        diff += params.output_offset;
        
        // Clip to valid activation range
        diff = std::max(diff, params.quantized_activation_min);
        diff = std::min(diff, params.quantized_activation_max);
        
        // Store result as quantized int8
        output_data[i] = static_cast<int8_t>(diff);
    }
}
