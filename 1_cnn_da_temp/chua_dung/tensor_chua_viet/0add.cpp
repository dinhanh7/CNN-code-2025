/**
 * @file add.cpp
 * @brief Element-wise addition operation for quantized int8 tensors
 * 
 * Used for residual connections in EfficientNetV2B0 MBConv blocks.
 * Enables gradient flow and feature reuse in deep networks.
 */

#include <cstdint>
#include <algorithm>
#include "tensor_ops.h"

/**
 * @brief Performs element-wise addition: output = input1 + input2
 * 
 * Used in EfficientNetV2B0 for:
 * - Residual connections in MBConv blocks (skip connections)
 * - Adding expanded features back to projection features
 * - Enables training of very deep networks
 * 
 * The operation handles:
 * 1. Different quantization scales for each input
 * 2. Zero-point offset corrections
 * 3. Output quantization and clipping
 * 
 * @param input1_data First input tensor [N,H,W,C]
 * @param input1_dims First input dimensions
 * @param input2_data Second input tensor [N,H,W,C] (must match first)
 * @param input2_dims Second input dimensions
 * @param output_data Output tensor buffer [N,H,W,C]
 * @param output_dims Output tensor dimensions
 * @param params Quantization parameters for all tensors
 */
void Add(const int8_t* input1_data, const int* input1_dims,
         const int8_t* input2_data, const int* input2_dims,
         int8_t* output_data, const int* output_dims,
         const AddParams& params) {
    
    // Calculate total number of elements (assumes same shape for both inputs)
    const int flat_size = output_dims[0] * output_dims[1] * output_dims[2] * output_dims[3];
    
    // Process each element independently
    for (int i = 0; i < flat_size; ++i) {
        
        // Convert quantized inputs to intermediate representation
        // Apply zero-point offsets to center around zero
        int32_t input1_val = input1_data[i] + params.input1_offset;
        int32_t input2_val = input2_data[i] + params.input2_offset;
        
        // Perform addition in intermediate precision
        int32_t sum = input1_val + input2_val;
        
        // Apply output quantization: scale and shift
        sum = MultiplyByQuantizedMultiplier(sum, params.output_multiplier, params.output_shift);
        
        // Add output zero-point offset
        sum += params.output_offset;
        
        // Clip to valid activation range
        sum = std::max(sum, params.quantized_activation_min);
        sum = std::min(sum, params.quantized_activation_max);
        
        // Store as quantized int8
        output_data[i] = static_cast<int8_t>(sum);
    }
}
