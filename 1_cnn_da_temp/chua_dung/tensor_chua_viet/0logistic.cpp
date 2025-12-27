/**
 * @file logistic.cpp
 * @brief Sigmoid (Logistic) activation function for quantized int8 tensors
 * 
 * Implements sigmoid activation using lookup table or piecewise approximation.
 * Used in Squeeze-and-Excite blocks for channel gating in EfficientNetV2B0.
 */

#include <cstdint>
#include <algorithm>
#include <cmath>
#include "tensor_ops.h"

/**
 * @brief Applies sigmoid activation: output = 1 / (1 + exp(-input))
 * 
 * Used in EfficientNetV2B0 for:
 * - Squeeze-and-Excite block gating (sigmoid activation in SE expand layer)
 * - Creates channel attention weights in range [0,1]
 * 
 * Implementation uses piecewise linear approximation for efficiency:
 * - Linear region around zero for smooth gradient
 * - Saturated regions for extreme values
 * - Quantized lookup table could be used for higher precision
 * 
 * @param input_data Input tensor (typically SE features)
 * @param input_dims Input tensor dimensions [N,1,1,C] for SE blocks
 * @param output_data Output tensor with sigmoid activations
 * @param output_dims Output tensor dimensions (same as input)
 * @param params Quantization parameters for sigmoid approximation
 */
void Logistic(const int8_t* input_data, const int* input_dims,
              int8_t* output_data, const int* output_dims,
              const LogisticParams& params) {
    
    // Calculate total number of elements
    const int flat_size = input_dims[0] * input_dims[1] * input_dims[2] * input_dims[3];
    
    // Apply sigmoid to each element
    for (int i = 0; i < flat_size; ++i) {
        
        // Convert to intermediate representation
        const int32_t input_val = static_cast<int32_t>(input_data[i]) - params.input_zero_point;
        
        // Sigmoid approximation using piecewise linear function
        // This avoids expensive exponential computation
        int32_t output_val;
        
        if (input_val <= -params.input_range_radius) {
            // Saturated low region: sigmoid(x) ≈ 0 for very negative x
            output_val = 0;
        } else if (input_val >= params.input_range_radius) {
            // Saturated high region: sigmoid(x) ≈ 1 for very positive x
            output_val = 255;
        } else {
            // Linear approximation in the middle range
            // sigmoid(x) ≈ 0.5 + x/4 for small x (first-order Taylor expansion)
            output_val = 128 + (input_val * 127) / params.input_range_radius;
        }
        
        // Apply output quantization
        output_val += params.output_zero_point;
        
        // Clip to int8 range
        output_val = std::max(static_cast<int32_t>(-128), output_val);
        output_val = std::min(static_cast<int32_t>(127), output_val);
        
        // Store quantized sigmoid result
        output_data[i] = static_cast<int8_t>(output_val);
    }
}
