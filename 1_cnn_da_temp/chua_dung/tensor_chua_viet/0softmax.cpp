/**
 * @file softmax.cpp
 * @brief Softmax activation function for quantized int8 tensors
 * 
 * Converts logits to probability distribution for classification.
 * Used as final activation in EfficientNetV2B0 for 1000-class output.
 */

#include <cstdint>
#include <algorithm>
#include <cmath>
#include "tensor_ops.h"

/**
 * @brief Applies softmax activation: output_i = exp(x_i) / sum(exp(x_j))
 * 
 * Used in EfficientNetV2B0 for:
 * - Final classification layer activation
 * - Converts 1000 logits to probability distribution
 * - Sum of all outputs equals 1.0
 * 
 * Implementation details:
 * 1. Find maximum value for numerical stability
 * 2. Compute exponentials relative to max (prevents overflow)
 * 3. Normalize by sum of exponentials
 * 4. Apply quantization to final probabilities
 * 
 * Note: Uses approximation for exponential function in quantized domain
 * 
 * @param input_data Input logits [N, num_classes]
 * @param input_dims Input tensor dimensions
 * @param output_data Output probabilities [N, num_classes]
 * @param output_dims Output tensor dimensions (same as input)
 * @param params Quantization parameters for softmax computation
 */
void Softmax(const int8_t* input_data, const int* input_dims,
             int8_t* output_data, const int* output_dims,
             const SoftmaxParams& params) {
    
    // Extract dimensions
    const int outer_size = input_dims[0];    // Batch size
    const int depth = input_dims[1];         // Number of classes (1000 for ImageNet)
    
    // Process each batch independently
    for (int i = 0; i < outer_size; ++i) {
        const int8_t* input_ptr = input_data + i * depth;
        int8_t* output_ptr = output_data + i * depth;
        
        // Step 1: Find maximum value for numerical stability
        // Prevents exp(x) from overflowing by computing exp(x - max)
        int8_t max_val = input_ptr[0];
        for (int j = 1; j < depth; ++j) {
            max_val = std::max(max_val, input_ptr[j]);
        }
        
        // Step 2: Compute exponentials and sum
        int32_t sum = 0;
        for (int j = 0; j < depth; ++j) {
            // Compute difference from max (always <= 0)
            int32_t diff = static_cast<int32_t>(input_ptr[j]) - max_val;
            diff = std::max(diff, params.diff_min);  // Clamp to prevent underflow
            
            // Approximate exponential for quantized computation
            // Could use lookup table for better accuracy
            int32_t exp_val = 128;  // Base value representing exp(0)
            if (diff < 0) {
                // Approximate exp(negative) with right bit shift
                exp_val = 128 >> (-diff / 8);  // Crude approximation
            }
            sum += exp_val;
        }
        
        // Step 3: Normalize by sum to get probabilities
        for (int j = 0; j < depth; ++j) {
            int32_t diff = static_cast<int32_t>(input_ptr[j]) - max_val;
            diff = std::max(diff, params.diff_min);
            
            // Recompute exponential (could be cached for efficiency)
            int32_t exp_val = 128;
            if (diff < 0) {
                exp_val = 128 >> (-diff / 8);
            }
            
            // Compute probability: exp_val / sum
            // Scale to quantized range [0, 255] then shift to signed range [-128, 127]
            int32_t output_val = (exp_val * 255) / sum - 128;
            
            // Clip to int8 range
            output_val = std::max(static_cast<int32_t>(-128), output_val);
            output_val = std::min(static_cast<int32_t>(127), output_val);
            
            // Store quantized probability
            output_ptr[j] = static_cast<int8_t>(output_val);
        }
    }
}
