/**
 * @file fully_connected.cpp
 * @brief Fully Connected (Dense) layer for quantized int8 tensors
 * 
 * Implements matrix multiplication with bias addition for classification.
 * Used as the final layer in EfficientNetV2B0 for 1000-class output.
 */

#include <cstdint>
#include <algorithm>
#include "tensor_ops.h"

/**
 * @brief Performs fully connected operation: output = input * weights + bias
 * 
 * Used in EfficientNetV2B0 for:
 * - Final classification layer (1000 classes)
 * - Maps global pooled features to class logits
 * 
 * Operation:
 * 1. Matrix multiplication between flattened input and weight matrix
 * 2. Bias addition for each output neuron
 * 3. Quantization scaling and offset
 * 4. Activation clipping
 * 
 * @param input_data Flattened input features [N, input_size]
 * @param input_dims Input tensor dimensions
 * @param weights_data Weight matrix [output_size, input_size]
 * @param weights_dims Weight tensor dimensions
 * @param bias_data Bias vector [output_size]
 * @param bias_dims Bias tensor dimensions
 * @param output_data Output logits [N, output_size]
 * @param output_dims Output tensor dimensions
 * @param params Quantization parameters
 */
void FullyConnected(const int8_t* input_data, const int* input_dims,
                   const int8_t* weights_data, const int* weights_dims,
                   const int32_t* bias_data, const int* bias_dims,
                   int8_t* output_data, const int* output_dims,
                   const FullyConnectedParams& params) {
    
    // Extract dimensions
    const int batches = input_dims[0];      // Batch size (usually 1)
    const int input_size = input_dims[1];   // Flattened input size (1280 for EfficientNetV2B0)
    const int output_size = output_dims[1]; // Number of classes (1000)
    
    // Process each batch
    for (int batch = 0; batch < batches; ++batch) {
        
        // Compute each output neuron
        for (int out_idx = 0; out_idx < output_size; ++out_idx) {
            int32_t acc = 0;
            
            // Dot product with weight vector
            for (int in_idx = 0; in_idx < input_size; ++in_idx) {
                int32_t input_val = input_data[batch * input_size + in_idx] + params.input_offset;
                int32_t weight_val = weights_data[out_idx * input_size + in_idx] + params.weights_offset;
                acc += input_val * weight_val;
            }
            
            // Add bias term
            if (bias_data) {
                acc += bias_data[out_idx];
            }
            
            // Apply output quantization
            acc = MultiplyByQuantizedMultiplier(acc, params.output_multiplier, params.output_shift);
            acc += params.output_offset;
            
            // Clip to activation range
            acc = std::max(acc, params.quantized_activation_min);
            acc = std::min(acc, params.quantized_activation_max);
            
            // Store quantized result
            output_data[batch * output_size + out_idx] = static_cast<int8_t>(acc);
        }
    }
}
