/**
 * @file reshape.cpp
 * @brief Tensor reshape operation for quantized int8 tensors
 * 
 * Changes tensor dimensions without modifying the underlying data.
 * Used for dimension compatibility between layers in EfficientNetV2B0.
 */

#include <cstdint>
#include <cstring>
#include "tensor_ops.h"

/**
 * @brief Reshapes tensor dimensions without changing data
 * 
 * Used in EfficientNetV2B0 for:
 * - SE block reshaping: [N,C] → [N,1,1,C] after global pooling
 * - Flattening before classification: [N,H,W,C] → [N,H*W*C]
 * - Dimension adjustments between layers
 * 
 * This is a zero-cost operation that only changes the interpretation
 * of the same memory layout. The total number of elements must remain
 * the same between input and output shapes.
 * 
 * @param input_data Input tensor data
 * @param input_dims Input tensor dimensions [d1,d2,d3,d4]
 * @param output_data Output tensor buffer (same memory as input)
 * @param output_dims Output tensor dimensions [e1,e2,e3,e4]
 *                    where d1*d2*d3*d4 == e1*e2*e3*e4
 */
void Reshape(const int8_t* input_data, const int* input_dims,
             int8_t* output_data, const int* output_dims) {
    
    // Calculate total number of elements in input tensor
    int input_size = 1;
    for (int i = 0; i < 4; ++i) {
        input_size *= input_dims[i];
    }
    
    // Calculate total number of elements in output tensor
    int output_size = 1;
    for (int i = 0; i < 4; ++i) {
        output_size *= output_dims[i];
    }
    
    // Verify that total size remains the same
    // This is a requirement for valid reshape operations
    if (input_size == output_size) {
        // Copy data directly (or in practice, just reinterpret the same memory)
        // No quantization needed since data values don't change
        std::memcpy(output_data, input_data, input_size * sizeof(int8_t));
    }
    // Note: In a production implementation, you might want to handle
    // the error case where sizes don't match
}
