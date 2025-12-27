#ifndef TENSOR_OPS_H
#define TENSOR_OPS_H

#include <cstdint>

/**
 * @file tensor_ops.h
 * @brief TensorFlow Lite quantized tensor operations for EfficientNetV2B0
 * 
 * This header defines all parameter structures and function declarations
 * for quantized int8 tensor operations used in EfficientNetV2B0 inference.
 * Parameters match those extracted by tflite2txt.py from the .tflite model.
 */

// ============================================================================
// QUANTIZATION PARAMETER STRUCTURES
// ============================================================================

/**
 * @brief Raw quantization parameters from TFLite model
 * Used for converting between float scales and quantized multipliers
 */
struct QuantizationParams {
    float input_scale;          // Input tensor scale factor
    float weight_scale;         // Weight tensor scale factor  
    float output_scale;         // Output tensor scale factor
    int32_t input_zero_point;   // Input tensor zero point offset
    int32_t weight_zero_point;  // Weight tensor zero point offset
    int32_t output_zero_point;  // Output tensor zero point offset
};

/**
 * @brief Processed quantization parameters for efficient computation
 * Pre-computed multipliers and shifts for quantized arithmetic
 */
struct ProcessedQuantParams {
    int32_t multiplier;         // Quantized multiplier for fixed-point math
    int shift;                  // Bit shift for quantized multiplier
    int32_t input_offset;       // Input offset (negative zero point)
    int32_t weight_offset;      // Weight offset (negative zero point)
    int32_t output_offset;      // Output offset (zero point)
};

// ============================================================================
// TENSOR OPERATION PARAMETER STRUCTURES
// ============================================================================

/**
 * @brief Parameters for CONV_2D operation
 * Standard 2D convolution with quantization support
 */
struct Conv2DParams {
    // Quantization parameters
    int32_t input_offset;               // Input zero point offset
    int32_t weights_offset;             // Weight zero point offset
    int32_t output_offset;              // Output zero point offset
    int32_t output_multiplier;          // Quantized output multiplier
    int output_shift;                   // Output multiplier shift
    int32_t quantized_activation_min;   // Min activation clipping value
    int32_t quantized_activation_max;   // Max activation clipping value
    
    // Convolution parameters
    int stride_width;                   // Horizontal stride
    int stride_height;                  // Vertical stride
    int dilation_width_factor;          // Horizontal dilation (usually 1)
    int dilation_height_factor;         // Vertical dilation (usually 1)
    int pad_width;                      // Horizontal padding
    int pad_height;                     // Vertical padding
};

/**
 * @brief Parameters for DEPTHWISE_CONV_2D operation
 * Depthwise separable convolution used in MobileNet architectures
 */
struct DepthwiseParams {
    // Quantization parameters (same as Conv2D)
    int32_t input_offset;
    int32_t weights_offset;
    int32_t output_offset;
    int32_t output_multiplier;
    int output_shift;
    int32_t quantized_activation_min;
    int32_t quantized_activation_max;
    
    // Convolution parameters
    int stride_width;
    int stride_height;
    int dilation_width_factor;
    int dilation_height_factor;
    int pad_width;
    int pad_height;
    int depth_multiplier;               // Channel expansion factor (usually 1)
};

/**
 * @brief Parameters for FULLY_CONNECTED operation
 * Dense/linear layer for final classification
 */
struct FullyConnectedParams {
    int32_t input_offset;
    int32_t weights_offset;
    int32_t output_offset;
    int32_t output_multiplier;
    int output_shift;
    int32_t quantized_activation_min;
    int32_t quantized_activation_max;
};

/**
 * @brief Parameters for ADD operation
 * Element-wise addition for residual connections
 */
struct AddParams {
    int32_t input1_offset;              // First input zero point offset
    int32_t input2_offset;              // Second input zero point offset
    int32_t output_offset;
    int32_t output_multiplier;
    int output_shift;
    int32_t quantized_activation_min;
    int32_t quantized_activation_max;
};

/**
 * @brief Parameters for MUL operation
 * Element-wise multiplication for Squeeze-and-Excite and Swish activation
 */
struct MulParams {
    int32_t input1_offset;
    int32_t input2_offset;
    int32_t output_offset;
    int32_t output_multiplier;
    int output_shift;
    int32_t quantized_activation_min;
    int32_t quantized_activation_max;
};

/**
 * @brief Parameters for SUB operation  
 * Element-wise subtraction for normalization layers
 */
struct SubParams {
    int32_t input1_offset;
    int32_t input2_offset;
    int32_t output_offset;
    int32_t output_multiplier;
    int output_shift;
    int32_t quantized_activation_min;
    int32_t quantized_activation_max;
};

/**
 * @brief Parameters for LOGISTIC operation
 * Sigmoid activation function for Squeeze-and-Excite blocks
 */
struct LogisticParams {
    int32_t input_zero_point;           // Input quantization zero point
    int32_t input_range_radius;         // Input range for sigmoid approximation
    int32_t input_multiplier;           // Input scale multiplier
    int input_left_shift;               // Input scale shift
    int32_t output_zero_point;          // Output quantization zero point
};

/**
 * @brief Parameters for MEAN operation
 * Global average pooling over spatial dimensions
 */
struct MeanParams {
    int32_t input_offset;
    int32_t output_offset;
    int32_t output_multiplier;
    int output_shift;
    int32_t quantized_activation_min;
    int32_t quantized_activation_max;
};

/**
 * @brief Parameters for SOFTMAX operation
 * Softmax activation for final classification probabilities
 */
struct SoftmaxParams {
    int32_t input_multiplier;           // Input scale multiplier
    int32_t input_left_shift;           // Input scale shift
    int32_t diff_min;                   // Minimum difference for numerical stability
    int32_t beta;                       // Temperature parameter (usually 1)
};

// ============================================================================
// UTILITY FUNCTIONS
// ============================================================================

/**
 * @brief Process raw quantization parameters into efficient computation format
 * @param params Raw quantization parameters from TFLite model
 * @return Processed parameters with pre-computed multipliers and shifts
 */
ProcessedQuantParams xuLiM(const QuantizationParams& params);

/**
 * @brief Apply quantized multiplier with bit shifting
 * @param x Input value
 * @param quantized_multiplier Pre-computed quantized multiplier
 * @param shift Bit shift amount (positive = left shift, negative = right shift)
 * @return Quantized result
 */
int32_t ApplyQuantizedMultiplier(int32_t x, int32_t quantized_multiplier, int shift);

/**
 * @brief Process per-channel quantization parameters
 * @param input_scales Array of input scale factors
 * @param weight_scales Array of weight scale factors  
 * @param output_scales Array of output scale factors
 * @param num_channels Number of channels
 * @param multipliers Output array of quantized multipliers
 * @param shifts Output array of bit shifts
 */
void xuLiM_PerChannel(const float* input_scales, const float* weight_scales, 
                      const float* output_scales, int num_channels,
                      int32_t* multipliers, int* shifts);

/**
 * @brief Core quantized multiplication with bit shifting
 * Uses 64-bit intermediate computation to prevent overflow
 * @param x Input value
 * @param quantized_multiplier Quantized multiplier coefficient
 * @param shift Bit shift amount
 * @return Quantized multiplication result
 */
inline int32_t MultiplyByQuantizedMultiplier(int32_t x, int32_t quantized_multiplier, int shift) {
    using gemmlowp_int64 = std::int64_t;
    using gemmlowp_int32 = std::int32_t;
    int left_shift = shift > 0 ? shift : 0;
    int right_shift = shift > 0 ? 0 : -shift;
    return static_cast<gemmlowp_int32>((static_cast<gemmlowp_int64>(x * quantized_multiplier) << left_shift) >> right_shift);
}

// ============================================================================
// TENSOR OPERATION FUNCTION DECLARATIONS
// ============================================================================

/**
 * @brief 2D Convolution operation (CONV_2D)
 * Standard convolution with bias addition and quantization
 */
void Conv2D(const int8_t* input_data, const int* input_dims,
           const int8_t* filter_data, const int* filter_dims,
           const int32_t* bias_data, const int* bias_dims,
           int8_t* output_data, const int* output_dims,
           const Conv2DParams& params);

/**
 * @brief Depthwise 2D Convolution operation (DEPTHWISE_CONV_2D)
 * Efficient convolution for channel-wise processing
 */
void DepthwiseConv2D(const int8_t* input_data, const int* input_dims,
                    const int8_t* filter_data, const int* filter_dims,
                    const int32_t* bias_data, const int* bias_dims,
                    int8_t* output_data, const int* output_dims,
                    const DepthwiseParams& params);

/**
 * @brief Fully Connected operation (FULLY_CONNECTED)
 * Dense layer for final classification
 */
void FullyConnected(const int8_t* input_data, const int* input_dims,
                   const int8_t* weights_data, const int* weights_dims,
                   const int32_t* bias_data, const int* bias_dims,
                   int8_t* output_data, const int* output_dims,
                   const FullyConnectedParams& params);

/**
 * @brief Element-wise Addition operation (ADD)
 * Used for residual connections in EfficientNet blocks
 */
void Add(const int8_t* input1_data, const int* input1_dims,
         const int8_t* input2_data, const int* input2_dims,
         int8_t* output_data, const int* output_dims,
         const AddParams& params);

/**
 * @brief Element-wise Multiplication operation (MUL)
 * Used for Squeeze-and-Excite scaling and Swish activation
 */
void Mul(const int8_t* input1_data, const int* input1_dims,
         const int8_t* input2_data, const int* input2_dims,
         int8_t* output_data, const int* output_dims,
         const MulParams& params);

/**
 * @brief Element-wise Subtraction operation (SUB)
 * Used for mean subtraction in normalization layers
 */
void Sub(const int8_t* input1_data, const int* input1_dims,
         const int8_t* input2_data, const int* input2_dims,
         int8_t* output_data, const int* output_dims,
         const SubParams& params);

/**
 * @brief Sigmoid activation operation (LOGISTIC)
 * Used in Squeeze-and-Excite blocks for gating
 */
void Logistic(const int8_t* input_data, const int* input_dims,
              int8_t* output_data, const int* output_dims,
              const LogisticParams& params);

/**
 * @brief Mean operation (MEAN)  
 * Global average pooling over spatial dimensions
 */
void Mean(const int8_t* input_data, const int* input_dims,
          const int* axis, int num_axis,
          int8_t* output_data, const int* output_dims,
          const MeanParams& params);

/**
 * @brief Softmax activation operation (SOFTMAX)
 * Final layer activation for classification probabilities
 */
void Softmax(const int8_t* input_data, const int* input_dims,
             int8_t* output_data, const int* output_dims,
             const SoftmaxParams& params);

/**
 * @brief Tensor Reshape operation (RESHAPE)
 * Changes tensor dimensions without moving data
 */
void Reshape(const int8_t* input_data, const int* input_dims,
             int8_t* output_data, const int* output_dims);

#endif // TENSOR_OPS_H
