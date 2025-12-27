#include <algorithm>
#include <cmath>
#include <limits>
#include <iostream>
#include <cstdlib>
using namespace std;

// Add missing macro definitions for TFLite checks
#define TFLITE_ABORT std::abort()
struct ArithmeticParams {
  // Shape dependent / common to data / op types.
  // BroadcastableOpCategory broadcast_category;
  // uint8_t inference params.
  int32_t input1_offset;
  int32_t input2_offset;
  int32_t output_offset;
  int32_t output_multiplier;
  int output_shift;
  // Add / Sub, not Mul, uint8_t inference params.
  int left_shift;
  int32_t input1_multiplier;
  int input1_shift;
  int32_t input2_multiplier;
  int input2_shift;

  // TODO(b/158622529): Union the following activation params.
  // uint8_t, etc, activation params.
  int32_t quantized_activation_min;
  int32_t quantized_activation_max;
  // float activation params.
  float float_activation_min;
  float float_activation_max;
  // int64_t activation params.
  int64_t int64_activation_min;
  int64_t int64_activation_max;
  // int16_t activation params.
  int16_t int16_activation_min;
  int16_t int16_activation_max;

  // Processed output dimensions.
  // Let input "a" be the one that broadcasts in the faster-changing dimension.
  // Then, after coalescing, for shapes {a0, a1, a2, a3, a4} and
  // {b0, b1, b2, b3, b4},
  // broadcast_shape[4] = b0 = a0.
  // broadcast_shape[3] = b1; a1 = 1.
  // broadcast_shape[2] = b2 = a2.
  // broadcast_shape[1] = a3; b3 = 1.
  // broadcast_shape[0] = b4 = a4.
  int broadcast_shape[5];
};
constexpr uint64_t kSignMask = 0x8000000000000000LL;
constexpr uint64_t kExponentMask = 0x7ff0000000000000LL;
constexpr int32_t kExponentShift = 52;
constexpr int32_t kExponentBias = 1023;
constexpr uint32_t kExponentIsBadNum = 0x7ff;
constexpr uint64_t kFractionMask = 0x000fffffffc00000LL;
constexpr uint32_t kFractionShift = 22;
constexpr uint32_t kFractionRoundingMask = 0x003fffff;
constexpr uint32_t kFractionRoundingThreshold = 0x00200000;

#if defined(NDEBUG)
#define TFLITE_ASSERT_FALSE (static_cast<void>(0))
#else
#define TFLITE_ASSERT_FALSE TFLITE_ABORT
#endif

#ifndef TFLITE_CHECK_EQ
#define TFLITE_CHECK_EQ(x, y) ((x) == (y)) ? (void)0 : TFLITE_ABORT
#endif
#ifndef TFLITE_DCHECK
#define TFLITE_DCHECK(condition) (condition) ? (void)0 : TFLITE_ASSERT_FALSE
#endif

#ifndef TFLITE_CHECK
#define TFLITE_CHECK(condition) (condition) ? (void)0 : TFLITE_ABORT
#endif

#ifndef TFLITE_CHECK_LE
#define TFLITE_CHECK_LE(x, y) ((x) <= (y)) ? (void)0 : TFLITE_ABORT
#endif

// Add missing macro for single rounding support
#ifndef TFLITE_SINGLE_ROUNDING
#define TFLITE_SINGLE_ROUNDING 1
#endif

//ham mo ta frexp nhung hoan toan dung integer
int64_t IntegerFrExp(double input, int* shift) {
  // Make sure our assumptions about the double layout hold.
  TFLITE_CHECK_EQ(8, sizeof(double));

  // We want to access the bits of the input double value directly, which is
  // tricky to do safely, so use a union to handle the casting.
  union {
    double double_value;
    uint64_t double_as_uint;
  } cast_union;
  cast_union.double_value = input;
  const uint64_t u = cast_union.double_as_uint;

  // If the bitfield is all zeros apart from the sign bit, this is a normalized
  // zero value, so return standard values for this special case.
  if ((u & ~kSignMask) == 0) {
    *shift = 0;
    return 0;
  }

  // Deal with NaNs and Infs, which are always indicated with a fixed pattern in
  // the exponent, and distinguished by whether the fractions are zero or
  // non-zero.
  const uint32_t exponent_part = ((u & kExponentMask) >> kExponentShift);
  if (exponent_part == kExponentIsBadNum) {
    *shift = std::numeric_limits<int>::max();
    if (u & kFractionMask) {
      // NaN, so just return zero (with the exponent set to INT_MAX).
      return 0;
    } else {
      // Infinity, so return +/- INT_MAX.
      if (u & kSignMask) {
        return std::numeric_limits<int64_t>::min();
      } else {
        return std::numeric_limits<int64_t>::max();
      }
    }
  }

  // The shift is fairly easy to extract from the high bits of the double value,
  // just by masking it out and applying a bias. The std::frexp() implementation
  // always returns values between 0.5 and 1.0 though, whereas the exponent
  // assumes 1.0 to 2.0 is the standard range, so I add on one to match that
  // interface.
  *shift = (exponent_part - kExponentBias) + 1;

  // There's an implicit high bit in the double format definition, so make sure
  // we include that at the top, and then reconstruct the rest of the fractional
  // value from the remaining fragments.
  int64_t fraction = 0x40000000 + ((u & kFractionMask) >> kFractionShift);

  // We're cutting off some bits at the bottom, so to exactly match the standard
  // frexp implementation here we'll apply rounding by adding one to the least
  // significant bit of the result if the discarded portion is over half of the
  // maximum.
  if ((u & kFractionRoundingMask) > kFractionRoundingThreshold) {
    fraction += 1;
  }
  // Negate the fraction if the sign bit was set.
  if (u & kSignMask) {
    fraction *= -1;
  }

  return fraction;
}

//ham tinh M va n - OUTPUT: 32-bit quantized_multiplier va shift
void QuantizeMultiplier_goc(double double_multiplier, int32_t* quantized_multiplier,
                        int* shift) {
#if TFLITE_SINGLE_ROUNDING
  // Single-rounding MultiplyByQuantizedMultiplier only supports positive
  // multipliers.
  // TFLITE_DCHECK(double_multiplier >= 0);
#endif
  if (double_multiplier == 0.) {
    *quantized_multiplier = 0;
    *shift = 0;
    return;
  }
#ifdef TFLITE_EMULATE_FLOAT
  // If we're trying to avoid the use of floating-point instructions (for
  // example on microcontrollers) then use an alternative implementation
  // that only requires integer and bitwise operations. To enable this, you
  // need to set the define during the build process for your platform.
  int64_t q_fixed = IntegerFrExp(double_multiplier, shift);
#else   // TFLITE_EMULATE_FLOAT
  const double q = std::frexp(double_multiplier, shift);
  auto q_fixed = static_cast<int64_t>(round(q * (1LL << 31))); // Tính toán với 31-bit precision
#endif  // TFLITE_EMULATE_FLOAT
  TFLITE_CHECK(q_fixed <= (1LL << 31));
  if (q_fixed == (1LL << 31)) {
    q_fixed /= 2;
    ++*shift;
  }
  TFLITE_CHECK_LE(q_fixed, std::numeric_limits<int32_t>::max());
  // A shift amount smaller than -31 would cause all bits to be shifted out
  // and thus all results would be zero. We implement that instead with
  // q_fixed==0, so as to avoid hitting issues with right-shift
  // operations with shift amounts greater than 31. Note that this happens
  // roughly when abs(double_multiplier) < 2^-31 and the present handling means
  // that we're effectively flushing tiny double_multiplier's to zero.
  // We could conceivably handle values in the range (roughly) [32, 63]
  // as 'denormals' i.e. (shift==0, q_fixed < 2^30). In that point of view
  // the present handling is just doing 'flush denormals to zero'. We could
  // reconsider and actually generate nonzero denormals if a need arises.
  if (*shift < -31) {
    *shift = 0;
    q_fixed = 0;
  }
#if TFLITE_SINGLE_ROUNDING
  // Single-rounding MultiplyByQuantizedMultiplier doesn't support a shift > 30,
  // saturate it.
  if (*shift > 30) {
    *shift = 30;
    q_fixed = (1LL << 31) - 1;
  }
#endif
  *quantized_multiplier = static_cast<int32_t>(q_fixed); // Output: 32-bit signed integer
}

//ham tinh M va n - OUTPUT: 32-bit quantized_multiplier va shift
void QuantizeMultiplier_sua(double double_multiplier, int32_t* quantized_multiplier,
                        int* shift) {
#if TFLITE_SINGLE_ROUNDING
  // Single-rounding MultiplyByQuantizedMultiplier only supports positive
  // multipliers.
  // TFLITE_DCHECK(double_multiplier >= 0);
#endif
  if (double_multiplier == 0.) {
    *quantized_multiplier = 0;
    *shift = 0;
    return;
  }

  int32_t temp_quantized_multiplier;
  // int temp_shift;

#ifdef TFLITE_EMULATE_FLOAT
  // If we're trying to avoid the use of floating-point instructions (for
  // example on microcontrollers) then use an alternative implementation
  // that only requires integer and bitwise operations. To enable this, you
  // need to set the define during the build process for your platform.
  int64_t q_fixed = IntegerFrExp(double_multiplier, shift);
#else   // TFLITE_EMULATE_FLOAT
  const double q = std::frexp(double_multiplier, shift);
  auto q_fixed = static_cast<int64_t>(round(q * (1LL << 31)));
#endif  // TFLITE_EMULATE_FLOAT
  TFLITE_CHECK(q_fixed <= (1LL << 31));
  if (q_fixed == (1LL << 31)) {
    q_fixed /= 2;
    ++*shift;
  }
  TFLITE_CHECK_LE(q_fixed, std::numeric_limits<int32_t>::max());
  // A shift amount smaller than -31 would cause all bits to be shifted out
  // and thus all results would be zero. We implement that instead with
  // q_fixed==0, so as to avoid hitting issues with right-shift
  // operations with shift amounts greater than 31. Note that this happens
  // roughly when abs(double_multiplier) < 2^-31 and the present handling means
  // that we're effectively flushing tiny double_multiplier's to zero.
  // We could conceivably handle values in the range (roughly) [32, 63]
  // as 'denormals' i.e. (shift==0, q_fixed < 2^30). In that point of view
  // the present handling is just doing 'flush denormals to zero'. We could
  // reconsider and actually generate nonzero denormals if a need arises.
  if (*shift < -31) {
    *shift = 0;
    q_fixed = 0;
  }
#if TFLITE_SINGLE_ROUNDING
  // Single-rounding MultiplyByQuantizedMultiplier doesn't support a shift > 30,
  // saturate it.
  if (*shift > 30) {
    *shift = 30;
    q_fixed = (1LL << 31) - 1;
  }
#endif
  temp_quantized_multiplier = static_cast<int32_t>(q_fixed);
  // *quantized_multiplier = static_cast<int32_t>(q_fixed);

  // Tính toán quantized_multiplier từ temp_quantized_multiplier
  // quantized_multiplier = làm tròn(temp_quantized_multiplier / 2^16)
  int32_t rounded_div = static_cast<int32_t>(round(static_cast<double>(temp_quantized_multiplier) / (1 << 16)));
// Nhân lại 2^16 → xoá 16 bit thấp
temp_quantized_multiplier = rounded_div * (1 << 16);

// Gán kết quả cuối
*quantized_multiplier = temp_quantized_multiplier;       // Gán shift = temp_shift + 16
  // *shift = temp_shift + 16;
  // *shift = temp_shift + 21;
}

void QuantizeMultiplier_sua1(double double_multiplier, int32_t* quantized_multiplier,
                        int* shift) {
#if TFLITE_SINGLE_ROUNDING
  // Single-rounding MultiplyByQuantizedMultiplier only supports positive
  // multipliers.
  // TFLITE_DCHECK(double_multiplier >= 0);
#endif
  if (double_multiplier == 0.) {
    *quantized_multiplier = 0;
    *shift = 0;
    return;
  }

  int32_t temp_quantized_multiplier;
  int temp_shift;

#ifdef TFLITE_EMULATE_FLOAT
  // If we're trying to avoid the use of floating-point instructions (for
  // example on microcontrollers) then use an alternative implementation
  // that only requires integer and bitwise operations. To enable this, you
  // need to set the define during the build process for your platform.
  int64_t q_fixed = IntegerFrExp(double_multiplier, &temp_shift);
#else   // TFLITE_EMULATE_FLOAT
  const double q = std::frexp(double_multiplier, &temp_shift);
  auto q_fixed = static_cast<int64_t>(round(q * (1LL << 31)));
#endif  // TFLITE_EMULATE_FLOAT
  TFLITE_CHECK(q_fixed <= (1LL << 31));
  if (q_fixed == (1LL << 31)) {
    q_fixed /= 2;
    ++temp_shift;
  }
  TFLITE_CHECK_LE(q_fixed, std::numeric_limits<int32_t>::max());
  // A shift amount smaller than -31 would cause all bits to be shifted out
  // and thus all results would be zero. We implement that instead with
  // q_fixed==0, so as to avoid hitting issues with right-shift
  // operations with shift amounts greater than 31. Note that this happens
  // roughly when abs(double_multiplier) < 2^-31 and the present handling means
  // that we're effectively flushing tiny double_multiplier's to zero.
  // We could conceivably handle values in the range (roughly) [32, 63]
  // as 'denormals' i.e. (shift==0, q_fixed < 2^30). In that point of view
  // the present handling is just doing 'flush denormals to zero'. We could
  // reconsider and actually generate nonzero denormals if a need arises.
  if (temp_shift < -31) {
    temp_shift = 0;
    q_fixed = 0;
  }
#if TFLITE_SINGLE_ROUNDING
  // Single-rounding MultiplyByQuantizedMultiplier doesn't support a shift > 30,
  // saturate it.
  if (temp_shift > 30) {
    temp_shift = 30;
    q_fixed = (1LL << 31) - 1;
  }
#endif
  temp_quantized_multiplier = static_cast<int32_t>(q_fixed);
  // *quantized_multiplier = static_cast<int32_t>(q_fixed);

  // Tính toán quantized_multiplier từ temp_quantized_multiplier
  // quantized_multiplier = làm tròn(temp_quantized_multiplier / 2^16)
  *quantized_multiplier = static_cast<int32_t>(round(static_cast<double>(temp_quantized_multiplier) / (1 << 16)));
      // Gán shift = temp_shift + 16
  *shift = temp_shift + 16;
}

//nhan M voi (x-zx).(y-zy)
int32_t MultiplyByQuantizedMultiplier(int32_t x, int32_t quantized_multiplier,
                                      int shift) {
  TFLITE_DCHECK(quantized_multiplier >= 0);
  TFLITE_DCHECK(shift >= -31 && shift <= 30);

  const int64_t total_shift = 31 - shift;
  const int64_t round = static_cast<int64_t>(1) << (total_shift - 1);
  int64_t result = x * static_cast<int64_t>(quantized_multiplier) + round;
  result = result >> total_shift;

  TFLITE_DCHECK(result >= std::numeric_limits<int32_t>::min() &&
                result <= std::numeric_limits<int32_t>::max());
  return static_cast<int32_t>(result);
}


//ham nhan cho ra int 8bit
inline void MulElementwise(int size, const ArithmeticParams& params,
                           const int8_t* input1_data,
                           const int8_t* input2_data, int8_t* output_data) {
  for (int i = 0; i < size; ++i) {
    const int32_t input1_val = params.input1_offset + input1_data[i];
    const int32_t input2_val = params.input2_offset + input2_data[i];
    const int32_t unclamped_result =
        params.output_offset +
        MultiplyByQuantizedMultiplier(input1_val * input2_val,
                                      params.output_multiplier,
                                      params.output_shift);
    const int32_t clamped_output =
        std::min(params.quantized_activation_max,
                 std::max(params.quantized_activation_min, unclamped_result));
    output_data[i] = static_cast<int8_t>(clamped_output);
  }
}


// Add a simple test function to verify both QuantizeMultiplier versions work
int main() {
    // Input parameters (can be modified as needed)
    float Si = 0.6951375603675842;
    float Sw = 0.00390625;
    float So = 0.37880805134773254;
    int32_t Zi = -12;
    int32_t Zw = -128;
    int32_t Zo = -127;
    int8_t x = 16;
    int8_t w = 127;
    
    // Calculate double_multiplier
    double double_multiplier = (Si * Sw) / So;
    
    // Test with original QuantizeMultiplier_goc
    int32_t quantized_multiplier_goc;
    int shift_goc;
    QuantizeMultiplier_goc(double_multiplier, &quantized_multiplier_goc, &shift_goc);
    
    // Test with modified QuantizeMultiplier_sua
    int32_t quantized_multiplier_sua;
    int shift_sua;
    QuantizeMultiplier_sua(double_multiplier, &quantized_multiplier_sua, &shift_sua);
    
    // Setup ArithmeticParams for original version
    ArithmeticParams params_goc;
    params_goc.input1_offset = -Zi;
    params_goc.input2_offset = -Zw;
    params_goc.output_offset = Zo;
    params_goc.output_multiplier = quantized_multiplier_goc;
    params_goc.output_shift = shift_goc;
    params_goc.quantized_activation_min = -128;
    params_goc.quantized_activation_max = 127;
    
    // Setup ArithmeticParams for modified version
    ArithmeticParams params_sua;
    params_sua.input1_offset = -Zi;
    params_sua.input2_offset = -Zw;
    params_sua.output_offset = Zo;
    params_sua.output_multiplier = quantized_multiplier_sua;
    params_sua.output_shift = shift_sua;
    params_sua.quantized_activation_min = -128;
    params_sua.quantized_activation_max = 127;
    
    // Create test data
    int8_t input1_data[] = {x};
    int8_t input2_data[] = {w};
    int8_t output_data_goc[1];
    int8_t output_data_sua[1];
    
    // Test MulElementwise with original parameters
    MulElementwise(1, params_goc, input1_data, input2_data, output_data_goc);
    
    // Test MulElementwise with modified parameters
    MulElementwise(1, params_sua, input1_data, input2_data, output_data_sua);
    
    // Display results
    cout << "=== Comparison Results ===" << endl;
    cout << "Double multiplier: " << double_multiplier << endl;
    cout << "Input1 (x): " << (int)x << ", Input2 (w): " << (int)w << endl;
    cout << endl;
    
    cout << "QuantizeMultiplier_goc:" << endl;
    cout << "  Quantized multiplier: " << quantized_multiplier_goc << endl;
    cout << "  Shift: " << shift_goc << endl;
    cout << "  MulElementwise output: " << (int)output_data_goc[0] << endl;
    cout << endl;
    
    cout << "QuantizeMultiplier_sua:" << endl;
    cout << "  Quantized multiplier: " << quantized_multiplier_sua << endl;
    cout << "  Shift: " << shift_sua << endl;
    cout << "  MulElementwise output: " << (int)output_data_sua[0] << endl;
    cout << endl;
    
    cout << "Difference in output: " << (int)output_data_goc[0] - (int)output_data_sua[0] << endl;
    
    return 0;
}
