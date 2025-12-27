#include <algorithm>
#include <cmath>
#include <limits>
#include <iostream>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <vector>
#include <string>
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


// Function to log calculation details
void logCalculation(const string& filename, int index, int8_t input1, int8_t input2, 
                   const ArithmeticParams& params, int8_t output, bool append = true) {
    ofstream file;
    if (append) {
        file.open(filename, ios::app);
    } else {
        file.open(filename);
    }
    
    if (!file.is_open()) {
        cerr << "Error: Cannot open log file " << filename << endl;
        return;
    }
    
    // Calculate intermediate values
    const int32_t input1_val = params.input1_offset + input1;
    const int32_t input2_val = params.input2_offset + input2;
    const int32_t product = input1_val * input2_val;
    const int32_t multiplied = MultiplyByQuantizedMultiplier(product, 
                                                             params.output_multiplier,
                                                             params.output_shift);
    const int32_t unclamped_result = params.output_offset + multiplied;
    
    file << "Index: " << index << endl;
    file << "  Input1 (x): " << static_cast<int>(input1) << endl;
    file << "  Input2 (w): " << static_cast<int>(input2) << endl;
    file << "  Input1_val (x + offset): " << input1_val << endl;
    file << "  Input2_val (w + offset): " << input2_val << endl;
    file << "  Product: " << product << endl;
    file << "  Quantized_multiplier: " << params.output_multiplier << endl;
    file << "  Output_shift: " << params.output_shift << endl;
    file << "  After multiplication: " << multiplied << endl;
    file << "  Unclamped result: " << unclamped_result << endl;
    file << "  Final output: " << static_cast<int>(output) << endl;
    file << "  ---" << endl;
    
    file.close();
}

//ham nhan cho ra int 8bit with logging for goc version
inline void MulElementwise_goc_log(int size, const ArithmeticParams& params,
                                   const int8_t* input1_data,
                                   const int8_t* input2_data, int8_t* output_data,
                                   const string& log_filename) {
    // Clear log file at start
    ofstream clear_file(log_filename);
    clear_file << "=== MulElementwise Calculation Log (QuantizeMultiplier_goc) ===" << endl;
    clear_file << "Quantized_multiplier: " << params.output_multiplier << endl;
    clear_file << "Output_shift: " << params.output_shift << endl;
    clear_file << "Input1_offset: " << params.input1_offset << endl;
    clear_file << "Input2_offset: " << params.input2_offset << endl;
    clear_file << "Output_offset: " << params.output_offset << endl;
    clear_file << "=====================================" << endl;
    clear_file.close();
    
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
        
        // Log calculation details
        logCalculation(log_filename, i, input1_data[i], input2_data[i], params, output_data[i]);
    }
}

//ham nhan cho ra int 8bit with logging for sua version
inline void MulElementwise_sua_log(int size, const ArithmeticParams& params,
                                   const int8_t* input1_data,
                                   const int8_t* input2_data, int8_t* output_data,
                                   const string& log_filename) {
    // Clear log file at start
    ofstream clear_file(log_filename);
    clear_file << "=== MulElementwise Calculation Log (QuantizeMultiplier_sua) ===" << endl;
    clear_file << "Quantized_multiplier: " << params.output_multiplier << endl;
    clear_file << "Output_shift: " << params.output_shift << endl;
    clear_file << "Input1_offset: " << params.input1_offset << endl;
    clear_file << "Input2_offset: " << params.input2_offset << endl;
    clear_file << "Output_offset: " << params.output_offset << endl;
    clear_file << "=====================================" << endl;
    clear_file.close();
    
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
        
        // Log calculation details
        logCalculation(log_filename, i, input1_data[i], input2_data[i], params, output_data[i]);
    }
}

// Helper function to read comma-separated values from file
vector<int8_t> readValuesFromFile(const string& filename) {
    vector<int8_t> values;
    ifstream file(filename);
    if (!file.is_open()) {
        cerr << "Error: Cannot open file " << filename << endl;
        return values;
    }
    
    string line;
    while (getline(file, line)) {
        stringstream ss(line);
        string value;
        while (getline(ss, value, ',')) {
            // Remove whitespace
            value.erase(remove_if(value.begin(), value.end(), ::isspace), value.end());
            if (!value.empty()) {
                values.push_back(static_cast<int8_t>(stoi(value)));
            }
        }
    }
    file.close();
    return values;
}

// Helper function to save results to file
void saveResultsToFile(const string& filename, const vector<int8_t>& results) {
    ofstream file(filename);
    if (!file.is_open()) {
        cerr << "Error: Cannot create file " << filename << endl;
        return;
    }
    
    for (size_t i = 0; i < results.size(); ++i) {
        file << static_cast<int>(results[i]);
        if (i < results.size() - 1) {
            file << ",";
        }
    }
    file.close();
}

// Helper function to compare results with reference output
void compareWithReference(const vector<int8_t>& results_goc, 
                         const vector<int8_t>& results_sua,
                         const string& reference_file) {
    vector<int8_t> reference = readValuesFromFile(reference_file);
    
    cout << "=== Comparison Results ===" << endl;
    cout << "Total values processed: " << results_goc.size() << endl;
    cout << "Reference values: " << reference.size() << endl;
    
    if (reference.empty()) {
        cout << "Warning: Reference file is empty or not found" << endl;
        return;
    }
    
    size_t min_size = min({results_goc.size(), results_sua.size(), reference.size()});
    
    int matches_goc = 0, matches_sua = 0;
    int max_diff_goc = 0, max_diff_sua = 0;
    
    for (size_t i = 0; i < min_size; ++i) {
        int diff_goc = abs(static_cast<int>(results_goc[i]) - static_cast<int>(reference[i]));
        int diff_sua = abs(static_cast<int>(results_sua[i]) - static_cast<int>(reference[i]));
        
        if (diff_goc == 0) matches_goc++;
        if (diff_sua == 0) matches_sua++;
        
        max_diff_goc = max(max_diff_goc, diff_goc);
        max_diff_sua = max(max_diff_sua, diff_sua);
    }
    
    cout << endl;
    cout << "QuantizeMultiplier_goc vs reference:" << endl;
    cout << "  Exact matches: " << matches_goc << "/" << min_size 
         << " (" << (100.0 * matches_goc / min_size) << "%)" << endl;
    cout << "  Maximum difference: " << max_diff_goc << endl;
    
    cout << "QuantizeMultiplier_sua vs reference:" << endl;
    cout << "  Exact matches: " << matches_sua << "/" << min_size 
         << " (" << (100.0 * matches_sua / min_size) << "%)" << endl;
    cout << "  Maximum difference: " << max_diff_sua << endl;
    
    cout << endl;
    cout << "Comparison between goc and sua:" << endl;
    int matches_between = 0;
    int max_diff_between = 0;
    for (size_t i = 0; i < min(results_goc.size(), results_sua.size()); ++i) {
        int diff = abs(static_cast<int>(results_goc[i]) - static_cast<int>(results_sua[i]));
        if (diff == 0) matches_between++;
        max_diff_between = max(max_diff_between, diff);
    }
    cout << "  Matches between goc and sua: " << matches_between << "/" 
         << min(results_goc.size(), results_sua.size())
         << " (" << (100.0 * matches_between / min(results_goc.size(), results_sua.size())) << "%)" << endl;
    cout << "  Maximum difference: " << max_diff_between << endl;
}

int main() {
    // Input parameters (modify as needed)
    float Si = 1.0;
    float Sw = 1.5378702300949953e-05;
    float So = 0.005823529325425625;
    int32_t Zi = -128;
    int32_t Zw = -128;
    int32_t Zo = -45;
    
    // Calculate double_multiplier
    double double_multiplier = (Si * Sw) / So;
    
    // Read input data from files
    vector<int8_t> x_values = readValuesFromFile("x.txt");
    vector<int8_t> w_values = readValuesFromFile("w.txt");
    
    if (x_values.empty() || w_values.empty()) {
        cerr << "Error: Input files are empty or not found" << endl;
        return 1;
    }
    
    if (x_values.size() != w_values.size()) {
        cerr << "Warning: x.txt and w.txt have different sizes. Using minimum size." << endl;
    }
    
    size_t data_size = min(x_values.size(), w_values.size());
    cout << "Processing " << data_size << " values..." << endl;
    
    // Setup parameters for both versions
    int32_t quantized_multiplier_goc, quantized_multiplier_sua;
    int shift_goc, shift_sua;
    
    QuantizeMultiplier_goc(double_multiplier, &quantized_multiplier_goc, &shift_goc);
    QuantizeMultiplier_sua(double_multiplier, &quantized_multiplier_sua, &shift_sua);
    
    ArithmeticParams params_goc, params_sua;
    
    // Setup for original version
    params_goc.input1_offset = -Zi;
    params_goc.input2_offset = -Zw;
    params_goc.output_offset = Zo;
    params_goc.output_multiplier = quantized_multiplier_goc;
    params_goc.output_shift = shift_goc;
    params_goc.quantized_activation_min = -128;
    params_goc.quantized_activation_max = 127;
    
    // Setup for modified version
    params_sua.input1_offset = -Zi;
    params_sua.input2_offset = -Zw;
    params_sua.output_offset = Zo;
    params_sua.output_multiplier = quantized_multiplier_sua;
    params_sua.output_shift = shift_sua;
    params_sua.quantized_activation_min = -128;
    params_sua.quantized_activation_max = 127;
    
    // Process all data
    vector<int8_t> results_goc(data_size);
    vector<int8_t> results_sua(data_size);
    
    // Process with logging
    MulElementwise_goc_log(data_size, params_goc, x_values.data(), w_values.data(), 
                           results_goc.data(), "calculation_log_goc.txt");
    MulElementwise_sua_log(data_size, params_sua, x_values.data(), w_values.data(), 
                           results_sua.data(), "calculation_log_sua.txt");
    
    // Save results to files
    saveResultsToFile("out_goc.txt", results_goc);
    saveResultsToFile("out_sua.txt", results_sua);
    
    cout << "Results saved to out_goc.txt and out_sua.txt" << endl;
    cout << "Calculation logs saved to calculation_log_goc.txt and calculation_log_sua.txt" << endl;
    
    // Display quantization parameters
    cout << endl << "=== Quantization Parameters ===" << endl;
    cout << "Double multiplier: " << double_multiplier << endl;
    cout << "QuantizeMultiplier_goc: M=" << quantized_multiplier_goc << ", shift=" << shift_goc << endl;
    cout << "QuantizeMultiplier_sua: M=" << quantized_multiplier_sua << ", shift=" << shift_sua << endl;
    cout << endl;
    
    // Compare with reference output
    compareWithReference(results_goc, results_sua, "output.txt");
    
    return 0;
}
