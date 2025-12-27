// #include "/home/abuntu/Documents/github_Temp/cnn_da/ultis/include/MakeQuantParams.h"

#include <cmath>
#include <iostream>
#include <iomanip>

static inline void QuantizeMultiplier_TFLite_32(double double_multiplier,
                                             int32_t* quantized_multiplier,
                                             int* shift) {
  if (double_multiplier == 0.0) {
    *quantized_multiplier = 0;
    *shift = 0;
    return;
  }
  int s;
  const double q = std::frexp(double_multiplier, &s);
  long long q_fixed = llround(q * (1ll << 31));

  if (q_fixed == (1ll << 31)) {
    q_fixed >>= 1;
    ++s;
  }
  *quantized_multiplier = static_cast<int32_t>(q_fixed);
  *shift = s;
}

void MakeQuantParams_32(double Si, double Sw, double So, int32_t& M, int& shift) {
  const double real_M = (Si * Sw) / So;
  QuantizeMultiplier_TFLite_32(real_M, &M, &shift);
}

static inline void QuantizeMultiplier_TFLite_16(double double_multiplier,
                                             int16_t* quantized_multiplier,
                                             int* shift) {
  if (double_multiplier == 0.0) {
    *quantized_multiplier = 0;
    *shift = 0;
    return;
  }
  int s;
  const double q = std::frexp(double_multiplier, &s);
  // Sử dụng 15 bit cho phần nguyên, 1 bit cho dấu
  long long q_fixed = llround(q * (1ll << 15));

  if (q_fixed == (1ll << 15)) {
    q_fixed >>= 1;
    ++s;
  }
  *quantized_multiplier = static_cast<int16_t>(q_fixed);
  *shift = s;
}

void MakeQuantParams_16(double Si, double Sw, double So, int16_t& M, int& shift) {
  const double real_M = (Si * Sw) / So;
  QuantizeMultiplier_TFLite_16(real_M, &M, &shift);
}

int main() {
    double Si = 1.0;
    double Sw = 1.5378702300949953e-05;
    double So = 0.005823529325425625;



    // Tính giá trị thực
    double real_M = (Si * Sw) / So;

    // 32 bit
    int32_t M32;
    int shift32;
    MakeQuantParams_32(Si, Sw, So, M32, shift32);
    double restored_M32 = std::ldexp(static_cast<double>(M32) / (1ll << 31), shift32);

    // 16 bit
    int16_t M16;
    int shift16;
    MakeQuantParams_16(Si, Sw, So, M16, shift16);
    double restored_M16 = std::ldexp(static_cast<double>(M16) / (1ll << 15), shift16);

    // Set precision for floating-point output
    std::cout << std::fixed << std::setprecision(20);
    
    std::cout << "Si: " << Si << std::endl;
    std::cout << "Sw: " << Sw << std::endl;
    std::cout << "So: " << So << std::endl;
    std::cout << "(Si * Sw) / So: " << real_M << std::endl;
        std::cout << std::endl;
    std::cout << "(M 32bit) Restored (Si * Sw) / So: " << restored_M32 << std::endl;
    std::cout << "(M 32bit) Error: " << std::abs(real_M - restored_M32) << std::endl;
        std::cout << std::endl;
    std::cout << "(M 16bit) Restored (Si * Sw) / So: " << restored_M16 << std::endl;
    std::cout << "(M 16bit) Error: " << std::abs(real_M - restored_M16) << std::endl;

    return 0;
}

