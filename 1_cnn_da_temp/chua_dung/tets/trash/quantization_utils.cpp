#include <cstdint>
#include <cmath>

// Chuẩn TFLite: lượng tử hoá số thực "double_multiplier"
// thành (quantized_multiplier in Q31) và "shift".
// static inline void QuantizeMultiplier_TFLite(double double_multiplier,
//                                              int32_t* quantized_multiplier,
//                                              int* shift) {
//   if (double_multiplier == 0.0) {
//     *quantized_multiplier = 0;
//     *shift = 0;
//     return;
//   }
//   int s;                                    // số mũ của 2
//   const double q = std::frexp(double_multiplier, &s); // double_multiplier = q * 2^s, 0.5<=q<1
//   long long q_fixed = llround(q * (1ll << 31));       // Q31

//   if (q_fixed == (1ll << 31)) {             // xử lý tràn thành 1.0
//     q_fixed >>= 1;
//     ++s;
//   }
//   *quantized_multiplier = static_cast<int32_t>(q_fixed);
//   *shift = s;
// }

// // API bạn cần: từ Si, Sw, So -> M (Q31) và n (right-shift)
// // Định nghĩa:  (Si*Sw/So) ≈ (M / 2^31) * 2^{-n}
// static inline void MakeQuantParams(double Si, double Sw, double So,
//                                    int32_t& M, int& n) {
//   const double real_M = (Si * Sw) / So;
//   int32_t M0; int shift;
//   QuantizeMultiplier_TFLite(real_M, &M0, &shift);
//   M = M0;
//   n = -shift;  // đổi về biểu diễn M * 2^{-n}
// }
static inline void QuantizeMultiplier_TFLite(double double_multiplier,
                                             int32_t* quantized_multiplier,
                                             int* shift) {
  if (double_multiplier == 0.0) {
    *quantized_multiplier = 0;
    *shift = 0;
    return;
  }
  int s;                                    // số mũ của 2
  const double q = std::frexp(double_multiplier, &s); // double_multiplier = q * 2^s, 0.5<=q<1
  long long q_fixed = llround(q * (1ll << 31));       // Q31

  if (q_fixed == (1ll << 31)) {             // xử lý tràn thành 1.0
    q_fixed >>= 1;
    ++s;
  }
  *quantized_multiplier = static_cast<int32_t>(q_fixed);
  *shift = s;
}

// API bạn cần: từ Si, Sw, So -> M (Q31) và n (right-shift)
// Định nghĩa:  (Si*Sw/So) ≈ (M / 2^31) * 2^{-n}
static inline void MakeQuantParams(double Si, double Sw, double So,
                                   int32_t& M, int& shift) {
  // real_multiplier = (Si * Sw) / So
  const double real_M = (Si * Sw) / So;
  QuantizeMultiplier_TFLite(real_M, &M, &shift); // KHÔNG đảo dấu
}
// #include <iostream>
// int main() {
//   double Si = 0.09256085008382797, Sw = 0.010738383047282696, So = 0.33884695172309875;
//   int32_t M; int n;
//   MakeQuantParams(Si, Sw, So, M, n);
//   std::cout << "M = " << M << "\n";
//   std::cout << "n = " << n << "\n";
//   return 0;
// }

//1612621605