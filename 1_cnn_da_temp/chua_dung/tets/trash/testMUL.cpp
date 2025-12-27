#include <iostream>
#include <fstream>
#include <sstream>
#include <vector>
#include <string>
#include <cstdint>
#include <cmath>
#include <stdexcept>
#include <algorithm>

// ==========================
// // Dùng hàm MakeQuantParams đã viết trước
// extern void MakeQuantParams(double Si, double Sw, double So,
//                             int32_t& M0, int& n);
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
// ==========================
// Hàm đọc dữ liệu từ file
std::vector<int> readIntVector(const std::string& path) {
    std::ifstream fin(path);
    if (!fin) throw std::runtime_error("Không mở được file " + path);
    std::vector<int> data;
    std::string token;
    while (std::getline(fin, token, ',')) {
        if (!token.empty()) data.push_back(std::stoi(token));
    }
    return data;
}

double readSingleDouble(const std::string& path) {
    std::ifstream fin(path);
    if (!fin) throw std::runtime_error("Không mở được file " + path);
    double val;
    fin >> val;
    return val;
}

int readSingleInt(const std::string& path) {
    std::ifstream fin(path);
    if (!fin) throw std::runtime_error("Không mở được file " + path);
    int val;
    fin >> val;
    return val;
}

// ==========================
// Nhân cố định-điểm giống TFLite
// Thay thế hàm MultiplyByQuantizedMultiplier cũ bằng bản mô phỏng TFLite (double-rounding)
int32_t MultiplyByQuantizedMultiplier(int32_t x, int32_t quantized_multiplier, int shift) {
    // shift > 0 => left shift trước; shift < 0 => right shift sau
    int left_shift  = shift > 0 ? shift : 0;
    int right_shift = shift > 0 ? 0 : -shift;

    // (1) Left shift (nếu có)
    int64_t shifted = static_cast<int64_t>(x) * (1ll << left_shift);

    // (2) SaturatingRoundingDoublingHighMul(shifted, quantized_multiplier)
    // Ở đây giản lược: (a * m + nudge) >> 31 (giống high mul với làm tròn)
    int64_t prod = shifted * quantized_multiplier;
    int64_t nudge = (prod >= 0) ? (1ll << 30) : -(1ll << 30);
    int32_t high = static_cast<int32_t>((prod + nudge) >> 31);

    // (3) RoundingDivideByPOT(high, right_shift)
    if (right_shift != 0) {
        int32_t mask = (1 << right_shift) - 1;
        int32_t remainder = high & mask;
        int32_t threshold = (mask >> 1) + ((high < 0) ? 1 : 0);
        high = (high >> right_shift) + (remainder > threshold);
    }
    return high;
}

// ==========================
int main() {
    try {
        // Đọc scale và zero-point
        double Si = readSingleDouble("op000_MUL_INPUT0_scales.txt");
        double Sw = readSingleDouble("op000_MUL_INPUT1_scales.txt");
        double So = readSingleDouble("op000_MUL_OFM_scales.txt");

        int Zi = readSingleInt("op000_MUL_INPUT0_zero_points.txt");
        int Zw = readSingleInt("op000_MUL_INPUT1_zero_points.txt");
        int Zo = readSingleInt("op000_MUL_OFM_zero_points.txt");

        // Đọc giá trị qin, qout
        auto qin  = readIntVector("op000_MUL_INPUT0_values(int).txt");
        auto qout = readIntVector("op000_MUL_INPUT1_values(int).txt");
        if (qin.size() != qout.size()) {
            throw std::runtime_error("Số phần tử qin và qout không khớp!");
        }

        // Tính M0 và n bằng hàm đã có
        int32_t M0; 
        int shift;
        MakeQuantParams(Si, Sw, So, M0, shift);
        std::cout << "quantized_multiplier (M0) = " << M0 << ", shift = " << shift << "\n";

        // Tính toán q_out
        std::vector<int> ofm;
        ofm.reserve(qin.size());
        for (size_t i = 0; i < qin.size(); i++) {
            int32_t acc = (qin[i] - Zi) * (qout[i] - Zw);
            int32_t scaled = MultiplyByQuantizedMultiplier(acc, M0, shift);
            int32_t q_pre = scaled + Zo;
            ofm.push_back(q_pre);
            // Debug tối giản:
            // std::cout << "i="<<i<<" acc="<<acc<<" scaled="<<scaled<<" out="<<q_pre<<"\n";
        }

        // Ghi file kết quả
        std::ofstream fout("OFM.txt");
        for (size_t i = 0; i < ofm.size(); i++) {
            fout << ofm[i];
            if (i + 1 < ofm.size()) fout << ",";
        }
        std::cout << "Hoàn thành. Kết quả đã ghi vào OFM.txt\n";
    }
    catch (const std::exception& e) {
        std::cerr << "Lỗi: " << e.what() << "\n";
        return 1;
    }
    return 0;
}

