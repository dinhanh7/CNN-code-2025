void QuantizeMultiplier(double double_multiplier, int32_t* quantized_multiplier,
                        int* shift) {
#if TFLITE_SINGLE_ROUNDING
  // Single-rounding MultiplyByQuantizedMultiplier only supports positive
  // multipliers.
  // TFLITE_DCHECK(double_multiplier >= 0);
#endif

  // ===============================
  // 1. Xử lý trường hợp đặc biệt
  // ===============================
  if (double_multiplier == 0.) {
    *quantized_multiplier = 0;
    *shift = 0;
    return;
  }

  // ===============================
  // 2. Khai báo biến tạm 16-bit
  // ===============================
  int16_t quantized_multiplier_16bit = 0;
  int local_shift = 0;

#ifdef TFLITE_EMULATE_FLOAT
  // ===============================
  // 3. Nếu dùng IntegerFrExp (tránh float)
  // ===============================
  int64_t q_fixed = IntegerFrExp(double_multiplier, &local_shift);
  // Giảm xuống 16-bit precision (tương đương 15 bit fraction + sign)
  q_fixed >>= 16;
#else
  // ===============================
  // 3. Tính toán thông thường (floating-point)
  // ===============================
  const double q = std::frexp(double_multiplier, &local_shift);
  auto q_fixed = static_cast<int64_t>(TfLiteRound(q * (1LL << 15))); // 16-bit precision
#endif  // TFLITE_EMULATE_FLOAT

  // ===============================
  // 4. Giới hạn phạm vi hợp lệ của 16-bit
  // ===============================
  TFLITE_CHECK(q_fixed <= (1LL << 15));
  if (q_fixed == (1LL << 15)) {
    q_fixed /= 2;
    ++local_shift;
  }

  if (q_fixed > std::numeric_limits<int16_t>::max()) {
    q_fixed = std::numeric_limits<int16_t>::max();
  } else if (q_fixed < std::numeric_limits<int16_t>::min()) {
    q_fixed = std::numeric_limits<int16_t>::min();
  }

  // ===============================
  // 5. Gán giá trị ra biến 16-bit
  // ===============================
  quantized_multiplier_16bit = static_cast<int16_t>(q_fixed);
  *shift = local_shift;

  // ===============================
  // 6. Làm sạch và copy sang 32-bit
  // ===============================
  // Chỉ giữ 16 bit thấp, 16 bit cao = 0
  // Vì yêu cầu đề bài: quantized_multiplier là positive real number,
  // nên ta zero-extend (không sign-extend)
  *quantized_multiplier = static_cast<int32_t>(static_cast<uint16_t>(quantized_multiplier_16bit));

  // ===============================
  // 7. Xử lý trường hợp shift quá nhỏ hoặc quá lớn
  // ===============================
  if (*shift < -15) {
    *shift = 0;
    *quantized_multiplier = 0;
  }

#if TFLITE_SINGLE_ROUNDING
  if (*shift > 15) {
    *shift = 15;
    quantized_multiplier_16bit = static_cast<int16_t>((1 << 15) - 1);
    *quantized_multiplier = static_cast<int32_t>(static_cast<uint16_t>(quantized_multiplier_16bit));
  }
#endif
}
