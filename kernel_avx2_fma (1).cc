/* Copyright 2019 Google LLC. All Rights Reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <typeinfo>
#include <stdexcept>

#include "ruy/check_macros.h"
#include "ruy/kernel_common.h"
#include "ruy/kernel_x86.h"
#include "ruy/opt_set.h"
#include "ruy/platform.h"
#include "ruy/profiler/instrumentation.h"

#if RUY_PLATFORM_AVX2_FMA && RUY_OPT(ASM)
void immin() {
    std::cout << "yes immin\n";
}
#include <immintrin.h>  // IWYU pragma: keep
#else
void immin() {
    std::cout << "no immin\n";
}
#endif

namespace ruy {

#if !(RUY_PLATFORM_AVX2_FMA && RUY_OPT(ASM))

void Kernel8bitAvx2(const KernelParams8bit<8, 8>&) {
  // CPU-ID-based checks should disable the path that would reach this point.
  std::cout << "chkp false\n";
  RUY_DCHECK(false);
}

void Kernel8bitAvx2SingleCol(const KernelParams8bit<8, 8>&) {
  // CPU-ID-based checks should disable the path that would reach this point.
  std::cout << "chkp scol false\n";
  RUY_DCHECK(false);
}

void KernelFloatAvx2(const KernelParamsFloat<8, 8>&) {
  // CPU-ID-based checks should disable the path that would reach this point.
  RUY_DCHECK(false);
}

void KernelFloatAvx2SingleCol(const KernelParamsFloat<8, 8>&) {
  // CPU-ID-based checks should disable the path that would reach this point.
  RUY_DCHECK(false);
}

#else  // RUY_PLATFORM_AVX2_FMA && RUY_OPT(ASM)

static constexpr int kAvx8bitBlockSize = 8;
static constexpr int kAvx8bitInnerSize = 4;

namespace {
namespace intrin_utils {

template <>
inline __m256i mm256_shuffle_epi8<Path::kAvx2Fma>(const __m256i& a,
                                                  const __m256i& b) {
  return _mm256_shuffle_epi8(a, b);
}

// Make an inline function for FMA so we can share the float kernels
// with non-FMA code.
template <>
inline __m256 MulAdd<Path::kAvx2Fma>(const __m256& a, const __m256& b,
                                     const __m256& c) {
  return _mm256_fmadd_ps(a, b, c);
}

template <>
inline __m128i mm256_extracti128_si256<Path::kAvx2Fma>(const __m256i& a,
                                                       const int imm) {
  switch (imm) {
    case 0:
      return _mm256_extracti128_si256(a, 0);
    case 1:
      return _mm256_extracti128_si256(a, 1);
    default:
      RUY_DCHECK_LT(imm, 2);
      return _mm_setzero_si128();
  }
}

__m256i mm256_blendv_epi32(const __m256i& a, const __m256i& b,
                           const __m256i& mask) {
  __m256 result =
      _mm256_blendv_ps(_mm256_castsi256_ps(a), _mm256_castsi256_ps(b),
                       _mm256_castsi256_ps(mask));
  return _mm256_castps_si256(result);
}

}  // namespace intrin_utils
}  // namespace

template <Path path>
void Kernel8bitAvx2Impl(const KernelParams8bit<8, 8>& params) {
    std::cout << "running Kernel8bitAvx2Imple\n";
    immin();
  profiler::ScopeLabel label("Kernel kAvx2Fma 8-bit");
  const std::int8_t splitter_idx_data[32] = {
      0, 4, 8, 12, 2, 6, 10, 14,  //
      1, 5, 9, 13, 3, 7, 11, 15,  //
      0, 4, 8, 12, 2, 6, 10, 14,  //
      1, 5, 9, 13, 3, 7, 11, 15  //
  };
  std::cout << "Typeof params: " << typeid(params.lhs_base_ptr).name() << "\n";
  std::cout << "start row: " << params.start_row << "   last row: " << params.last_row << "\n";
  std::cout << "start col: " << params.start_col << "   last col: " << params.last_col << "\n";
  std::cout << "depth: " << params.depth << "\n";

  std::int32_t dst_stride = 0;
  if ((params.dst_type_id == DstTypeId<std::int8_t>::kValue) ||
      (params.dst_type_id == DstTypeId<std::uint8_t>::kValue)) {
    dst_stride = params.dst_stride;
  } else if (params.dst_type_id == DstTypeId<std::int16_t>::kValue) {
    dst_stride = params.dst_stride / sizeof(std::int16_t);
  } else if (params.dst_type_id == DstTypeId<std::int32_t>::kValue) {
    dst_stride = params.dst_stride / sizeof(std::int32_t);
  } else {
    RUY_DCHECK(false);
  }

  const void* rhs_col_ptr = params.rhs_base_ptr;
  void* dst_col_ptr = params.dst_base_ptr;

  // O = ZO + M.(IW - ZI.W - I.ZW + ZI.ZW + bias) >> shift
  for (int col = params.start_col; col <= params.last_col;               // rhs col
       col += kAvx8bitBlockSize) {
    const std::int8_t* lhs_col_ptr = params.lhs_base_ptr;
    void* dst_ptr = dst_col_ptr;

    const std::int32_t lhs_zero_point = params.lhs_zero_point;
    const bool has_rhs_sums_offsets =
        (params.flags & RUY_ASM_FLAG_HAS_RHS_SUMS) && lhs_zero_point;
    std::int32_t rhs_sums_offsets[8];
    if (has_rhs_sums_offsets) {                                          // (ZW * I) for each rhs col
        throw std::runtime_error("there is ZW !!");
      const __m256i rhs_sums_offset_v = _mm256_mullo_epi32(
          _mm256_set1_epi32(lhs_zero_point),
          _mm256_loadu_si256(
              reinterpret_cast<__m256i const*>(&params.rhs_sums[col])));
      _mm256_storeu_si256(reinterpret_cast<__m256i*>(rhs_sums_offsets),
                          rhs_sums_offset_v);
    }

    for (int row = params.start_row; row <= params.last_row;             // lhs row
         row += kAvx8bitBlockSize) {
      int channel =
          (params.flags & RUY_ASM_FLAG_CHANNEL_DIMENSION_IS_COL) ? col : row;
      int multiplier_channel =
          (params.flags & RUY_ASM_FLAG_HAS_PERCHANNEL) ? channel : 0;
      const int residual_rows =
          std::min(params.dst_rows - row, kAvx8bitBlockSize);
      const int residual_cols =
          std::min(params.dst_cols - col, kAvx8bitBlockSize);

      const __m256i splitter_idx = _mm256_loadu_si256(
          reinterpret_cast<__m256i const*>(splitter_idx_data));

      __m256i accum_data_v0;
      __m256i accum_data_v1;
      __m256i accum_data_v2;
      __m256i accum_data_v3;
      __m256i accum_data_v4;
      __m256i accum_data_v5;
      __m256i accum_data_v6;
      __m256i accum_data_v7;
      __m256i accum_data_v8;
      __m256i accum_data_v9;
      __m256i accum_data_v10;
      __m256i accum_data_v11;
      __m256i accum_data_v12;
      __m256i accum_data_v13;
      __m256i accum_data_v14;
      __m256i accum_data_v15;
      /*if (!row && !col) {
        for (int i = 0; i < 8; i++)
            std::cout << params.multiplier_fixedpoint[i + multiplier_channel] << " ";
        std::cout << "\n";
      }*/

      // initial_accum_data will be the initialize of each of the
      // accum_data_* accumulator registers. We compute into it terms that are
      // identical across columns.
      __m256i initial_accum_data1 = _mm256_set1_epi64x(static_cast<std::int64_t>(params.prod_zp_depth));   // (ZW * ZI)
      __m256i initial_accum_data2 = _mm256_set1_epi64x(static_cast<std::int64_t>(params.prod_zp_depth));   // (ZW * ZI)

      __m256i m_vector = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(
            params.multiplier_fixedpoint + multiplier_channel));             // M[i] = [8 x i32]
      const __m256i m_64bit_low =
            _mm256_cvtepi32_epi64(_mm256_extracti128_si256(m_vector, 0));    // cast 4 x i32 to 4 x i64
      const __m256i m_64bit_high =
            _mm256_cvtepi32_epi64(_mm256_extracti128_si256(m_vector, 1));
      // In the channels-are-rows case, we can load bias here.
      if ((params.flags & RUY_ASM_FLAG_HAS_BIAS) &&
          !(params.flags & RUY_ASM_FLAG_CHANNEL_DIMENSION_IS_COL)) {          // + QBias if row
        __m256i bias_low = _mm256_cvtepi32_epi64(_mm256_extracti128_si256(_mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(params.bias + row)), 0));
        __m256i bias_high = _mm256_cvtepi32_epi64(_mm256_extracti128_si256(_mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(params.bias + row)), 1));
        bias_low = _mm256_mul_epi32(bias_low, m_64bit_low);
        bias_high = _mm256_mul_epi32(bias_high, m_64bit_high);                // Bias* M
        initial_accum_data1 = _mm256_add_epi64(
            initial_accum_data1, bias_low);
        initial_accum_data2 = _mm256_add_epi64(
            initial_accum_data2, bias_high);
      }

      // Adjustments common across columns.
      const std::int32_t rhs_zero_point = params.rhs_zero_point;
      if ((params.flags & RUY_ASM_FLAG_HAS_LHS_SUMS) && rhs_zero_point) {
        __m256i lhs_sum_1 = _mm256_cvtepi32_epi64(_mm256_extracti128_si256(_mm256_loadu_si256(
                reinterpret_cast<__m256i const*>(&params.lhs_sums[row])), 0));
        __m256i lhs_sum_2 = _mm256_cvtepi32_epi64(_mm256_extracti128_si256(_mm256_loadu_si256(
                reinterpret_cast<__m256i const*>(&params.lhs_sums[row])), 1));
        __m256i lhs_sums_offset1 = _mm256_mul_epi32(m_64bit_low, lhs_sum_1);              // m.W
        __m256i lhs_sums_offset2 = _mm256_mul_epi32(m_64bit_high, lhs_sum_2);
        std::int64_t l1[4], l2[4];
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(l1), lhs_sums_offset1);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(l2), lhs_sums_offset2);  
        for (int i = 0; i < 4; i++) {
            l1[i] *= static_cast<std::int64_t>(rhs_zero_point);                 // m.W * ZI
            l2[i] *= static_cast<std::int64_t>(rhs_zero_point);
        }
        lhs_sums_offset1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(l1));
        lhs_sums_offset2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(l2));
        initial_accum_data1 =
            _mm256_sub_epi64(initial_accum_data1, lhs_sums_offset1);            // - m.W * ZI for each lhs row
        initial_accum_data2 =
            _mm256_sub_epi64(initial_accum_data2, lhs_sums_offset2);            // - m.W * ZI for each lhs row
      }
      

      // Adjustments differing across columns.
      if (has_rhs_sums_offsets) {                                             // - ZW * I for each rhs col
        throw std::runtime_error("there is ZW !!\n");
        accum_data_v0 = _mm256_sub_epi32(
            initial_accum_data1, _mm256_set1_epi32(rhs_sums_offsets[0]));
        accum_data_v1 = _mm256_sub_epi32(
            initial_accum_data1, _mm256_set1_epi32(rhs_sums_offsets[1]));
        accum_data_v2 = _mm256_sub_epi32(
            initial_accum_data1, _mm256_set1_epi32(rhs_sums_offsets[2]));
        accum_data_v3 = _mm256_sub_epi32(
            initial_accum_data1, _mm256_set1_epi32(rhs_sums_offsets[3]));
        accum_data_v4 = _mm256_sub_epi32(
            initial_accum_data1, _mm256_set1_epi32(rhs_sums_offsets[4]));
        accum_data_v5 = _mm256_sub_epi32(
            initial_accum_data1, _mm256_set1_epi32(rhs_sums_offsets[5]));
        accum_data_v6 = _mm256_sub_epi32(
            initial_accum_data1, _mm256_set1_epi32(rhs_sums_offsets[6]));
        accum_data_v7 = _mm256_sub_epi32(
            initial_accum_data1, _mm256_set1_epi32(rhs_sums_offsets[7]));
      } else {
        accum_data_v0 = initial_accum_data1;
        accum_data_v1 = initial_accum_data2;
        accum_data_v2 = initial_accum_data1;
        accum_data_v3 = initial_accum_data2;
        accum_data_v4 = initial_accum_data1;
        accum_data_v5 = initial_accum_data2;
        accum_data_v6 = initial_accum_data1;
        accum_data_v7 = initial_accum_data2;
        accum_data_v8 = initial_accum_data1;
        accum_data_v9 = initial_accum_data2;
        accum_data_v10 = initial_accum_data1;
        accum_data_v11 = initial_accum_data2;
        accum_data_v12 = initial_accum_data1;
        accum_data_v13 = initial_accum_data2;
        accum_data_v14 = initial_accum_data1;
        accum_data_v15 = initial_accum_data2;
      }

      // Finally, in the channels-are-columns case, load bias data here.
      if ((params.flags & RUY_ASM_FLAG_HAS_BIAS) &&
          (params.flags & RUY_ASM_FLAG_CHANNEL_DIMENSION_IS_COL)) {          // + QBias if col
        throw std::runtime_error("Bias is col !!\n");
        const __m256i bias_data = _mm256_loadu_si256(
            reinterpret_cast<const __m256i*>(params.bias + col));
        accum_data_v0 = _mm256_add_epi32(
            accum_data_v0,
            _mm256_permutevar8x32_epi32(bias_data, _mm256_set1_epi32(0)));  // = {bias_data[0] x 8}
        accum_data_v1 = _mm256_add_epi32(
            accum_data_v1,
            _mm256_permutevar8x32_epi32(bias_data, _mm256_set1_epi32(1)));  // = {bias_data[1] x 8}
        accum_data_v2 = _mm256_add_epi32(
            accum_data_v2,
            _mm256_permutevar8x32_epi32(bias_data, _mm256_set1_epi32(2)));
        accum_data_v3 = _mm256_add_epi32(
            accum_data_v3,
            _mm256_permutevar8x32_epi32(bias_data, _mm256_set1_epi32(3)));
        accum_data_v4 = _mm256_add_epi32(
            accum_data_v4,
            _mm256_permutevar8x32_epi32(bias_data, _mm256_set1_epi32(4)));
        accum_data_v5 = _mm256_add_epi32(
            accum_data_v5,
            _mm256_permutevar8x32_epi32(bias_data, _mm256_set1_epi32(5)));  // = {bias_data[5] x 8}
        accum_data_v6 = _mm256_add_epi32(
            accum_data_v6,
            _mm256_permutevar8x32_epi32(bias_data, _mm256_set1_epi32(6)));
        accum_data_v7 = _mm256_add_epi32(
            accum_data_v7,
            _mm256_permutevar8x32_epi32(bias_data, _mm256_set1_epi32(7)));
      }

      const std::int8_t* lhs_ptr = lhs_col_ptr;
      const void* rhs_ptr = rhs_col_ptr;
      /*  LHS (1 block): [l0 l1 l2 l3 l4 l5 l6 l7 l8 l9 l10 l11 l12 l13 l14 l15 l0 l1 l2 l3 l4 l5 l6 l7 l8 l9 l10 l11 l12 l13 l14 l15]
          RHS (1 block): [r0 r1 r2 r3 r4 r5 r6 r7 r8 r9 r10 r11 r12 r13 r14 r15 r0 r1 r2 r3 r4 r5 r6 r7 r8 r9 r10 r11 r12 r13 r14 r15]

          LHS part of matrix:
           [ l0  l1  l2  l3 ...
             l4  l5  l6  l7       RHS part of matrix:
             l8  l9 l10 l11        [r0  r4  r8 r12  r0  r4  r8 r12 ...
            l12 l13 l14 l15         r1  r5  r9 r13  r1  r5  r9 r13
             l0  l1  l2  l3         r2  r6 r10 r14  r2  r6 r10 r14
             l4  l5  l6  l7         r3  r7 r11 r15  r3  r7 r11 r15]
             l8  l9 l10 l11         ...
            l12 l13 l14 l15]
            ...
      */
      for (int d = 0; d < params.depth; d += kAvx8bitInnerSize) {          // += (W.I)[i][j]
        const __m256i lhs_data =
            _mm256_load_si256(reinterpret_cast<const __m256i*>(lhs_ptr));  // 32 x i8
        const std::int8_t* rhs_num = static_cast<const std::int8_t*>(rhs_ptr);


        const __m256i lhs_data_split =
            _mm256_shuffle_epi8(lhs_data, splitter_idx);  /*0, 4, 8, 12, 2, 6, 10, 14,  
                                                            1, 5, 9, 13, 3, 7, 11, 15,  
                                                            0, 4, 8, 12, 2, 6, 10, 14,  
                                                            1, 5, 9, 13, 3, 7, 11, 15  */
        const __m256i lhs_data_split_expand_bottom =
            _mm256_cvtepi8_epi16(_mm256_extracti128_si256(lhs_data_split, 0));
        const __m256i lhs_data_split_expand_top =
            _mm256_cvtepi8_epi16(_mm256_extracti128_si256(lhs_data_split, 1));
        
        const __m256i lhs_data_split_expand_bottom1 = _mm256_cvtepi16_epi32(_mm256_extracti128_si256(lhs_data_split_expand_bottom, 0));  // 0, 4, 8, 12, 2, 6, 10, 14, 
        const __m256i lhs_data_split_expand_bottom2 = _mm256_cvtepi16_epi32(_mm256_extracti128_si256(lhs_data_split_expand_bottom, 1));  // 1, 5, 9, 13, 3, 7, 11, 15, 
        const __m256i lhs_data_split_expand_top1 = _mm256_cvtepi16_epi32(_mm256_extracti128_si256(lhs_data_split_expand_top, 0));  // 0, 4, 8, 12, 2, 6, 10, 14, 
        const __m256i lhs_data_split_expand_top2 = _mm256_cvtepi16_epi32(_mm256_extracti128_si256(lhs_data_split_expand_top, 1));  // 1, 5, 9, 13, 3, 7, 11, 15, 

        // Take bytes 0, 1, 4, 5, 8, 9, ... expanded to 16-bit.
        __m256i lhs_0 = _mm256_cvtepi32_epi64(_mm256_extracti128_si256(lhs_data_split_expand_bottom1, 0));  // 0, 4, 8, 12,
        __m256i lhs_1 = _mm256_cvtepi32_epi64(_mm256_extracti128_si256(lhs_data_split_expand_bottom2, 0));  // 1, 5, 9, 13,
        __m256i lhs_2 = _mm256_cvtepi32_epi64(_mm256_extracti128_si256(lhs_data_split_expand_bottom1, 1));  // 2, 6, 10, 14,
        __m256i lhs_3 = _mm256_cvtepi32_epi64(_mm256_extracti128_si256(lhs_data_split_expand_bottom2, 1));  // 3, 7, 11, 15, 
        __m256i lhs_4 = _mm256_cvtepi32_epi64(_mm256_extracti128_si256(lhs_data_split_expand_top1, 0));
        __m256i lhs_5 = _mm256_cvtepi32_epi64(_mm256_extracti128_si256(lhs_data_split_expand_top2, 0));
        __m256i lhs_6 = _mm256_cvtepi32_epi64(_mm256_extracti128_si256(lhs_data_split_expand_top1, 1));
        __m256i lhs_7 = _mm256_cvtepi32_epi64(_mm256_extracti128_si256(lhs_data_split_expand_top2, 1));

        lhs_0 = _mm256_mul_epi32(m_64bit_low, lhs_0);
        lhs_1 = _mm256_mul_epi32(m_64bit_low, lhs_1);
        lhs_2 = _mm256_mul_epi32(m_64bit_low, lhs_2);
        lhs_3 = _mm256_mul_epi32(m_64bit_low, lhs_3);
        lhs_4 = _mm256_mul_epi32(m_64bit_high, lhs_4);
        lhs_5 = _mm256_mul_epi32(m_64bit_high, lhs_5);
        lhs_6 = _mm256_mul_epi32(m_64bit_high, lhs_6);
        lhs_7 = _mm256_mul_epi32(m_64bit_high, lhs_7);


        auto process_column = [=](__m256i& rhs_0, __m256i& rhs_1,
                                    __m256i& rhs_2, __m256i& rhs_3,
                                  __m256i& accum0, __m256i& accum1) {
          std::int64_t acc[8];
          std::int64_t inp[4];
          _mm256_storeu_si256(reinterpret_cast<__m256i*>(acc), lhs_0);
          _mm256_storeu_si256(reinterpret_cast<__m256i*>(&acc[4]), lhs_4);
          _mm256_storeu_si256(reinterpret_cast<__m256i*>(inp), rhs_0);
          for (int i = 0; i < 4; i++) {
            acc[i] *= inp[i];
            acc[i + 4] *= inp[i];
          }
          accum0 = _mm256_add_epi64(accum0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(acc)));
          accum1 = _mm256_add_epi64(accum1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(&acc[4])));

          _mm256_storeu_si256(reinterpret_cast<__m256i*>(acc), lhs_1);
          _mm256_storeu_si256(reinterpret_cast<__m256i*>(&acc[4]), lhs_5);
          _mm256_storeu_si256(reinterpret_cast<__m256i*>(inp), rhs_1);
          for (int i = 0; i < 4; i++) {
            acc[i] *= inp[i];
            acc[i + 4] *= inp[i];
          }
          accum0 = _mm256_add_epi64(accum0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(acc)));
          accum1 = _mm256_add_epi64(accum1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(&acc[4])));

          _mm256_storeu_si256(reinterpret_cast<__m256i*>(acc), lhs_2);
          _mm256_storeu_si256(reinterpret_cast<__m256i*>(&acc[4]), lhs_6);
          _mm256_storeu_si256(reinterpret_cast<__m256i*>(inp), rhs_2);
          for (int i = 0; i < 4; i++) {
            acc[i] *= inp[i];
            acc[i + 4] *= inp[i];
          }
          accum0 = _mm256_add_epi64(accum0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(acc)));
          accum1 = _mm256_add_epi64(accum1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(&acc[4])));

          _mm256_storeu_si256(reinterpret_cast<__m256i*>(acc), lhs_3);
          _mm256_storeu_si256(reinterpret_cast<__m256i*>(&acc[4]), lhs_7);
          _mm256_storeu_si256(reinterpret_cast<__m256i*>(inp), rhs_3);
          for (int i = 0; i < 4; i++) {
            acc[i] *= inp[i];
            acc[i + 4] *= inp[i];
          }
          accum0 = _mm256_add_epi64(accum0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(acc)));
          accum1 = _mm256_add_epi64(accum1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(&acc[4])));
        };
        /* [l0.r00 + l1.r01 + l2.r10 + l3.r11 + l4.r20 + l5.r21 + ...] */
        __m256i tmp0, tmp1, tmp2, tmp3;
        tmp0 = _mm256_set1_epi64x(static_cast<std::int64_t>(rhs_num[0]));     // [0 0 0 0 0 0 0 0]
        tmp1 = _mm256_set1_epi64x(static_cast<std::int64_t>(rhs_num[1]));  // [1 1 1 1 1 1 1 1]
        tmp2 = _mm256_set1_epi64x(static_cast<std::int64_t>(rhs_num[2]));  // [2 2 2 2 2 2 2 2]
        tmp3 = _mm256_set1_epi64x(static_cast<std::int64_t>(rhs_num[3]));  // [3 3 3 3 3 3 3 3]
        process_column(tmp0, tmp1, tmp2, tmp3, accum_data_v0, accum_data_v1);
        /*  + [l0.r00 + l1.r01, l4.r00 + l5.r01, l8.r00 + l9.r01, l12.r00 + l13.r01, ...]
            + [l2.r10 + l3.r11, l6.r10 + l7.r11, l10.r10 + l11.r11, l14.r00 + l15.r01, ...]
        */
        /*  + [l0.r20 + l1.r21, l4.r20 + l5.r21, l8.r20 + l9.r21, ...]
            + [l2.r30 + l3.r31, l6.r30 + l7.r31, l10.r30 + l11.r31, ...]
        */

        tmp0 = _mm256_set1_epi64x(static_cast<std::int64_t>(rhs_num[4]));
        tmp1 = _mm256_set1_epi64x(static_cast<std::int64_t>(rhs_num[5]));
        tmp2 = _mm256_set1_epi64x(static_cast<std::int64_t>(rhs_num[6]));
        tmp3 = _mm256_set1_epi64x(static_cast<std::int64_t>(rhs_num[7]));
        process_column(tmp0, tmp1, tmp2, tmp3, accum_data_v2, accum_data_v3);
        /*  + [l0.r40 + l1.r41, l4.r40 + l5.r41, l8.r40 + l9.r41, ...]
            + [l2.r50 + l3.r51, l6.r50 + l7.r51, l10.r50 + l11.r51, ...]
        */
        /*  + [l0.r60 + l1.r61, l4.r60 + l5.r61, l8.r60 + l9.r61, ...]
            + [l2.r70 + l3.r71, l6.r70 + l7.r71, l10.r70 + l11.r71, ...]
        */

        tmp0 = _mm256_set1_epi64x(static_cast<std::int64_t>(rhs_num[8]));
        tmp1 = _mm256_set1_epi64x(static_cast<std::int64_t>(rhs_num[9]));
        tmp2 = _mm256_set1_epi64x(static_cast<std::int64_t>(rhs_num[10]));
        tmp3 = _mm256_set1_epi64x(static_cast<std::int64_t>(rhs_num[11]));
        process_column(tmp0, tmp1, tmp2, tmp3, accum_data_v4, accum_data_v5);
        /*  + [l0.r80 + l1.r81, l4.r80 + l5.r81, l8.r80 + l9.r81, ...]
            + [l2.r90 + l3.r91, l6.r90 + l7.r91, l10.r90 + l11.r91, ...]
        */

        tmp0 = _mm256_set1_epi64x(static_cast<std::int64_t>(rhs_num[12]));
        tmp1 = _mm256_set1_epi64x(static_cast<std::int64_t>(rhs_num[13]));
        tmp2 = _mm256_set1_epi64x(static_cast<std::int64_t>(rhs_num[14]));
        tmp3 = _mm256_set1_epi64x(static_cast<std::int64_t>(rhs_num[15]));
        process_column(tmp0, tmp1, tmp2, tmp3, accum_data_v6, accum_data_v7);

        tmp0 = _mm256_set1_epi64x(static_cast<std::int64_t>(rhs_num[16]));
        tmp1 = _mm256_set1_epi64x(static_cast<std::int64_t>(rhs_num[17]));
        tmp2 = _mm256_set1_epi64x(static_cast<std::int64_t>(rhs_num[18]));
        tmp3 = _mm256_set1_epi64x(static_cast<std::int64_t>(rhs_num[19]));
        process_column(tmp0, tmp1, tmp2, tmp3, accum_data_v8, accum_data_v9);

        tmp0 = _mm256_set1_epi64x(static_cast<std::int64_t>(rhs_num[20]));
        tmp1 = _mm256_set1_epi64x(static_cast<std::int64_t>(rhs_num[21]));
        tmp2 = _mm256_set1_epi64x(static_cast<std::int64_t>(rhs_num[22]));
        tmp3 = _mm256_set1_epi64x(static_cast<std::int64_t>(rhs_num[23]));
        process_column(tmp0, tmp1, tmp2, tmp3, accum_data_v10, accum_data_v11);

        tmp0 = _mm256_set1_epi64x(static_cast<std::int64_t>(rhs_num[24]));
        tmp1 = _mm256_set1_epi64x(static_cast<std::int64_t>(rhs_num[25]));
        tmp2 = _mm256_set1_epi64x(static_cast<std::int64_t>(rhs_num[26]));
        tmp3 = _mm256_set1_epi64x(static_cast<std::int64_t>(rhs_num[27]));
        process_column(tmp0, tmp1, tmp2, tmp3, accum_data_v12, accum_data_v13);

        tmp0 = _mm256_set1_epi64x(static_cast<std::int64_t>(rhs_num[28]));
        tmp1 = _mm256_set1_epi64x(static_cast<std::int64_t>(rhs_num[29]));
        tmp2 = _mm256_set1_epi64x(static_cast<std::int64_t>(rhs_num[30]));
        tmp3 = _mm256_set1_epi64x(static_cast<std::int64_t>(rhs_num[31]));
        process_column(tmp0, tmp1, tmp2, tmp3, accum_data_v14, accum_data_v15);

        lhs_ptr += kAvx8bitBlockSize * kAvx8bitInnerSize;
        rhs_ptr = static_cast<const void*>(
            static_cast<const char*>(rhs_ptr) +
            kAvx8bitBlockSize * kAvx8bitInnerSize * params.rhs_scalar_size);
      }

      if (params.dst_type_id != DstTypeId<std::int32_t>::kValue) {
        __m256i m_vector;
        __m256i e_vector;
        // Does not make use of RUY_ASM_FLAG_NEEDS_LEFT_SHIFT.
        //for (int i = 0; i < 8; i++) 
          //  std::cout << params.multiplier_fixedpoint[i + multiplier_channel] << " ";
        //std::cout << "\n";
        m_vector = _mm256_set1_epi32(1);                       // M = [1]
                                                                             // M[i] = [8 x i32]
        e_vector = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(
            params.multiplier_exponent + multiplier_channel));               // E[i] = [8 x i32]

        const __m256i m_64bit_low1 =
            _mm256_cvtepi32_epi64(_mm256_extracti128_si256(m_vector, 0));  // cast 4 x i32 to 4 x i64
        const __m256i m_64bit_high1 =
            _mm256_cvtepi32_epi64(_mm256_extracti128_si256(m_vector, 1));

        const __m256i zero_vector = _mm256_setzero_si256();
        const __m256i left_shift = _mm256_max_epi32(e_vector, zero_vector);       // max[i] {e, 0}
        const __m256i neg_e_vector = _mm256_sub_epi32(zero_vector, e_vector);
        const __m256i right_shift = _mm256_max_epi32(neg_e_vector, zero_vector);  // max[i] {-e, 0}
        const __m256i final_right_shift = _mm256_set1_epi32(31);                 // [8 x int32(31)]
        const __m256i final_right_shift_low = _mm256_cvtepi32_epi64(             // [4 x int64(31)]
            _mm256_extracti128_si256(final_right_shift, 0));
        const __m256i final_right_shift_high = _mm256_cvtepi32_epi64(
            _mm256_extracti128_si256(final_right_shift, 1));
        const __m256i convert_to_unsigned_64 =
            _mm256_set1_epi64x(0x8000000000000000);                              // [2^63]

        __m256i post_scaling_offset = _mm256_setzero_si256();                    // ZO = [0]
        // A "half" added for rounding prior to truncation of 64-bit value.
        const __m256i offset_vector = _mm256_add_epi64(                          // [2^63 + 2^30]
            _mm256_slli_epi64(_mm256_set1_epi64x(1), 30),
            convert_to_unsigned_64);

        if (params.dst_zero_point) {
          post_scaling_offset = _mm256_set1_epi32(params.dst_zero_point);        // ZO
        }

        const __m256i repack_perm = _mm256_setr_epi32(0, 2, 4, 6, 1, 3, 5, 7);

        
        const bool transpose_around_multiplier =
            (params.flags & RUY_ASM_FLAG_HAS_PERCHANNEL) &&
            (params.flags & RUY_ASM_FLAG_CHANNEL_DIMENSION_IS_COL);
        if (transpose_around_multiplier) {
          // Transpose the 8x8 accumulators block. Will be un-transposed below
          // after the multplier implementation.
          throw std::runtime_error("there r transpose !!!!!\n");
          intrin_utils::mm256_transpose8x8_epi32<path>(
              &accum_data_v0, &accum_data_v1, &accum_data_v2, &accum_data_v3,
              &accum_data_v4, &accum_data_v5, &accum_data_v6, &accum_data_v7);
        }

        auto rounding_right_shift = [=](__m256i& results,
                                        const __m256i& exponent) {
          // Construct the "nudge" value for each lane if the exponent is
          // greater than 0. Otherwise, the nudge is 0.
          const __m256i zeros = _mm256_setzero_si256();
          const __m256i mask_rightshift_gtz =
              _mm256_cmpgt_epi32(exponent, zeros);                         // [e > 0 ? int32max : 0]
          const __m256i one_shift_exp_minus1 = _mm256_sllv_epi32(          // [2^ (e - 1)]
              _mm256_set1_epi32(1),
              _mm256_sub_epi32(exponent, _mm256_set1_epi32(1)));
          __m256i nudge = intrin_utils::mm256_blendv_epi32(             // [e > 0 ? 2^ (e - 1) : 0]
              zeros, one_shift_exp_minus1, mask_rightshift_gtz);
          // Calculate the shifted sum (results + nudge) >> exp.
          const __m256i r_plus_nudge = _mm256_add_epi32(results, nudge);
          const __m256i shifted_sum = _mm256_srav_epi32(r_plus_nudge, exponent);

          // Identify overflow in each lane and create mask.
          const __m256i one_shift_31minus_exp = _mm256_sllv_epi32(         // [2^ (31 - e)]
              _mm256_set1_epi32(1),
              _mm256_sub_epi32(_mm256_set1_epi32(31), exponent));
          const __m256i mask_num_plus_nudge_overflow = _mm256_cmpgt_epi32(
              results, _mm256_sub_epi32(_mm256_set1_epi32(0x7fffffff), nudge));
              // [res > (2^ 31 - 1 - (e > 0 ? 2^ (e - 1) : 0)) ? int32max : 0]
          // Fill results with either (results + nudge) >> exponent or
          // 1 << (31 - exp) in the case of overflow.
          results = intrin_utils::mm256_blendv_epi32(
              shifted_sum, one_shift_31minus_exp, mask_num_plus_nudge_overflow);
              /* [res > (2^ 31 - 1 - (e > 0 ? 2^ (e - 1) : 0)) ? 
                    2^ (31 - e) : (res + (e > 0 ? 2^ (e - 1) : 0)) >> e]*/
        };
        /* Cal: round(res / 2^e) (>= 0.5 -> 1 | < 0.5 -> 0) */

        auto apply_multiplier = [=](__m256i& accum1, __m256i& accum2) {         // [4 x i64] [4 x i64]
          __m256i left_shift1 = _mm256_cvtepi32_epi64(_mm256_extracti128_si256(left_shift, 0));
          __m256i left_shift2 = _mm256_cvtepi32_epi64(_mm256_extracti128_si256(left_shift, 1));
          __m256i scaled_v_low = _mm256_sllv_epi64(accum1, left_shift1);      // [acc << max{e, 0}]
          __m256i scaled_v_high = _mm256_sllv_epi64(accum2, left_shift2);      // [acc << max{e, 0}]
          // Apply the fixed-point part of the multiplier.

          scaled_v_low = _mm256_add_epi64(scaled_v_low, offset_vector);     // acc.M + 2^63 + 2^30
          scaled_v_high = _mm256_add_epi64(scaled_v_high, offset_vector);   // force ~bit63, bit30 round up

          scaled_v_low = _mm256_srlv_epi64(scaled_v_low, final_right_shift_low); // [4 x i64 (i32 concat 0)]
          scaled_v_high =
              _mm256_srlv_epi64(scaled_v_high, final_right_shift_high);   // (acc.M + 2^63 + 2^30) >> 31

          scaled_v_high = _mm256_slli_epi64(scaled_v_high, 32);     // ((acc.M + 2^63 + 2^30) >> 31) << 32
          __m256i results =
              _mm256_blend_epi32(scaled_v_low, scaled_v_high, 0xaa);   // merge [low[0], high[0], low[1], ...]
          results = _mm256_permutevar8x32_epi32(results, repack_perm); // [7, 5, 3, 1, 6, 4, 2, 0]
          // Now do a Rounding Right Shift.
          rounding_right_shift(results, right_shift);                     // [acc >> max{-e, 0}]
          accum1 = _mm256_add_epi32(results, post_scaling_offset);         // [acc + ZO]
        };
        apply_multiplier(accum_data_v0, accum_data_v1);
        apply_multiplier(accum_data_v2, accum_data_v3);
        apply_multiplier(accum_data_v4, accum_data_v5);
        apply_multiplier(accum_data_v6, accum_data_v7);
        apply_multiplier(accum_data_v8, accum_data_v9);
        apply_multiplier(accum_data_v10, accum_data_v11);
        apply_multiplier(accum_data_v12, accum_data_v13);
        apply_multiplier(accum_data_v14, accum_data_v15);
        // See above comment: here we transpose again to undo the transposition
        // of the 8x8 block of accumulators used to implement the
        // channels-are-columns case.
        if (transpose_around_multiplier) {
          intrin_utils::mm256_transpose8x8_epi32<path>(
              &accum_data_v0, &accum_data_v2, &accum_data_v4, &accum_data_v6,
              &accum_data_v8, &accum_data_v10, &accum_data_v12, &accum_data_v14);
        }
      }
      const __m256i clamp_max_v = _mm256_set1_epi32(params.clamp_max);
      const __m256i clamp_min_v = _mm256_set1_epi32(params.clamp_min);
      const bool store_full_block = (residual_rows == kAvx8bitBlockSize) &&
                                    (residual_cols == kAvx8bitBlockSize);

      __m256i accum_data_v0_32 = accum_data_v0;
      __m256i accum_data_v1_32 = accum_data_v2;
      __m256i accum_data_v2_32 = accum_data_v4;
      __m256i accum_data_v3_32 = accum_data_v6;
      __m256i accum_data_v4_32 = accum_data_v8;
      __m256i accum_data_v5_32 = accum_data_v10;
      __m256i accum_data_v6_32 = accum_data_v12;
      __m256i accum_data_v7_32 = accum_data_v14;

      __m256i accum_data_v[kAvx8bitBlockSize];
      if (!store_full_block) {
        accum_data_v[0] = accum_data_v0_32;
        accum_data_v[1] = accum_data_v1_32;
        accum_data_v[2] = accum_data_v2_32;
        accum_data_v[3] = accum_data_v3_32;
        accum_data_v[4] = accum_data_v4_32;
        accum_data_v[5] = accum_data_v5_32;
        accum_data_v[6] = accum_data_v6_32;
        accum_data_v[7] = accum_data_v7_32;
      }

      if (params.dst_type_id == DstTypeId<std::int8_t>::kValue) {
        std::int8_t* tmp_ptr = static_cast<std::int8_t*>(dst_ptr);
        if (store_full_block) {
          accum_data_v0_32 = _mm256_min_epi32(accum_data_v0_32, clamp_max_v);
          accum_data_v0_32 = _mm256_max_epi32(accum_data_v0_32, clamp_min_v);
          accum_data_v1_32 = _mm256_min_epi32(accum_data_v1_32, clamp_max_v);
          accum_data_v1_32 = _mm256_max_epi32(accum_data_v1_32, clamp_min_v);
          accum_data_v2_32 = _mm256_min_epi32(accum_data_v2_32, clamp_max_v);
          accum_data_v2_32 = _mm256_max_epi32(accum_data_v2_32, clamp_min_v);
          accum_data_v3_32 = _mm256_min_epi32(accum_data_v3_32, clamp_max_v);
          accum_data_v3_32 = _mm256_max_epi32(accum_data_v3_32, clamp_min_v);
          accum_data_v4_32 = _mm256_min_epi32(accum_data_v4_32, clamp_max_v);
          accum_data_v4_32 = _mm256_max_epi32(accum_data_v4_32, clamp_min_v);
          accum_data_v5_32 = _mm256_min_epi32(accum_data_v5_32, clamp_max_v);
          accum_data_v5_32 = _mm256_max_epi32(accum_data_v5_32, clamp_min_v);
          accum_data_v6_32 = _mm256_min_epi32(accum_data_v6_32, clamp_max_v);
          accum_data_v6_32 = _mm256_max_epi32(accum_data_v6_32, clamp_min_v);
          accum_data_v7_32 = _mm256_min_epi32(accum_data_v7_32, clamp_max_v);
          accum_data_v7_32 = _mm256_max_epi32(accum_data_v7_32, clamp_min_v);
          intrin_utils::mm256_storeu_cvtepi32_epi8<path>(
              &tmp_ptr[0 * dst_stride], accum_data_v0_32);
          intrin_utils::mm256_storeu_cvtepi32_epi8<path>(
              &tmp_ptr[1 * dst_stride], accum_data_v1_32);
          intrin_utils::mm256_storeu_cvtepi32_epi8<path>(
              &tmp_ptr[2 * dst_stride], accum_data_v2_32);
          intrin_utils::mm256_storeu_cvtepi32_epi8<path>(
              &tmp_ptr[3 * dst_stride], accum_data_v3_32);
          intrin_utils::mm256_storeu_cvtepi32_epi8<path>(
              &tmp_ptr[4 * dst_stride], accum_data_v4_32);
          intrin_utils::mm256_storeu_cvtepi32_epi8<path>(
              &tmp_ptr[5 * dst_stride], accum_data_v5_32);
          intrin_utils::mm256_storeu_cvtepi32_epi8<path>(
              &tmp_ptr[6 * dst_stride], accum_data_v6_32);
          intrin_utils::mm256_storeu_cvtepi32_epi8<path>(
              &tmp_ptr[7 * dst_stride], accum_data_v7_32);
        } else {
          for (int j = 0; j < residual_cols; ++j) {
            __m256i result = accum_data_v[j];
            result = _mm256_min_epi32(result, clamp_max_v);
            result = _mm256_max_epi32(result, clamp_min_v);
            intrin_utils::mm256_n_storeu_cvtepi32_epi8<path>(
                tmp_ptr, residual_rows, result);
            tmp_ptr += dst_stride;
          }
        }
        dst_ptr = static_cast<void*>(static_cast<std::int8_t*>(dst_ptr) +
                                     kAvx8bitBlockSize);
      } else if (params.dst_type_id == DstTypeId<std::uint8_t>::kValue) {
        std::uint8_t* tmp_ptr = static_cast<std::uint8_t*>(dst_ptr);
        if (store_full_block) {
          accum_data_v0_32 = _mm256_min_epi32(accum_data_v0_32, clamp_max_v);
          accum_data_v0_32 = _mm256_max_epi32(accum_data_v0_32, clamp_min_v);
          accum_data_v1_32 = _mm256_min_epi32(accum_data_v1_32, clamp_max_v);
          accum_data_v1_32 = _mm256_max_epi32(accum_data_v1_32, clamp_min_v);
          accum_data_v2_32 = _mm256_min_epi32(accum_data_v2_32, clamp_max_v);
          accum_data_v2_32 = _mm256_max_epi32(accum_data_v2_32, clamp_min_v);
          accum_data_v3_32 = _mm256_min_epi32(accum_data_v3_32, clamp_max_v);
          accum_data_v3_32 = _mm256_max_epi32(accum_data_v3_32, clamp_min_v);
          accum_data_v4_32 = _mm256_min_epi32(accum_data_v4_32, clamp_max_v);
          accum_data_v4_32 = _mm256_max_epi32(accum_data_v4_32, clamp_min_v);
          accum_data_v5_32 = _mm256_min_epi32(accum_data_v5_32, clamp_max_v);
          accum_data_v5_32 = _mm256_max_epi32(accum_data_v5_32, clamp_min_v);
          accum_data_v6_32 = _mm256_min_epi32(accum_data_v6_32, clamp_max_v);
          accum_data_v6_32 = _mm256_max_epi32(accum_data_v6_32, clamp_min_v);
          accum_data_v7_32 = _mm256_min_epi32(accum_data_v7_32, clamp_max_v);
          accum_data_v7_32 = _mm256_max_epi32(accum_data_v7_32, clamp_min_v);
          intrin_utils::mm256_storeu_cvtepi32_epi8<path>(&tmp_ptr[0],
                                                         accum_data_v0_32);
          intrin_utils::mm256_storeu_cvtepi32_epi8<path>(&tmp_ptr[dst_stride],
                                                         accum_data_v1_32);
          intrin_utils::mm256_storeu_cvtepi32_epi8<path>(
              &tmp_ptr[2 * dst_stride], accum_data_v2_32);
          intrin_utils::mm256_storeu_cvtepi32_epi8<path>(
              &tmp_ptr[3 * dst_stride], accum_data_v3_32);
          intrin_utils::mm256_storeu_cvtepi32_epi8<path>(
              &tmp_ptr[4 * dst_stride], accum_data_v4_32);
          intrin_utils::mm256_storeu_cvtepi32_epi8<path>(
              &tmp_ptr[5 * dst_stride], accum_data_v5_32);
          intrin_utils::mm256_storeu_cvtepi32_epi8<path>(
              &tmp_ptr[6 * dst_stride], accum_data_v6_32);
          intrin_utils::mm256_storeu_cvtepi32_epi8<path>(
              &tmp_ptr[7 * dst_stride], accum_data_v7_32);
        } else {
          for (int j = 0; j < residual_cols; ++j) {
            __m256i result = accum_data_v[j];
            result = _mm256_min_epi32(result, clamp_max_v);
            result = _mm256_max_epi32(result, clamp_min_v);
            intrin_utils::mm256_n_storeu_cvtepi32_epi8<path>(
                tmp_ptr, residual_rows, result);
            tmp_ptr += dst_stride;
          }
        }
        dst_ptr = static_cast<void*>(static_cast<std::uint8_t*>(dst_ptr) +
                                     kAvx8bitBlockSize);
      } else if (params.dst_type_id == DstTypeId<std::int16_t>::kValue) {
        std::int16_t* tmp_ptr = static_cast<std::int16_t*>(dst_ptr);
        if (store_full_block) {
          accum_data_v0_32 = _mm256_min_epi32(accum_data_v0_32, clamp_max_v);
          accum_data_v0_32 = _mm256_max_epi32(accum_data_v0_32, clamp_min_v);
          accum_data_v1_32 = _mm256_min_epi32(accum_data_v1_32, clamp_max_v);
          accum_data_v1_32 = _mm256_max_epi32(accum_data_v1_32, clamp_min_v);
          accum_data_v2_32 = _mm256_min_epi32(accum_data_v2_32, clamp_max_v);
          accum_data_v2_32 = _mm256_max_epi32(accum_data_v2_32, clamp_min_v);
          accum_data_v3_32 = _mm256_min_epi32(accum_data_v3_32, clamp_max_v);
          accum_data_v3_32 = _mm256_max_epi32(accum_data_v3_32, clamp_min_v);
          accum_data_v4_32 = _mm256_min_epi32(accum_data_v4_32, clamp_max_v);
          accum_data_v4_32 = _mm256_max_epi32(accum_data_v4_32, clamp_min_v);
          accum_data_v5_32 = _mm256_min_epi32(accum_data_v5_32, clamp_max_v);
          accum_data_v5_32 = _mm256_max_epi32(accum_data_v5_32, clamp_min_v);
          accum_data_v6_32 = _mm256_min_epi32(accum_data_v6_32, clamp_max_v);
          accum_data_v6_32 = _mm256_max_epi32(accum_data_v6_32, clamp_min_v);
          accum_data_v7_32 = _mm256_min_epi32(accum_data_v7_32, clamp_max_v);
          accum_data_v7_32 = _mm256_max_epi32(accum_data_v7_32, clamp_min_v);
          intrin_utils::mm256_storeu_cvtepi32_epi16<path>(&tmp_ptr[0],
                                                          accum_data_v0_32);
          intrin_utils::mm256_storeu_cvtepi32_epi16<path>(&tmp_ptr[dst_stride],
                                                          accum_data_v1_32);
          intrin_utils::mm256_storeu_cvtepi32_epi16<path>(
              &tmp_ptr[2 * dst_stride], accum_data_v2_32);
          intrin_utils::mm256_storeu_cvtepi32_epi16<path>(
              &tmp_ptr[3 * dst_stride], accum_data_v3_32);
          intrin_utils::mm256_storeu_cvtepi32_epi16<path>(
              &tmp_ptr[4 * dst_stride], accum_data_v4_32);
          intrin_utils::mm256_storeu_cvtepi32_epi16<path>(
              &tmp_ptr[5 * dst_stride], accum_data_v5_32);
          intrin_utils::mm256_storeu_cvtepi32_epi16<path>(
              &tmp_ptr[6 * dst_stride], accum_data_v6_32);
          intrin_utils::mm256_storeu_cvtepi32_epi16<path>(
              &tmp_ptr[7 * dst_stride], accum_data_v7_32);
        } else {
          for (int j = 0; j < residual_cols; ++j) {
            __m256i result = accum_data_v[j];
            result = _mm256_min_epi32(result, clamp_max_v);
            result = _mm256_max_epi32(result, clamp_min_v);
            intrin_utils::mm256_n_storeu_cvtepi32_epi16<path>(
                tmp_ptr, residual_rows, result);
            tmp_ptr += dst_stride;
          }
        }
        dst_ptr = static_cast<void*>(static_cast<std::int16_t*>(dst_ptr) +
                                     kAvx8bitBlockSize);
      } else if (params.dst_type_id == DstTypeId<std::int32_t>::kValue) {
        if (store_full_block) {
          std::int32_t* tmp_ptr = static_cast<std::int32_t*>(dst_ptr);
          intrin_utils::mm256_storeu_epi32<path>(&tmp_ptr[0], accum_data_v0_32);
          intrin_utils::mm256_storeu_epi32<path>(&tmp_ptr[dst_stride],
                                                 accum_data_v1_32);
          intrin_utils::mm256_storeu_epi32<path>(&tmp_ptr[2 * dst_stride],
                                                 accum_data_v2_32);
          intrin_utils::mm256_storeu_epi32<path>(&tmp_ptr[3 * dst_stride],
                                                 accum_data_v3_32);
          intrin_utils::mm256_storeu_epi32<path>(&tmp_ptr[4 * dst_stride],
                                                 accum_data_v4_32);
          intrin_utils::mm256_storeu_epi32<path>(&tmp_ptr[5 * dst_stride],
                                                 accum_data_v5_32);
          intrin_utils::mm256_storeu_epi32<path>(&tmp_ptr[6 * dst_stride],
                                                 accum_data_v6_32);
          intrin_utils::mm256_storeu_epi32<path>(&tmp_ptr[7 * dst_stride],
                                                 accum_data_v7_32);
        } else {
          std::int32_t* dst_block_ptr = static_cast<std::int32_t*>(dst_ptr);
          for (int j = 0; j < residual_cols; ++j) {
            intrin_utils::mm256_n_storeu_epi32<path>(
                dst_block_ptr, residual_rows, accum_data_v[j]);
            dst_block_ptr += dst_stride;
          }
        }
        dst_ptr = static_cast<void*>(static_cast<std::int32_t*>(dst_ptr) +
                                     kAvx8bitBlockSize);
      } else {
        RUY_DCHECK(false);
      }

      lhs_col_ptr += kAvx8bitBlockSize * params.lhs_stride;
    }  // End row-block loop.

    dst_col_ptr = static_cast<void*>(static_cast<char*>(dst_col_ptr) +
                                     kAvx8bitBlockSize * params.dst_stride);
    rhs_col_ptr =
        static_cast<const void*>(static_cast<const char*>(rhs_col_ptr) +
                                 kAvx8bitBlockSize * params.rhs_stride);
  }  // End col-block loop.
}  // NOLINT(readability/fn_size)

void Kernel8bitAvx2(const KernelParams8bit<8, 8>& params) {
    std::cout << "chkp true\n";
  Kernel8bitAvx2Impl<Path::kAvx2Fma>(params);
}

template <Path path>
void Kernel8bitAvx2SingleColImpl(const KernelParams8bit<8, 8>& params) {
  profiler::ScopeLabel label("Kernel kAvx2Fma 8-bit GEMV");

  RUY_DCHECK_EQ(params.dst_cols, 1);
  RUY_DCHECK_EQ(params.last_col, 0);
  RUY_DCHECK_EQ(params.start_col, 0);

  const std::int8_t splitter_idx_data[32] = {
      0, 1, 4, 5, 8,  9,  12, 13,  //
      2, 3, 6, 7, 10, 11, 14, 15,  //
      0, 1, 4, 5, 8,  9,  12, 13,  //
      2, 3, 6, 7, 10, 11, 14, 15   //
  };

  int bias_ptr_block_increment =
      params.flags & RUY_ASM_FLAG_HAS_BIAS ? kAvx8bitBlockSize : 0;

  const void* rhs_col_ptr = params.rhs_base_ptr;
  void* dst_col_ptr = params.dst_base_ptr;
  const std::int32_t* bias_col_ptr = params.bias;
  if (params.flags & RUY_ASM_FLAG_HAS_BIAS) {
    bias_col_ptr += params.start_row;
  }

  const std::int8_t* lhs_col_ptr = params.lhs_base_ptr;
  void* dst_ptr = dst_col_ptr;
  const std::int32_t* bias_ptr = bias_col_ptr;

  const std::int32_t lhs_zero_point = params.lhs_zero_point;
  const bool has_rhs_sums_offsets =
      (params.flags & RUY_ASM_FLAG_HAS_RHS_SUMS) && lhs_zero_point;
  std::int32_t rhs_sums_offsets[8];
  if (has_rhs_sums_offsets) {
    const __m256i rhs_sums_offset_v = _mm256_mullo_epi32(
        _mm256_set1_epi32(lhs_zero_point),
        _mm256_loadu_si256(
            reinterpret_cast<__m256i const*>(&params.rhs_sums[0])));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(rhs_sums_offsets),
                        rhs_sums_offset_v);
  }

  for (int row = params.start_row; row <= params.last_row;
       row += kAvx8bitBlockSize) {
    const int residual_rows =
        std::min(params.dst_rows - row, kAvx8bitBlockSize);

    const __m256i splitter_idx =
        _mm256_loadu_si256(reinterpret_cast<__m256i const*>(splitter_idx_data));

    __m256i accum_data_v0;

    // Initialize with bias.
    __m256i initial_accum_data =
        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bias_ptr));
    bias_ptr += bias_ptr_block_increment;

    // Adjustments common across columns.
    const std::int32_t rhs_zero_point = params.rhs_zero_point;
    if ((params.flags & RUY_ASM_FLAG_HAS_LHS_SUMS) && rhs_zero_point) {
      const __m256i lhs_sums_offset = _mm256_mullo_epi32(
          _mm256_set1_epi32(rhs_zero_point),
          _mm256_loadu_si256(
              reinterpret_cast<__m256i const*>(&params.lhs_sums[row])));
      initial_accum_data =
          _mm256_sub_epi32(initial_accum_data, lhs_sums_offset);
    }
    const std::int32_t prod_zp_depth = params.prod_zp_depth;
    if (prod_zp_depth) {
      initial_accum_data = _mm256_add_epi32(initial_accum_data,
                                            _mm256_set1_epi32(prod_zp_depth));
    }

    // Adjustments differing across columns.
    if (has_rhs_sums_offsets) {
      accum_data_v0 = _mm256_sub_epi32(initial_accum_data,
                                       _mm256_set1_epi32(rhs_sums_offsets[0]));
    } else {
      accum_data_v0 = initial_accum_data;
    }

    const std::int8_t* lhs_ptr = lhs_col_ptr;
    const void* rhs_ptr = rhs_col_ptr;
    for (int d = 0; d < params.depth; d += kAvx8bitInnerSize) {
      const __m256i lhs_data =
          _mm256_load_si256(reinterpret_cast<const __m256i*>(lhs_ptr));
      const std::int32_t* rhs_data =
          reinterpret_cast<const std::int32_t*>(rhs_ptr);

      // Each "int32" is two 16-bit RHS values, sign extended from 8-bit.
      // For simplicity we load 4x the data that we need and process twice the
      // data  that we need  and store only the data we need.
      std::int32_t rhs_data_buf[2];
      if (params.rhs_scalar_size == 1) {
        rhs_data = rhs_data_buf;
        const __m128i rhs_data_8bit =
            intrin_utils::mm_loadu_si32<path>(rhs_ptr);
        const __m128i rhs_16_bit_dup = _mm_cvtepi8_epi16(rhs_data_8bit);
        // Now that we have cast the RHS data, we store it so that each value
        // can be separately loaded in the accumulation loop.
        _mm_storeu_si64(reinterpret_cast<__m128i*>(rhs_data_buf),
                        rhs_16_bit_dup);
      } else {
        RUY_DCHECK(params.rhs_scalar_size == 2);
      }

      // NOTE: There may be opportunities for permuting the data in the packing
      // code instead of here.
      const __m256i lhs_data_split =
          _mm256_shuffle_epi8(lhs_data, splitter_idx);
      const __m256i lhs_data_split_expand_bottom =
          _mm256_cvtepi8_epi16(_mm256_extracti128_si256(lhs_data_split, 0));
      const __m256i lhs_data_split_expand_top =
          _mm256_cvtepi8_epi16(_mm256_extracti128_si256(lhs_data_split, 1));

      // Take bytes 0, 1, 4, 5, 8, 9, ... expanded to 16-bit.
      const __m256i lhs_16_bit_low = _mm256_permute2x128_si256(
          lhs_data_split_expand_bottom, lhs_data_split_expand_top, 0x20);
      // Take bytes 2, 3, 6, 7, 10, 11, ... expanded to 16-bit.
      const __m256i lhs_16_bit_high = _mm256_permute2x128_si256(
          lhs_data_split_expand_bottom, lhs_data_split_expand_top, 0x31);
      // Accumulate for column 0.
      const std::int32_t low_rhs_value = rhs_data[0];
      const std::int32_t high_rhs_value = rhs_data[1];

      const __m256i rhs_16_bit_dup_low = _mm256_set1_epi32(low_rhs_value);
      const __m256i rhs_16_bit_dup_high = _mm256_set1_epi32(high_rhs_value);

      accum_data_v0 = _mm256_add_epi32(
          accum_data_v0, _mm256_madd_epi16(lhs_16_bit_low, rhs_16_bit_dup_low));
      accum_data_v0 = _mm256_add_epi32(
          accum_data_v0,
          _mm256_madd_epi16(lhs_16_bit_high, rhs_16_bit_dup_high));

      lhs_ptr += kAvx8bitBlockSize * kAvx8bitInnerSize;
      rhs_ptr = static_cast<const void*>(static_cast<const char*>(rhs_ptr) +
                                         kAvx8bitBlockSize * kAvx8bitInnerSize *
                                             params.rhs_scalar_size);
    }

    if (params.dst_type_id != DstTypeId<std::int32_t>::kValue) {
      __m256i m_vector;
      __m256i e_vector;
      // Does not make use of RUY_ASM_FLAG_NEEDS_LEFT_SHIFT.
      int channel = (params.flags & RUY_ASM_FLAG_HAS_PERCHANNEL) ? row : 0;
      m_vector = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(
          params.multiplier_fixedpoint + channel));
      e_vector = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(
          params.multiplier_exponent + channel));

      const __m256i m_64bit_low =
          _mm256_cvtepi32_epi64(_mm256_extracti128_si256(m_vector, 0));
      const __m256i m_64bit_high =
          _mm256_cvtepi32_epi64(_mm256_extracti128_si256(m_vector, 1));

      const __m256i zero_vector = _mm256_setzero_si256();
      const __m256i left_shift = _mm256_max_epi32(e_vector, zero_vector);
      const __m256i neg_e_vector = _mm256_sub_epi32(zero_vector, e_vector);
      const __m256i right_shift = _mm256_max_epi32(neg_e_vector, zero_vector);
      const __m256i final_right_shift = _mm256_set1_epi32(31);
      const __m256i final_right_shift_low =
          _mm256_cvtepi32_epi64(_mm256_extracti128_si256(final_right_shift, 0));
      const __m256i final_right_shift_high =
          _mm256_cvtepi32_epi64(_mm256_extracti128_si256(final_right_shift, 1));
      const __m256i convert_to_unsigned_64 =
          _mm256_set1_epi64x(0x8000000000000000);

      __m256i post_scaling_offset = _mm256_setzero_si256();
      // A "half" added for rounding prior to truncation of 64-bit value.
      const __m256i offset_vector = _mm256_add_epi64(
          _mm256_slli_epi64(_mm256_set1_epi64x(1), 30),
          convert_to_unsigned_64);

      if (params.dst_zero_point) {
        post_scaling_offset = _mm256_set1_epi32(params.dst_zero_point);
      }

      const __m256i repack_perm = _mm256_setr_epi32(0, 2, 4, 6, 1, 3, 5, 7);

      // See GEMM version for details of this process.
      {
        __m256i shifted_accum = _mm256_sllv_epi32(accum_data_v0, left_shift);
        // Apply the fixed-point part of the multiplier.
        __m256i scaled_v_low = _mm256_mul_epi32(
            _mm256_cvtepi32_epi64(_mm256_extracti128_si256(shifted_accum, 0)),
            m_64bit_low);
        __m256i scaled_v_high = _mm256_mul_epi32(
            _mm256_cvtepi32_epi64(_mm256_extracti128_si256(shifted_accum, 1)),
            m_64bit_high);

        scaled_v_low = _mm256_add_epi64(scaled_v_low, offset_vector);
        scaled_v_high = _mm256_add_epi64(scaled_v_high, offset_vector);

        scaled_v_low = _mm256_srlv_epi64(scaled_v_low, final_right_shift_low);
        scaled_v_high =
            _mm256_srlv_epi64(scaled_v_high, final_right_shift_high);

        scaled_v_high = _mm256_slli_epi64(scaled_v_high, 32);
        __m256i results = _mm256_blend_epi32(scaled_v_low, scaled_v_high, 0xaa);
        results = _mm256_permutevar8x32_epi32(results, repack_perm);

        // Now do a Rounding Right Shift.
        // First, construct the nudge value for each lane.
        const __m256i zeros = _mm256_setzero_si256();
        const __m256i mask_rightshift_gtz =
            _mm256_cmpgt_epi32(right_shift, zeros);
        const __m256i one_shift_exp_minus1 = _mm256_sllv_epi32(
            _mm256_set1_epi32(1),
            _mm256_sub_epi32(right_shift, _mm256_set1_epi32(1)));
        __m256i nudge = intrin_utils::mm256_blendv_epi32(
            zeros, one_shift_exp_minus1, mask_rightshift_gtz);
        // Calculate the shifted sum (results + nudge) >> exp.
        const __m256i r_plus_nudge = _mm256_add_epi32(results, nudge);
        const __m256i shifted_sum =
            _mm256_srav_epi32(r_plus_nudge, right_shift);

        // Identify overflow in each lane and create mask.
        const __m256i one_shift_31minus_exp = _mm256_sllv_epi32(
            _mm256_set1_epi32(1),
            _mm256_sub_epi32(_mm256_set1_epi32(31), right_shift));
        const __m256i mask_num_plus_nudge_overflow = _mm256_cmpgt_epi32(
            results, _mm256_sub_epi32(_mm256_set1_epi32(0x7fffffff), nudge));
        // Fill results with either (results + nudge) >> exponent or
        // 1 << (31 - exp) in the case of overflow.
        results = intrin_utils::mm256_blendv_epi32(
            shifted_sum, one_shift_31minus_exp, mask_num_plus_nudge_overflow);

        accum_data_v0 = _mm256_add_epi32(results, post_scaling_offset);
      }
    }
    const __m256i clamp_max_v = _mm256_set1_epi32(params.clamp_max);
    const __m256i clamp_min_v = _mm256_set1_epi32(params.clamp_min);

    if (params.dst_type_id == DstTypeId<std::int8_t>::kValue) {
      std::int8_t* tmp_ptr = static_cast<std::int8_t*>(dst_ptr);
      __m256i result = accum_data_v0;
      result = _mm256_min_epi32(result, clamp_max_v);
      result = _mm256_max_epi32(result, clamp_min_v);
      intrin_utils::mm256_n_storeu_cvtepi32_epi8<path>(tmp_ptr, residual_rows,
                                                       result);
      dst_ptr = static_cast<void*>(static_cast<std::int8_t*>(dst_ptr) +
                                   kAvx8bitBlockSize);
    } else if (params.dst_type_id == DstTypeId<std::uint8_t>::kValue) {
      std::uint8_t* tmp_ptr = static_cast<std::uint8_t*>(dst_ptr);
      __m256i result = accum_data_v0;
      result = _mm256_min_epi32(result, clamp_max_v);
      result = _mm256_max_epi32(result, clamp_min_v);
      intrin_utils::mm256_n_storeu_cvtepi32_epi8<path>(tmp_ptr, residual_rows,
                                                       result);
      dst_ptr = static_cast<void*>(static_cast<std::uint8_t*>(dst_ptr) +
                                   kAvx8bitBlockSize);
    } else if (params.dst_type_id == DstTypeId<std::int16_t>::kValue) {
      std::int16_t* tmp_ptr = static_cast<std::int16_t*>(dst_ptr);
      __m256i result = accum_data_v0;
      result = _mm256_min_epi32(result, clamp_max_v);
      result = _mm256_max_epi32(result, clamp_min_v);
      intrin_utils::mm256_n_storeu_cvtepi32_epi16<path>(tmp_ptr, residual_rows,
                                                        result);
      dst_ptr = static_cast<void*>(static_cast<std::int16_t*>(dst_ptr) +
                                   kAvx8bitBlockSize);
    } else if (params.dst_type_id == DstTypeId<std::int32_t>::kValue) {
      std::int32_t* dst_block_ptr = static_cast<std::int32_t*>(dst_ptr);
      intrin_utils::mm256_n_storeu_epi32<path>(dst_block_ptr, residual_rows,
                                               accum_data_v0);
      dst_ptr = static_cast<void*>(static_cast<std::int32_t*>(dst_ptr) +
                                   kAvx8bitBlockSize);
    } else {
      RUY_DCHECK(false);
    }

    lhs_col_ptr += kAvx8bitBlockSize * params.lhs_stride;
  }  // End row-block loop.

  dst_col_ptr = static_cast<void*>(static_cast<char*>(dst_col_ptr) +
                                   kAvx8bitBlockSize * params.dst_stride);
  rhs_col_ptr = static_cast<const void*>(static_cast<const char*>(rhs_col_ptr) +
                                         kAvx8bitBlockSize * params.rhs_stride);
}  // NOLINT(readability/fn_size)

void Kernel8bitAvx2SingleCol(const KernelParams8bit<8, 8>& params) {
    std::cout << "chkp scol true\n";
    throw std::runtime_error("run single col");
  Kernel8bitAvx2SingleColImpl<Path::kAvx2Fma>(params);
}

void KernelFloatAvx2(const KernelParamsFloat<8, 8>& params) {
  profiler::ScopeLabel label("Kernel kAvx2Fma float");
  KernelFloatAvxCommon<Path::kAvx2Fma>(params);
}

void KernelFloatAvx2SingleCol(const KernelParamsFloat<8, 8>& params) {
  profiler::ScopeLabel label("Kernel kAvx2Fma float GEMV");
  KernelFloatAvxCommonSingleCol<Path::kAvx2Fma>(params);
}

#endif  //  RUY_PLATFORM_AVX2_FMA && RUY_OPT(ASM)

}  // namespace ruy
