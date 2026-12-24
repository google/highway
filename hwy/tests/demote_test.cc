// Copyright 2019 Google LLC
// SPDX-License-Identifier: Apache-2.0
// SPDX-License-Identifier: BSD-3-Clause
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//      http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include <stddef.h>
#include <stdint.h>

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "tests/demote_test.cc"
#include "hwy/foreach_target.h"  // IWYU pragma: keep
#include "hwy/highway.h"
#include "hwy/tests/test_util-inl.h"

// Causes build timeout.
#if !HWY_IS_MSAN

HWY_BEFORE_NAMESPACE();
namespace hwy {
namespace HWY_NAMESPACE {
namespace {

template <typename ToT>
struct TestDemoteTo {
  template <typename T, class D>
  HWY_NOINLINE void operator()(T /*unused*/, D from_d) {
    static_assert(!IsFloat<ToT>(), "Use TestDemoteToFloat for float output");
    static_assert(sizeof(T) > sizeof(ToT), "Input type must be wider");
    const Rebind<ToT, D> to_d;

    const size_t N = Lanes(from_d);
    auto from = AllocateAligned<T>(N);
    auto expected = AllocateAligned<ToT>(N);
    HWY_ASSERT(from && expected);

    // Narrower range in the wider type, for clamping before we cast
    const T min = ConvertScalarTo<T>(IsSigned<T>() ? LimitsMin<ToT>()
                                                   : static_cast<ToT>(0));
    const T max = LimitsMax<ToT>();

    RandomState rng;
    for (size_t rep = 0; rep < AdjustedReps(1000); ++rep) {
      for (size_t i = 0; i < N; ++i) {
        from[i] = RandomFiniteValue<T>(&rng);
        expected[i] = static_cast<ToT>(HWY_MIN(HWY_MAX(min, from[i]), max));
      }
      const auto in = Load(from_d, from.get());
      HWY_ASSERT_VEC_EQ(to_d, expected.get(), DemoteTo(to_d, in));
    }

    for (size_t rep = 0; rep < AdjustedReps(1000); ++rep) {
      for (size_t i = 0; i < N; ++i) {
        const uint64_t bits = rng();
        CopyBytes<sizeof(ToT)>(&bits, &expected[i]);  // not same size

        if (!IsSigned<T>() && IsSigned<ToT>()) {
          expected[i] &= static_cast<ToT>(max);
        }

        from[i] = ConvertScalarTo<T>(expected[i]);
      }

      const auto in = Load(from_d, from.get());
      HWY_ASSERT_VEC_EQ(to_d, expected.get(), DemoteTo(to_d, in));
    }
  }
};

HWY_NOINLINE void TestAllDemoteToInt() {
  const ForDemoteVectors<TestDemoteTo<uint8_t>> from_i16_to_u8;
  from_i16_to_u8(int16_t());
  from_i16_to_u8(uint16_t());

  const ForDemoteVectors<TestDemoteTo<int8_t>> from_i16_to_i8;
  from_i16_to_i8(int16_t());
  from_i16_to_i8(uint16_t());

  const ForDemoteVectors<TestDemoteTo<uint8_t>, 2> from_i32_to_u8;
  from_i32_to_u8(int32_t());
  from_i32_to_u8(uint32_t());

  const ForDemoteVectors<TestDemoteTo<int8_t>, 2> from_i32_to_i8;
  from_i32_to_i8(int32_t());
  from_i32_to_i8(uint32_t());

#if HWY_HAVE_INTEGER64
  const ForDemoteVectors<TestDemoteTo<uint8_t>, 3> from_i64_to_u8;
  from_i64_to_u8(int64_t());
  from_i64_to_u8(uint64_t());

  const ForDemoteVectors<TestDemoteTo<int8_t>, 3> from_i64_to_i8;
  from_i64_to_i8(int64_t());
  from_i64_to_i8(uint64_t());
#endif

  const ForDemoteVectors<TestDemoteTo<uint16_t>> from_i32_to_u16;
  from_i32_to_u16(int32_t());
  from_i32_to_u16(uint32_t());

  const ForDemoteVectors<TestDemoteTo<int16_t>> from_i32_to_i16;
  from_i32_to_i16(int32_t());
  from_i32_to_i16(uint32_t());

#if HWY_HAVE_INTEGER64
  const ForDemoteVectors<TestDemoteTo<uint16_t>, 2> from_i64_to_u16;
  from_i64_to_u16(int64_t());
  from_i64_to_u16(uint64_t());

  const ForDemoteVectors<TestDemoteTo<int16_t>, 2> from_i64_to_i16;
  from_i64_to_i16(int64_t());
  from_i64_to_i16(uint64_t());

  const ForDemoteVectors<TestDemoteTo<uint32_t>> from_i64_to_u32;
  from_i64_to_u32(int64_t());
  from_i64_to_u32(uint64_t());

  const ForDemoteVectors<TestDemoteTo<int32_t>> from_i64_to_i32;
  from_i64_to_i32(int64_t());
  from_i64_to_i32(uint64_t());
#endif
}

HWY_NOINLINE void TestAllDemoteToMixed() {
#if HWY_HAVE_FLOAT64
  const ForDemoteVectors<TestDemoteTo<int32_t>> to_i32;
  to_i32(double());

  const ForDemoteVectors<TestDemoteTo<uint32_t>> to_u32;
  to_u32(double());
#endif
}

template <typename ToT>
struct TestDemoteToFloat {
  template <typename T, class D>
  HWY_NOINLINE void operator()(T /*unused*/, D from_d) {
    // For floats, we clamp differently and cannot call LimitsMin.
    static_assert(IsFloat<ToT>(), "Use TestDemoteTo for integer output");
    static_assert(sizeof(T) > sizeof(ToT), "Input type must be wider");
    const Rebind<ToT, D> to_d;

    using TU = MakeUnsigned<T>;
    using ToTU = MakeUnsigned<ToT>;

    const size_t N = Lanes(from_d);
    auto from = AllocateAligned<T>(N);
    auto expected = AllocateAligned<ToT>(N);
    HWY_ASSERT(from && expected);

    constexpr int kMaxToBiasedExp = static_cast<int>(MaxExponentField<ToT>());
    static_assert(kMaxToBiasedExp > 0, "kMaxToBiasedExp > 0 must be true");

    constexpr int kMaxFromBiasedExp = static_cast<int>(MaxExponentField<T>());
    static_assert(kMaxFromBiasedExp >= kMaxToBiasedExp,
                  "kMaxFromBiasedExp >= kMaxToBiasedExp must be true");

    constexpr int kMaxFromExpBias = (kMaxFromBiasedExp / 2);
    constexpr int kMaxToExpBias = (kMaxToBiasedExp / 2);

    constexpr int kMinToTNormalFromTBiasedExp =
        1 - kMaxToExpBias + kMaxFromExpBias;
    static_assert(kMinToTNormalFromTBiasedExp > 0,
                  "kMinToTNormalFromTBiasedExp must be greater than 0");
    static_assert(
        kMinToTNormalFromTBiasedExp < kMaxFromExpBias,
        "kMinToTNormalFromTBiasedExp must be less than kMaxFromExpBias");

    const T min_normal = BitCastScalar<T>(static_cast<TU>(
        static_cast<TU>(kMinToTNormalFromTBiasedExp) << MantissaBits<T>()));
    HWY_ASSERT(ScalarIsFinite(min_normal));
    HWY_ASSERT(min_normal > static_cast<T>(0) &&
               min_normal < static_cast<T>(1));

    const T max_denormal =
        ConvertScalarTo<T>(BitCastScalar<ToT>(MantissaMask<ToT>()));
    HWY_ASSERT(ScalarIsFinite(max_denormal));
    HWY_ASSERT(max_denormal > static_cast<T>(0) && max_denormal < min_normal);

    const T min_denormal = ConvertScalarTo<T>(BitCastScalar<ToT>(ToTU{1}));
    HWY_ASSERT(ScalarIsFinite(min_denormal));
    HWY_ASSERT(min_denormal > static_cast<T>(0) && min_denormal < max_denormal);

    const T half_min_denormal =
        static_cast<T>(min_denormal * static_cast<T>(0.5));
    HWY_ASSERT(ScalarIsFinite(half_min_denormal));
    HWY_ASSERT(half_min_denormal > static_cast<T>(0) &&
               half_min_denormal < min_denormal);

    const T max_abs = ConvertScalarTo<T>(HighestValue<ToT>());
    HWY_ASSERT(ScalarIsFinite(max_abs));
    HWY_ASSERT(max_abs > static_cast<T>(1));

    const T min_out_of_range = BitCastScalar<T>(
        static_cast<TU>((BitCastScalar<TU>(max_abs) & ExponentMask<T>()) +
                        (TU{1} << MantissaBits<T>())));
    HWY_ASSERT(!ScalarIsNaN(min_out_of_range));
    HWY_ASSERT(max_abs < min_out_of_range);

    const ToTU kToTPosInfBits = ExponentMask<ToT>();

    RandomState rng;

    // Check that values that are within the range of a normal finite ToT are
    // converted to a correctly rounded normal value
    for (size_t rep = 0; rep < AdjustedReps(1000); ++rep) {
      for (size_t i = 0; i < N; ++i) {
        const T rand_val = RandomFiniteValue<T>(&rng);
        const T magn = ScalarAbs(rand_val);
        const T clipped = ScalarCopySign(
            HWY_MIN(HWY_MAX(magn, min_normal), max_abs), rand_val);
        from[i] = clipped;
        expected[i] = ConvertScalarTo<ToT>(clipped);
      }

      HWY_ASSERT_VEC_EQ(to_d, expected.get(),
                        DemoteTo(to_d, Load(from_d, from.get())));
    }

    // Check that values that are between min_denormal and max_denormal are
    // converted to a correctly rounded denormal value
    for (size_t rep = 0; rep < AdjustedReps(1000); ++rep) {
      for (size_t i = 0; i < N; ++i) {
        const T rand_val = RandomFiniteValue<T>(&rng);
        const T magn = ScalarAbs(rand_val);
        const T clipped = ScalarCopySign(
            HWY_MIN(HWY_MAX(magn, min_denormal), max_denormal), rand_val);
        from[i] = clipped;
        expected[i] = ConvertScalarTo<ToT>(clipped);
      }

      HWY_ASSERT_VEC_EQ(to_d, expected.get(),
                        DemoteTo(to_d, Load(from_d, from.get())));
    }

    // Check that denormal values whose absolute value is less than or equal to
    // half_min_denormal is converted to zero
    for (size_t rep = 0; rep < AdjustedReps(1000); ++rep) {
      for (size_t i = 0; i < N; ++i) {
        const T rand_val = RandomFiniteValue<T>(&rng);
        const T magn = ScalarAbs(rand_val);
        const T clipped =
            ScalarCopySign(HWY_MIN(magn, half_min_denormal), rand_val);
        from[i] = clipped;
      }

      HWY_ASSERT_VEC_EQ(to_d, Zero(to_d),
                        DemoteTo(to_d, Load(from_d, from.get())));
    }

    // Check that finite values that are out of the range of ToT are correctly
    // converted to positive infinity or negative infinity. Compare the bits
    // because HWY_ASSERT_VEC_EQ allows floats to differ by 1 ULP, and infinity
    // is adjacent to HighestValue<ToT>().
    const RebindToUnsigned<decltype(to_d)> to_du;
    auto expected_bits = AllocateAligned<ToTU>(N);
    HWY_ASSERT(expected_bits);
    for (size_t rep = 0; rep < AdjustedReps(1000); ++rep) {
      for (size_t i = 0; i < N; ++i) {
        const T rand_val = RandomFiniteValue<T>(&rng);
        const T abs_rand_val = ScalarAbs(rand_val);
        const T rand_out_of_range_val =
            ScalarCopySign(HWY_MAX(abs_rand_val, min_out_of_range), rand_val);

        from[i] = rand_out_of_range_val;

        expected_bits[i] = static_cast<ToTU>(
            kToTPosInfBits | (static_cast<ToTU>(ScalarSignBit(rand_val))
                              << (sizeof(ToTU) * 8 - 1)));
      }

      HWY_ASSERT_VEC_EQ(
          to_du, expected_bits.get(),
          BitCast(to_du, DemoteTo(to_d, Load(from_d, from.get()))));
    }

    // Check that infinities are preserved, and rounding at the upper end of
    // the range of ToT: with round to nearest, ties to even, magnitudes from
    // halfway between HighestValue<ToT>() and the next power of two (whose
    // mantissa is even) round to infinity, and smaller ones round down to
    // HighestValue<ToT>().
    const TU halfway_bits = static_cast<TU>(
        BitCastScalar<TU>(max_abs) |
        (TU{1} << (MantissaBits<T>() - MantissaBits<ToT>() - 1)));
    const TU boundary_from_bits[3] = {ExponentMask<T>(), halfway_bits,
                                      static_cast<TU>(halfway_bits - 1)};
    const ToTU boundary_expected_bits[3] = {
        kToTPosInfBits, kToTPosInfBits, static_cast<ToTU>(kToTPosInfBits - 1)};
    for (size_t i = 0; i < 3; ++i) {
      for (int negative = 0; negative <= 1; ++negative) {
        const T in = BitCastScalar<T>(static_cast<TU>(
            boundary_from_bits[i] | (negative ? SignMask<T>() : TU{0})));
        const ToTU expected_out_bits = static_cast<ToTU>(
            boundary_expected_bits[i] | (negative ? SignMask<ToT>() : ToTU{0}));
        HWY_ASSERT_VEC_EQ(to_du, Set(to_du, expected_out_bits),
                          BitCast(to_du, DemoteTo(to_d, Set(from_d, in))));
      }
    }
  }
};

HWY_NOINLINE void TestAllDemoteToFloat() {
#if HWY_HAVE_FLOAT64
  const ForDemoteVectors<TestDemoteToFloat<float>, 1> to_float;
  to_float(double());

  const ForDemoteVectors<TestDemoteToFloat<hwy::float16_t>, 2> f64_to_f16;
  f64_to_f16(double());
#endif

  const ForDemoteVectors<TestDemoteToFloat<hwy::float16_t>, 1> f32_to_f16;
  f32_to_f16(float());
}

struct TestDemoteUI64ToFloat {
  // This helper function avoids an internal compiler error on GCC 8 AVX3,
  // see https://gcc.gnu.org/bugzilla/show_bug.cgi?id=111117.
  template <class D>
  static HWY_NOINLINE void Verify(D from_d, TFromD<D> from, float expected) {
    const Rebind<float, D> df32;
    HWY_ASSERT_VEC_EQ(df32, Set(df32, expected),
                      DemoteTo(df32, Set(from_d, from)));
  }

  template <typename T, class D>
  HWY_NOINLINE void operator()(T /*unused*/, D from_d) {
    const Rebind<float, D> df32;

    Verify(from_d, static_cast<T>(0), 0.0f);
    Verify(from_d, LimitsMax<T>(), static_cast<float>(LimitsMax<T>()));
    Verify(from_d, static_cast<T>(11808), 11808.0f);
    Verify(from_d, static_cast<T>(261162016), 261162016.0f);
    Verify(from_d, static_cast<T>(18665497952256LL), 18665497952256.0f);

    if (IsSigned<T>()) {
      Verify(from_d, static_cast<T>(-1), -1.0f);
      Verify(from_d, LimitsMin<T>(), static_cast<float>(LimitsMin<T>()));
      Verify(from_d, static_cast<T>(-17633), -17633.0f);
      Verify(from_d, static_cast<T>(-3888877568LL), -3888877568.0f);
      Verify(from_d, static_cast<T>(-17851503083520LL), -17851503083520.0f);
    }

    const size_t N = Lanes(from_d);
    auto from = AllocateAligned<T>(N);
    auto expected = AllocateAligned<float>(N);
    HWY_ASSERT(from && expected);

    RandomState rng;
    for (size_t rep = 0; rep < AdjustedReps(1000); ++rep) {
      for (size_t i = 0; i < N; i++) {
        const uint64_t bits = rng();
        CopySameSize(&bits, &from[i]);
        expected[i] = static_cast<float>(from[i]);
      }

      HWY_ASSERT_VEC_EQ(df32, expected.get(),
                        DemoteTo(df32, Load(from_d, from.get())));
    }
  }
};

HWY_NOINLINE void TestAllDemoteUI64ToFloat() {
#if HWY_HAVE_INTEGER64
  const ForDemoteVectors<TestDemoteUI64ToFloat, 1> to_float;
  to_float(int64_t());
  to_float(uint64_t());
#endif
}

constexpr uint32_t kBF16DemoteNonNaNBits[] = {
    0x00000000u,  // +0.0
    0x80000000u,  // -0.0
    0x7F800000u,  // +Inf
    0xFF800000u,  // -Inf
};
constexpr size_t kNumBF16DemoteNonNaN =
    sizeof(kBF16DemoteNonNaNBits) / sizeof(kBF16DemoteNonNaNBits[0]);

constexpr uint32_t kBF16DemoteNaNBits[] = {
    0x7FC00000u,  // +qNaN
    0xFFC00000u,  // -qNaN
    0x7F800001u,  // +sNaN (upper 16 bits == +Inf)
    0xFF800001u,  // -sNaN (upper 16 bits == -Inf)
    0x7FFF8001u,  // +qNaN (rounding carries 0x7FFF -> 0x8000)
    0xFFFF8001u,  // -qNaN (rounding carries 0xFFFF)
};
constexpr size_t kNumBF16DemoteNaN =
    sizeof(kBF16DemoteNaNBits) / sizeof(kBF16DemoteNaNBits[0]);

struct TestDemoteToBF16 {
  template <typename T, class D>
  HWY_NOINLINE void operator()(T /*unused*/, D from_d) {
    // For floats, we clamp differently and cannot call LimitsMin.
    static_assert(IsSame<T, float>(),
                  "TestDemoteToBF16 can only be called if T is float");
    const Rebind<bfloat16_t, D> to_d;
    const Rebind<uint32_t, D> du32;
    const Rebind<uint16_t, D> du16;

    const size_t N = Lanes(from_d);
    auto from = AllocateAligned<T>(N);
    auto expected = AllocateAligned<bfloat16_t>(N);
    HWY_ASSERT(from && expected);

    const auto u16_zero_vect = Zero(du16);
    const auto u16_one_vect = Set(du16, 1);

    RandomState rng;
    for (size_t rep = 0; rep < AdjustedReps(1000); ++rep) {
      for (size_t i = 0; i < N; ++i) {
        from[i] = RandomFiniteValue<T>(&rng);

        uint32_t fromBits;
        CopyBytes<sizeof(uint32_t)>(&from[i], &fromBits);

        uint16_t bf16Bits = static_cast<uint16_t>(fromBits >> 16);
        CopyBytes<sizeof(uint16_t)>(&bf16Bits, &expected[i]);
      }

      const auto in = Load(from_d, from.get());
      const auto actual = DemoteTo(to_d, in);

      // Adjust expected to account for any possible rounding that was
      // carried out by the DemoteTo operation
      auto expected_vect = BitCast(du16, Load(to_d, expected.get()));

      const auto low_f32_bits = TruncateTo(du16, BitCast(du32, in));

      // max_diff_from_expected is equal to (low_f32_bits == 0 ? 0 : 1)
      const auto max_diff_from_expected =
          Add(VecFromMask(du16, Eq(low_f32_bits, u16_zero_vect)), u16_one_vect);

      // expected_adj is equal to (actual_bits - expected_bits == 1 &&
      // max_diff_from_expected != 0) ? 1 : 0, where actual_bits is the bits of
      // actual and expected_bits is the bits of expected.
      auto expected_adj =
          And(max_diff_from_expected,
              VecFromMask(du16, Eq(Sub(BitCast(du16, actual), expected_vect),
                                   u16_one_vect)));

      // Increment expected_vect by expected_adj
      expected_vect = Add(expected_vect, expected_adj);

      // Store the adjusted expected_vect back into expected
      Store(BitCast(to_d, expected_vect), to_d, expected.get());

      HWY_ASSERT_VEC_EQ(to_d, expected.get(), actual);
    }

    // Verify special values: +/-0, +/-Inf, and NaNs (quiet, signaling, and
    // carry-prone mantissa payloads must all remain NaN). Compare unsigned
    // 16-bit bit patterns so +0.0 and -0.0 are distinguished.
    for (size_t offset = 0; offset < kNumBF16DemoteNonNaN; offset += N) {
      for (size_t i = 0; i < N; ++i) {
        const uint32_t bits =
            kBF16DemoteNonNaNBits[(offset + i) % kNumBF16DemoteNonNaN];
        from[i] = BitCastScalar<float>(bits);
        expected[i] = bfloat16_t::FromBits(static_cast<uint16_t>(bits >> 16));
      }
      HWY_ASSERT_VEC_EQ(
          du16, BitCast(du16, Load(to_d, expected.get())),
          BitCast(du16, DemoteTo(to_d, Load(from_d, from.get()))));
    }

    auto actual_bf16 = AllocateAligned<bfloat16_t>(N);
    HWY_ASSERT(actual_bf16);
    for (size_t offset = 0; offset < kNumBF16DemoteNaN; offset += N) {
      for (size_t i = 0; i < N; ++i) {
        from[i] = BitCastScalar<float>(
            kBF16DemoteNaNBits[(offset + i) % kNumBF16DemoteNaN]);
      }
      Store(DemoteTo(to_d, Load(from_d, from.get())), to_d, actual_bf16.get());
      for (size_t i = 0; i < N; ++i) {
        const uint16_t bits = BitCastScalar<uint16_t>(actual_bf16[i]);
        HWY_ASSERT((bits & 0x7FFFu) > 0x7F80u);
      }
    }
  }
};

HWY_NOINLINE void TestAllDemoteToBF16() {
  const ForDemoteVectors<TestDemoteToBF16, 1> to_bf16;
  to_bf16(float());
}

template <class D>
AlignedPtr<float> ReorderBF16TestCases(D d, size_t& padded) {
  const float test_cases[] = {
      // Same as BF16TestCases:
      // +/- 1
      1.0f,
      -1.0f,
      // +/- 0
      0.0f,
      -0.0f,
      // near 0
      0.25f,
      -0.25f,
      // +/- integer
      4.0f,
      -32.0f,
      // positive +/- delta
      2.015625f,
      3.984375f,
      // negative +/- delta
      -2.015625f,
      -3.984375f,

      // No huge values - would interfere with sum. But add more to fill 2 * N:
      -2.0f,
      -10.0f,
      0.03125f,
      1.03125f,
      1.5f,
      2.0f,
      4.0f,
      5.0f,
      6.0f,
      8.0f,
      10.0f,
      256.0f,
      448.0f,
      2080.0f,
  };
  const size_t kNumTestCases = sizeof(test_cases) / sizeof(test_cases[0]);
  const size_t N = Lanes(d);
  padded = RoundUpTo(kNumTestCases, 2 * N);  // allow loading pairs of vectors
  auto in = AllocateAligned<float>(padded);
  auto expected = AllocateAligned<float>(padded);
  HWY_ASSERT(in && expected);
  CopyBytes(test_cases, in.get(), kNumTestCases * sizeof(float));
  ZeroBytes(in.get() + kNumTestCases, (padded - kNumTestCases) * sizeof(float));
  return in;
}

class TestReorderDemote2To {
  // In-place N^2 selection sort to avoid dependencies
  void Sort(float* p, size_t count) {
    for (size_t i = 0; i < count - 1; ++i) {
      // Find min_element
      size_t idx_min = i;
      for (size_t j = i + 1; j < count; j++) {
        if (p[j] < p[idx_min]) {
          idx_min = j;
        }
      }

      // Swap with current
      const float tmp = p[i];
      p[i] = p[idx_min];
      p[idx_min] = tmp;
    }
  }

 public:
  template <typename TF32, class DF32>
  HWY_NOINLINE void operator()(TF32 /*t*/, DF32 d32) {
#if HWY_TARGET != HWY_SCALAR
    size_t padded;
    auto in = ReorderBF16TestCases(d32, padded);

    using TBF16 = bfloat16_t;
    const Repartition<TBF16, DF32> dbf16;
    const Half<decltype(dbf16)> dbf16_half;
    const size_t N = Lanes(d32);
    auto temp16 = AllocateAligned<TBF16>(2 * N);
    auto expected = AllocateAligned<float>(2 * N);
    auto actual = AllocateAligned<float>(2 * N);
    HWY_ASSERT(temp16 && expected && actual);

    for (size_t i = 0; i < padded; i += 2 * N) {
      const auto f0 = Load(d32, &in[i + 0]);
      const auto f1 = Load(d32, &in[i + N]);
      const auto v16 = ReorderDemote2To(dbf16, f0, f1);
      Store(v16, dbf16, temp16.get());
      const auto promoted0 = PromoteTo(d32, Load(dbf16_half, temp16.get() + 0));
      const auto promoted1 = PromoteTo(d32, Load(dbf16_half, temp16.get() + N));

      // Smoke test: sum should be same (with tolerance for non-associativity)
      const auto sum_expected = ReduceSum(d32, Add(f0, f1));
      const auto sum_actual = ReduceSum(d32, Add(promoted0, promoted1));

      HWY_ASSERT(sum_expected - 1E-4f <= sum_actual &&
                 sum_actual <= sum_expected + 1E-4f);

      // Ensure values are the same after sorting to undo the Reorder
      Store(f0, d32, expected.get() + 0);
      Store(f1, d32, expected.get() + N);
      Store(promoted0, d32, actual.get() + 0);
      Store(promoted1, d32, actual.get() + N);
      Sort(expected.get(), 2 * N);
      Sort(actual.get(), 2 * N);
      HWY_ASSERT_VEC_EQ(d32, expected.get() + 0, Load(d32, actual.get() + 0));
      HWY_ASSERT_VEC_EQ(d32, expected.get() + N, Load(d32, actual.get() + N));
    }

    // Verify NaN, +/-0, and +/-Inf handling (permutation-invariant checks).
    for (size_t offset = 0; offset < kNumBF16DemoteNaN; offset += 2 * N) {
      for (size_t i = 0; i < 2 * N; ++i) {
        expected[i] = BitCastScalar<float>(
            kBF16DemoteNaNBits[(offset + i) % kNumBF16DemoteNaN]);
      }
      const auto f0 = Load(d32, expected.get() + 0);
      const auto f1 = Load(d32, expected.get() + N);
      Store(ReorderDemote2To(dbf16, f0, f1), dbf16, temp16.get());
      for (size_t i = 0; i < 2 * N; ++i) {
        const uint16_t bits = BitCastScalar<uint16_t>(temp16[i]);
        HWY_ASSERT((bits & 0x7FFFu) > 0x7F80u);
      }
    }

    const auto pos_zero = Set(d32, BitCastScalar<float>(uint32_t{0x00000000u}));
    const auto neg_zero = Set(d32, BitCastScalar<float>(uint32_t{0x80000000u}));
    Store(ReorderDemote2To(dbf16, pos_zero, neg_zero), dbf16, temp16.get());
    size_t pos_zero_count = 0;
    size_t neg_zero_count = 0;
    for (size_t i = 0; i < 2 * N; ++i) {
      const uint16_t bits = BitCastScalar<uint16_t>(temp16[i]);
      if (bits == 0x0000u) {
        ++pos_zero_count;
      } else if (bits == 0x8000u) {
        ++neg_zero_count;
      }
    }
    HWY_ASSERT_EQ(N, pos_zero_count);
    HWY_ASSERT_EQ(N, neg_zero_count);

    const auto pos_inf = Set(d32, BitCastScalar<float>(uint32_t{0x7F800000u}));
    const auto neg_inf = Set(d32, BitCastScalar<float>(uint32_t{0xFF800000u}));
    Store(ReorderDemote2To(dbf16, pos_inf, neg_inf), dbf16, temp16.get());
    size_t pos_inf_count = 0;
    size_t neg_inf_count = 0;
    for (size_t i = 0; i < 2 * N; ++i) {
      const uint16_t bits = BitCastScalar<uint16_t>(temp16[i]);
      if (bits == 0x7F80u) {
        ++pos_inf_count;
      } else if (bits == 0xFF80u) {
        ++neg_inf_count;
      }
    }
    HWY_ASSERT_EQ(N, pos_inf_count);
    HWY_ASSERT_EQ(N, neg_inf_count);
#else  // HWY_SCALAR
    (void)d32;
#endif
  }
};

class TestIntegerReorderDemote2To {
#if HWY_TARGET != HWY_SCALAR

 private:
  // In-place N^2 selection sort to avoid dependencies
  template <class T>
  static void Sort(T* p, size_t count) {
    for (size_t i = 0; i < count - 1; ++i) {
      // Find min_element
      size_t idx_min = i;
      for (size_t j = i + 1; j < count; j++) {
        if (p[j] < p[idx_min]) {
          idx_min = j;
        }
      }

      // Swap with current
      const T tmp = p[i];
      p[i] = p[idx_min];
      p[idx_min] = tmp;
    }
  }

  template <class T, class D, class DN>
  static void DoIntegerReorderDemote2ToTest(DN dn, T /* t */, D d) {
    using TN = TFromD<DN>;

    const size_t N = Lanes(d);
    const size_t twiceN = N * 2;
    auto from = AllocateAligned<T>(twiceN);
    auto expected = AllocateAligned<TN>(twiceN);
    auto actual = AllocateAligned<TN>(twiceN);
    HWY_ASSERT(from && expected && actual);

    // Narrower range in the wider type, for clamping before we cast
    const T min = ConvertScalarTo<T>(IsSigned<T>() ? LimitsMin<TN>() : TN{0});
    const T max = LimitsMax<TN>();

    RandomState rng;
    for (size_t rep = 0; rep < AdjustedReps(1000); ++rep) {
      for (size_t i = 0; i < twiceN; ++i) {
        const uint64_t bits = rng();
        CopyBytes<sizeof(T)>(&bits, &from[i]);  // not same size
        T val = from[i];
        // Workaround for GCC 15 bug: 'clamps' 73 to 255.
#if HWY_COMPILER_GCC_ACTUAL
        asm volatile("" : "+r"(val) : : "memory");
#endif
        expected[i] = static_cast<TN>(HWY_MIN(HWY_MAX(min, val), max));
      }

      const auto in_1 = Load(d, from.get());
      const auto in_2 = Load(d, from.get() + N);
      const auto demoted_vect = ReorderDemote2To(dn, in_1, in_2);
      Store(demoted_vect, dn, actual.get());
      Sort(actual.get(), twiceN);
      Sort(expected.get(), twiceN);
      HWY_ASSERT_ARRAY_EQ(expected.get(), actual.get(), twiceN);
    }

    for (size_t rep = 0; rep < AdjustedReps(1000); ++rep) {
      for (size_t i = 0; i < twiceN; ++i) {
        const uint64_t bits = rng();
        CopyBytes<sizeof(TN)>(&bits, &expected[i]);  // not same size
        if (!IsSigned<T>() && IsSigned<TN>()) {
          expected[i] &= static_cast<TN>(max);
        }

        from[i] = ConvertScalarTo<T>(expected[i]);
      }

      const auto in_1 = Load(d, from.get());
      const auto in_2 = Load(d, from.get() + N);
      const auto demoted_vect = ReorderDemote2To(dn, in_1, in_2);
      Store(demoted_vect, dn, actual.get());
      Sort(actual.get(), twiceN);
      Sort(expected.get(), twiceN);
      HWY_ASSERT_ARRAY_EQ(expected.get(), actual.get(), twiceN);
    }
  }
#endif

 public:
  template <typename T, class D>
  HWY_NOINLINE void operator()(T /*t*/, D d) {
#if HWY_TARGET != HWY_SCALAR
    const RepartitionToNarrow<D> dn;
    const RebindToSigned<decltype(dn)> dn_i;
    const RebindToUnsigned<decltype(dn)> dn_u;

    DoIntegerReorderDemote2ToTest(dn_i, T(), d);
    DoIntegerReorderDemote2ToTest(dn_u, T(), d);
#else
    (void)d;
#endif
  }
};

HWY_NOINLINE void TestAllReorderDemote2To() {
  ForUI163264(ForShrinkableVectors<TestIntegerReorderDemote2To>());
  ForShrinkableVectors<TestReorderDemote2To>()(float());
}

struct TestFloatOrderedDemote2To {
  template <typename TN, class DN>
  HWY_NOINLINE void operator()(TN /*t*/, DN dn) {
#if HWY_TARGET != HWY_SCALAR
    const RepartitionToWide<decltype(dn)> df;
    using TF = TFromD<decltype(df)>;
    const RebindToUnsigned<decltype(dn)> du16;
    const RebindToUnsigned<decltype(df)> du32;
    const Half<decltype(du16)> du16_half;
    const size_t N = Lanes(df);
    const size_t twiceN = N * 2;
    auto from = AllocateAligned<TF>(twiceN);
    auto expected = AllocateAligned<TN>(twiceN);
    HWY_ASSERT(from && expected);

    const auto u16_zero_vect = Zero(du16);
    const auto u16_one_vect = Set(du16, 1);

    RandomState rng;
    for (size_t rep = 0; rep < AdjustedReps(1000); ++rep) {
      for (size_t i = 0; i < twiceN; ++i) {
        from[i] = RandomFiniteValue<TF>(&rng);

        uint32_t u32Bits;
        CopyBytes<sizeof(uint32_t)>(&from[i], &u32Bits);

        const uint16_t expected_bf16_bits =
            static_cast<uint16_t>(u32Bits >> 16);

        CopyBytes<sizeof(TN)>(&expected_bf16_bits, &expected[i]);
      }

      const auto in_1 = Load(df, from.get());
      const auto in_2 = Load(df, from.get() + N);
      const auto actual = OrderedDemote2To(dn, in_1, in_2);

      // Adjust expected to account for any possible rounding that was
      // carried out by the OrderedDemote2To operation
      auto expected_vect = BitCast(du16, Load(dn, expected.get()));

      const auto low_f32_bits =
          Combine(du16, TruncateTo(du16_half, BitCast(du32, in_2)),
                  TruncateTo(du16_half, BitCast(du32, in_1)));
      // max_diff_from_expected is equal to (low_f32_bits == 0 ? 0 : 1)
      const auto max_diff_from_expected =
          Add(VecFromMask(du16, Eq(low_f32_bits, u16_zero_vect)), u16_one_vect);

      // expected_adj is equal to (actual_bits - expected_bits == 1 &&
      // max_diff_from_expected != 0) ? 1 : 0, where actual_bits is the bits of
      // actual and expected_bits is the bits of expected.
      auto expected_adj =
          And(max_diff_from_expected,
              VecFromMask(du16, Eq(Sub(BitCast(du16, actual), expected_vect),
                                   u16_one_vect)));

      // Increment expected_vect by expected_adj
      expected_vect = Add(expected_vect, expected_adj);

      // Store the adjusted expected_vect back into expected
      Store(BitCast(dn, expected_vect), dn, expected.get());
      HWY_ASSERT_VEC_EQ(dn, expected.get(), actual);
    }

    if (IsSame<TN, bfloat16_t>()) {
      for (size_t offset = 0; offset < kNumBF16DemoteNonNaN; offset += twiceN) {
        for (size_t i = 0; i < twiceN; ++i) {
          const uint32_t bits =
              kBF16DemoteNonNaNBits[(offset + i) % kNumBF16DemoteNonNaN];
          from[i] = BitCastScalar<TF>(bits);
          expected[i] = BitCastScalar<TN>(static_cast<uint16_t>(bits >> 16));
        }
        const auto actual = OrderedDemote2To(dn, Load(df, from.get()),
                                             Load(df, from.get() + N));
        HWY_ASSERT_VEC_EQ(du16, BitCast(du16, Load(dn, expected.get())),
                          BitCast(du16, actual));
      }

      auto actual_bf16 = AllocateAligned<TN>(twiceN);
      HWY_ASSERT(actual_bf16);
      for (size_t offset = 0; offset < kNumBF16DemoteNaN; offset += twiceN) {
        for (size_t i = 0; i < twiceN; ++i) {
          from[i] = BitCastScalar<TF>(
              kBF16DemoteNaNBits[(offset + i) % kNumBF16DemoteNaN]);
        }
        Store(OrderedDemote2To(dn, Load(df, from.get()),
                               Load(df, from.get() + N)),
              dn, actual_bf16.get());
        for (size_t i = 0; i < twiceN; ++i) {
          const uint16_t bits = BitCastScalar<uint16_t>(actual_bf16[i]);
          HWY_ASSERT((bits & 0x7FFFu) > 0x7F80u);
        }
      }
    }
#else
    (void)dn;
#endif
  }
};

class TestIntegerOrderedDemote2To {
#if HWY_TARGET != HWY_SCALAR

 private:
  template <class T, class D, class DN>
  static void DoIntegerOrderedDemote2ToTest(DN dn, T /*t*/, D d) {
    using TN = TFromD<DN>;

    const size_t N = Lanes(d);
    const size_t twiceN = N * 2;
    auto from = AllocateAligned<T>(twiceN);
    auto expected = AllocateAligned<TN>(twiceN);
    HWY_ASSERT(from && expected);

    // Narrower range in the wider type, for clamping before we cast
    const T min = ConvertScalarTo<T>(IsSigned<T>() ? LimitsMin<TN>() : TN{0});
    const T max = LimitsMax<TN>();

    RandomState rng;
    for (size_t rep = 0; rep < AdjustedReps(1000); ++rep) {
      for (size_t i = 0; i < twiceN; ++i) {
        const uint64_t bits = rng();
        CopyBytes<sizeof(T)>(&bits, &from[i]);  // not same size
        T val = from[i];
        // Workaround for GCC 15 bug: 'clamps' 73 to 255.
#if HWY_COMPILER_GCC_ACTUAL
        asm volatile("" : "+r"(val) : : "memory");
#endif
        expected[i] = static_cast<TN>(HWY_MIN(HWY_MAX(min, val), max));
      }

      const auto in_1 = Load(d, from.get());
      const auto in_2 = Load(d, from.get() + N);
      const auto actual = OrderedDemote2To(dn, in_1, in_2);
      HWY_ASSERT_VEC_EQ(dn, expected.get(), actual);
    }

    for (size_t rep = 0; rep < AdjustedReps(1000); ++rep) {
      for (size_t i = 0; i < twiceN; ++i) {
        const uint64_t bits = rng();
        CopyBytes<sizeof(TN)>(&bits, &expected[i]);  // not same size
        if (!IsSigned<T>() && IsSigned<TN>()) {
          expected[i] &= static_cast<TN>(max);
        }

        from[i] = ConvertScalarTo<T>(expected[i]);
      }

      const auto in_1 = Load(d, from.get());
      const auto in_2 = Load(d, from.get() + N);
      const auto actual = OrderedDemote2To(dn, in_1, in_2);
      HWY_ASSERT_VEC_EQ(dn, expected.get(), actual);
    }
  }
#endif

 public:
  template <typename T, class D>
  HWY_NOINLINE void operator()(T /*t*/, D d) {
#if HWY_TARGET != HWY_SCALAR
    const RepartitionToNarrow<D> dn;
    const RebindToSigned<decltype(dn)> dn_i;
    const RebindToUnsigned<decltype(dn)> dn_u;

    DoIntegerOrderedDemote2ToTest(dn_i, T(), d);
    DoIntegerOrderedDemote2ToTest(dn_u, T(), d);
#else
    (void)d;
#endif
  }
};

HWY_NOINLINE void TestAllOrderedDemote2To() {
  ForUI163264(ForShrinkableVectors<TestIntegerOrderedDemote2To>());
  ForShrinkableVectors<TestFloatOrderedDemote2To>()(bfloat16_t());
  // TODO(janwas): replace previous line with this once supported
  // ForSpecialTypes(ForShrinkableVectors<TestFloatOrderedDemote2To>());
}

class TestShiftRightAndDemote2To {
#if HWY_TARGET != HWY_SCALAR

 private:
  // The fused ops must match the unfused reference on the same target, so the
  // lane order is identical and we can compare directly without sorting.
  template <int kShiftAmt, class DN, class D, class V = VFromD<D>>
  static HWY_INLINE void Verify(DN dn, D /*d*/, V a, V b, const char* filename,
                                const int line) {
    AssertVecEqual(dn,
                   ReorderDemote2To(dn, ShiftRight<kShiftAmt>(a),
                                    ShiftRight<kShiftAmt>(b)),
                   ReorderShiftRightAndDemote2To<kShiftAmt>(dn, a, b), filename,
                   line);
    AssertVecEqual(dn,
                   ReorderDemote2To(dn, RoundingShiftRight<kShiftAmt>(a),
                                    RoundingShiftRight<kShiftAmt>(b)),
                   ReorderRoundingShiftRightAndDemote2To<kShiftAmt>(dn, a, b),
                   filename, line);
    AssertVecEqual(dn,
                   OrderedDemote2To(dn, ShiftRight<kShiftAmt>(a),
                                    ShiftRight<kShiftAmt>(b)),
                   OrderedShiftRightAndDemote2To<kShiftAmt>(dn, a, b), filename,
                   line);
    AssertVecEqual(dn,
                   OrderedDemote2To(dn, RoundingShiftRight<kShiftAmt>(a),
                                    RoundingShiftRight<kShiftAmt>(b)),
                   OrderedRoundingShiftRightAndDemote2To<kShiftAmt>(dn, a, b),
                   filename, line);
  }

  template <typename T, class D, class DN>
  static void DoTest(DN dn, T /*t*/, D d) {
    using TN = TFromD<DN>;
    const size_t N = Lanes(d);
    const size_t twiceN = N * 2;
    auto from = AllocateAligned<T>(twiceN);
    HWY_ASSERT(from);

    RandomState rng;
    for (size_t rep = 0; rep < AdjustedReps(200); ++rep) {
      for (size_t i = 0; i < twiceN; ++i) {
        const uint64_t bits = rng();
        CopyBytes<sizeof(T)>(&bits, &from[i]);  // not same size
      }
      const auto a = Load(d, from.get());
      const auto b = Load(d, from.get() + N);

      Verify<0>(dn, d, a, b, __FILE__, __LINE__);
      Verify<1>(dn, d, a, b, __FILE__, __LINE__);
      Verify<static_cast<int>(sizeof(TN) * 4)>(dn, d, a, b, __FILE__, __LINE__);
      Verify<static_cast<int>(sizeof(TN) * 8 - 1)>(dn, d, a, b, __FILE__,
                                                   __LINE__);
      Verify<static_cast<int>(sizeof(TN) * 8)>(dn, d, a, b, __FILE__, __LINE__);
      Verify<static_cast<int>(sizeof(TN) * 8 + 1)>(dn, d, a, b, __FILE__,
                                                   __LINE__);
      Verify<static_cast<int>(sizeof(T) * 8 - 1)>(dn, d, a, b, __FILE__,
                                                  __LINE__);
    }

    // Deterministic boundary & lane-order sweeps (critical for k=1, half-width,
    // half-width+1 saturation/rounding boundaries on u16->u8, i16->i8,
    // u32->u16, and i32->i16).
    constexpr int kMaxShift = static_cast<int>(sizeof(T) * 8 - 1);
    HWY_IF_CONSTEXPR (sizeof(T) == 2 && !IsSigned<T>()) {
      static constexpr uint16_t kEdges[] = {0,     1,     127,   128,   129,
                                            255,   256,   32767, 32768, 65151,
                                            65152, 65407, 65408, 65534, 65535};
      constexpr size_t kNumEdges = sizeof(kEdges) / sizeof(kEdges[0]);
      const size_t num_rots = HWY_MAX(twiceN, kNumEdges);
      for (size_t rot = 0; rot < num_rots; ++rot) {
        for (size_t i = 0; i < twiceN; ++i) {
          from[i] = static_cast<T>(kEdges[(i + rot) % kNumEdges]);
        }
        const auto a = Load(d, from.get());
        const auto b = Load(d, from.get() + N);
        Verify<0>(dn, d, a, b, __FILE__, __LINE__);
        Verify<1>(dn, d, a, b, __FILE__, __LINE__);
        Verify<2>(dn, d, a, b, __FILE__, __LINE__);
        Verify<HWY_MIN(7, kMaxShift)>(dn, d, a, b, __FILE__, __LINE__);
        Verify<HWY_MIN(8, kMaxShift)>(dn, d, a, b, __FILE__, __LINE__);
        Verify<HWY_MIN(9, kMaxShift)>(dn, d, a, b, __FILE__, __LINE__);
        Verify<HWY_MIN(15, kMaxShift)>(dn, d, a, b, __FILE__, __LINE__);
      }
    }
    HWY_IF_CONSTEXPR (sizeof(T) == 2 && IsSigned<T>()) {
      static constexpr int16_t kEdges[] = {
          -32768, -32767, -32641, -32640, -32513, -32512, -256, -129,  -128,
          -127,   -2,     -1,     0,      1,      2,      127,  128,   255,
          32511,  32512,  32639,  32640,  32766,  32767};
      constexpr size_t kNumEdges = sizeof(kEdges) / sizeof(kEdges[0]);
      const size_t num_rots = HWY_MAX(twiceN, kNumEdges);
      for (size_t rot = 0; rot < num_rots; ++rot) {
        for (size_t i = 0; i < twiceN; ++i) {
          from[i] = static_cast<T>(kEdges[(i + rot) % kNumEdges]);
        }
        const auto a = Load(d, from.get());
        const auto b = Load(d, from.get() + N);
        Verify<0>(dn, d, a, b, __FILE__, __LINE__);
        Verify<1>(dn, d, a, b, __FILE__, __LINE__);
        Verify<2>(dn, d, a, b, __FILE__, __LINE__);
        Verify<HWY_MIN(7, kMaxShift)>(dn, d, a, b, __FILE__, __LINE__);
        Verify<HWY_MIN(8, kMaxShift)>(dn, d, a, b, __FILE__, __LINE__);
        Verify<HWY_MIN(9, kMaxShift)>(dn, d, a, b, __FILE__, __LINE__);
        Verify<HWY_MIN(15, kMaxShift)>(dn, d, a, b, __FILE__, __LINE__);
      }
    }
    HWY_IF_CONSTEXPR (sizeof(T) == 4 && !IsSigned<T>()) {
      static constexpr uint32_t kEdges[] = {
          0u,          1u,          32767u,      32768u,      65535u,
          65536u,      0x7FFFFFFFu, 0x80000000u, 0xFFFE7FFFu, 0xFFFE8000u,
          0xFFFF7FFFu, 0xFFFF8000u, 0xFFFFFFFEu, 0xFFFFFFFFu};
      constexpr size_t kNumEdges = sizeof(kEdges) / sizeof(kEdges[0]);
      const size_t num_rots = HWY_MAX(twiceN, kNumEdges);
      for (size_t rot = 0; rot < num_rots; ++rot) {
        for (size_t i = 0; i < twiceN; ++i) {
          from[i] = static_cast<T>(kEdges[(i + rot) % kNumEdges]);
        }
        const auto a = Load(d, from.get());
        const auto b = Load(d, from.get() + N);
        Verify<0>(dn, d, a, b, __FILE__, __LINE__);
        Verify<1>(dn, d, a, b, __FILE__, __LINE__);
        Verify<2>(dn, d, a, b, __FILE__, __LINE__);
        Verify<HWY_MIN(15, kMaxShift)>(dn, d, a, b, __FILE__, __LINE__);
        Verify<HWY_MIN(16, kMaxShift)>(dn, d, a, b, __FILE__, __LINE__);
        Verify<HWY_MIN(17, kMaxShift)>(dn, d, a, b, __FILE__, __LINE__);
        Verify<HWY_MIN(31, kMaxShift)>(dn, d, a, b, __FILE__, __LINE__);
      }
    }
    HWY_IF_CONSTEXPR (sizeof(T) == 4 && IsSigned<T>()) {
      static constexpr int32_t kEdges[] = {
          LimitsMin<int32_t>(), -0x7FFF8000, -65536,     -32769,
          -32768,               -1,          0,          1,
          32767,                32768,       0x7FFF7FFF, 0x7FFF8000,
          LimitsMax<int32_t>()};
      constexpr size_t kNumEdges = sizeof(kEdges) / sizeof(kEdges[0]);
      const size_t num_rots = HWY_MAX(twiceN, kNumEdges);
      for (size_t rot = 0; rot < num_rots; ++rot) {
        for (size_t i = 0; i < twiceN; ++i) {
          from[i] = static_cast<T>(kEdges[(i + rot) % kNumEdges]);
        }
        const auto a = Load(d, from.get());
        const auto b = Load(d, from.get() + N);
        Verify<0>(dn, d, a, b, __FILE__, __LINE__);
        Verify<1>(dn, d, a, b, __FILE__, __LINE__);
        Verify<HWY_MIN(15, kMaxShift)>(dn, d, a, b, __FILE__, __LINE__);
        Verify<HWY_MIN(16, kMaxShift)>(dn, d, a, b, __FILE__, __LINE__);
        Verify<HWY_MIN(17, kMaxShift)>(dn, d, a, b, __FILE__, __LINE__);
        Verify<HWY_MIN(31, kMaxShift)>(dn, d, a, b, __FILE__, __LINE__);
      }
    }
  }
#endif

 public:
  template <typename T, class D>
  HWY_NOINLINE void operator()(T /*t*/, D d) {
#if HWY_TARGET != HWY_SCALAR
    const RepartitionToNarrow<D> dn;
    const RebindToSigned<decltype(dn)> dn_i;
    const RebindToUnsigned<decltype(dn)> dn_u;

    DoTest(dn_i, T(), d);
    DoTest(dn_u, T(), d);
#else
    (void)d;
#endif
  }
};

HWY_NOINLINE void TestAllShiftRightAndDemote2To() {
  ForUI163264(ForShrinkableVectors<TestShiftRightAndDemote2To>());
}

#if HWY_HAVE_FLOAT64
struct TestI32F64 {
  template <typename TF, class DF>
  HWY_NOINLINE void operator()(TF /*unused*/, const DF df) {
    using TI = int32_t;
    const Rebind<TI, DF> di;
    const size_t N = Lanes(df);

    // Integer positive
    HWY_ASSERT_VEC_EQ(di, Iota(di, 4), DemoteTo(di, Iota(df, 4.0)));

    // Integer negative
    HWY_ASSERT_VEC_EQ(di, Iota(di, -static_cast<TI>(N)),
                      DemoteTo(di, Iota(df, -ConvertScalarTo<TF>(N))));

    // Above positive
    HWY_ASSERT_VEC_EQ(di, Iota(di, 2), DemoteTo(di, Iota(df, 2.001)));

    // Below positive
    HWY_ASSERT_VEC_EQ(di, Iota(di, 3), DemoteTo(di, Iota(df, 3.9999)));

    const TF eps = static_cast<TF>(0.0001);
    // Above negative
    HWY_ASSERT_VEC_EQ(
        di, Iota(di, -static_cast<TI>(N)),
        DemoteTo(di, Iota(df, -ConvertScalarTo<TF>(N + 1) + eps)));

    // Below negative
    HWY_ASSERT_VEC_EQ(
        di, Iota(di, -static_cast<TI>(N + 1)),
        DemoteTo(di, Iota(df, -ConvertScalarTo<TF>(N + 1) - eps)));

    // Huge positive float
    HWY_ASSERT_VEC_EQ(di, Set(di, LimitsMax<TI>()),
                      DemoteTo(di, Set(df, TF(1E12))));

    // Huge negative float
    HWY_ASSERT_VEC_EQ(di, Set(di, LimitsMin<TI>()),
                      DemoteTo(di, Set(df, TF(-1E12))));
  }
};
#endif  // HWY_HAVE_FLOAT64

HWY_NOINLINE void TestAllI32F64() {
#if HWY_HAVE_FLOAT64
  ForDemoteVectors<TestI32F64>()(double());
#endif
}

}  // namespace
// NOLINTNEXTLINE(google-readability-namespace-comments)
}  // namespace HWY_NAMESPACE
}  // namespace hwy
HWY_AFTER_NAMESPACE();

#endif  //  !HWY_IS_MSAN

#if HWY_ONCE
namespace hwy {
namespace {
#if !HWY_IS_MSAN
HWY_BEFORE_TEST(HwyDemoteTest);
HWY_EXPORT_AND_TEST_P(HwyDemoteTest, TestAllDemoteToInt);
HWY_EXPORT_AND_TEST_P(HwyDemoteTest, TestAllDemoteToMixed);
HWY_EXPORT_AND_TEST_P(HwyDemoteTest, TestAllDemoteToFloat);
HWY_EXPORT_AND_TEST_P(HwyDemoteTest, TestAllDemoteUI64ToFloat);
HWY_EXPORT_AND_TEST_P(HwyDemoteTest, TestAllDemoteToBF16);
HWY_EXPORT_AND_TEST_P(HwyDemoteTest, TestAllReorderDemote2To);
HWY_EXPORT_AND_TEST_P(HwyDemoteTest, TestAllOrderedDemote2To);
HWY_EXPORT_AND_TEST_P(HwyDemoteTest, TestAllShiftRightAndDemote2To);
HWY_EXPORT_AND_TEST_P(HwyDemoteTest, TestAllI32F64);
HWY_AFTER_TEST();
#endif  //  !HWY_IS_MSAN
}  // namespace
}  // namespace hwy
HWY_TEST_MAIN();
#endif  // HWY_ONCE
