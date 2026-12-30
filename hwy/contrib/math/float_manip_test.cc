// Copyright 2026 Google LLC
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

#include <stdint.h>

#include <cmath>
#include <limits>
#include <vector>

#include "hwy/base.h"

#ifndef HWY_DISABLED_TARGETS
#define HWY_DISABLED_TARGETS (HWY_NEON | HWY_SVE)
#endif  // HWY_DISABLED_TARGETS

// clang-format off
#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "hwy/contrib/math/float_manip_test.cc"
#include "hwy/foreach_target.h"  // IWYU pragma: keep
#include "hwy/highway.h"
#include "hwy/contrib/math/float_manip-inl.h"
#include "hwy/tests/test_util-inl.h"
// clang-format on

HWY_BEFORE_NAMESPACE();
namespace hwy {
namespace HWY_NAMESPACE {
namespace {

template <typename T>
bool BitEqual(T a, T b) {
  if (ScalarIsNaN(a) && ScalarIsNaN(b)) return true;
  using TU = MakeUnsigned<T>;
  return BitCastScalar<TU>(a) == BitCastScalar<TU>(b);
}

// A spread of interesting magnitudes for both float32 and float64.
template <typename T>
std::vector<T> SampleValues() {
  const T inf = std::numeric_limits<T>::infinity();
  const T tiny = std::numeric_limits<T>::denorm_min();
  const T min_norm = std::numeric_limits<T>::min();
  const T max_norm = std::numeric_limits<T>::max();
  std::vector<T> v = {T(0),
                      T(-0.0),
                      T(1),
                      T(-1),
                      T(2),
                      T(0.5),
                      T(-0.5),
                      T(3),
                      T(1.5),
                      T(-2.25),
                      T(123.4375),
                      T(-9999.5),
                      T(1e10),
                      T(-1e-10),
                      T(0.1),
                      T(7),
                      min_norm,
                      -min_norm,
                      tiny,
                      -tiny,
                      tiny * 7,
                      min_norm * T(1.5),
                      max_norm,
                      -max_norm,
                      inf,
                      -inf,
                      std::numeric_limits<T>::quiet_NaN()};
  RandomState rng;
  for (int i = 0; i < 64; ++i) {
    const uint64_t bits = Random64(&rng);
    T x;
    if (sizeof(T) == 4) {
      const uint32_t b = static_cast<uint32_t>(bits);
      CopyBytes<4>(&b, &x);
    } else {
      CopyBytes<8>(&bits, &x);
    }
    v.push_back(x);
  }
  return v;
}

struct TestIlogb {
  template <typename T, class D>
  HWY_NOINLINE void operator()(T /*t*/, D d) {
    const RebindToSigned<D> di;
    using TI = TFromD<decltype(di)>;
    for (const T x : SampleValues<T>()) {
#if HWY_TARGET <= HWY_NEON_WITHOUT_AES && HWY_ARCH_ARM_V7
      // ARMv7 NEON flushes subnormals to zero in hardware.
      if (x != T(0) && std::abs(x) < 1e-37f) {
        continue;
      }
#endif
      const TI actual = GetLane(Ilogb(d, Set(d, x)));
      if (x == T(0) || ScalarIsNaN(x)) {
        HWY_ASSERT_EQ(LimitsMin<TI>(), actual);
      } else if (ScalarIsInf(x)) {
        HWY_ASSERT_EQ(LimitsMax<TI>(), actual);
      } else {
        HWY_ASSERT_EQ(static_cast<TI>(std::ilogb(x)), actual);
      }
    }
  }
};

struct TestLogb {
  template <typename T, class D>
  HWY_NOINLINE void operator()(T /*t*/, D d) {
    for (const T x : SampleValues<T>()) {
#if HWY_TARGET <= HWY_NEON_WITHOUT_AES && HWY_ARCH_ARM_V7
      // ARMv7 NEON flushes subnormals to zero in hardware.
      if (x != T(0) && std::abs(x) < 1e-37f) {
        continue;
      }
#endif
      const T actual = GetLane(Logb(d, Set(d, x)));
      const T expected = std::logb(x);
      HWY_ASSERT(BitEqual(expected, actual));
    }
  }
};

struct TestModf {
  template <typename T, class D>
  HWY_NOINLINE void operator()(T /*t*/, D d) {
    for (const T x : SampleValues<T>()) {
#if HWY_TARGET <= HWY_NEON_WITHOUT_AES && HWY_ARCH_ARM_V7
      // ARMv7 NEON flushes subnormals to zero in hardware.
      if (x != T(0) && std::abs(x) < 1e-37f) {
        continue;
      }
#endif
      T expected_int;
      const T expected_frac = std::modf(x, &expected_int);
      VFromD<D> actual_int;
      const T actual_frac = GetLane(Modf(d, Set(d, x), actual_int));
      HWY_ASSERT(BitEqual(expected_frac, actual_frac));
      HWY_ASSERT(BitEqual(expected_int, GetLane(actual_int)));
    }
  }
};

struct TestNextAfter {
  template <typename T, class D>
  HWY_NOINLINE void operator()(T /*t*/, D d) {
    const auto vals = SampleValues<T>();
    for (const T a : vals) {
      for (const T b : vals) {
        const T expected = std::nextafter(a, b);
#if HWY_TARGET <= HWY_NEON_WITHOUT_AES && HWY_ARCH_ARM_V7
        // ARMv7 NEON flushes subnormals to zero in hardware.
        if ((a != T(0) && std::abs(a) < 1e-37f) ||
            (b != T(0) && std::abs(b) < 1e-37f) ||
            (expected != T(0) && std::abs(expected) < 1e-37f)) {
          continue;
        }
#endif
        const T actual = GetLane(NextAfter(d, Set(d, a), Set(d, b)));
        HWY_ASSERT(BitEqual(expected, actual));
      }
    }
  }
};

struct TestFmod {
  template <typename T, class D>
  HWY_NOINLINE void operator()(T /*t*/, D d) {
    using TU = MakeUnsigned<T>;
    const size_t N = Lanes(d);
    const std::vector<T> samples = SampleValues<T>();
    std::vector<T> xs, ys;
    for (const T x : samples) {
      for (const T y : samples) {
        xs.push_back(x);
        ys.push_back(y);
      }
    }
    RandomState rng;
    const size_t reps = AdjustedReps(10000);
    // The path depends on the largest quotient in a vector, hence test small
    // (one division), medium (several) and arbitrary quotients separately.
    for (const uint64_t max_quotient_bits : {8u, 64u, 0u}) {
      for (size_t i = 0; i < reps; ++i) {
        TU y_bits = static_cast<TU>(Random64(&rng));
        // With few mantissa bits, x below is often an exact multiple of y.
        if (i % 4 == 0) y_bits &= static_cast<TU>(~(MantissaMask<T>() >> 4));
        const T y = BitCastScalar<T>(y_bits);
        T x = BitCastScalar<T>(static_cast<TU>(Random64(&rng)));
        if (max_quotient_bits != 0) {
          const uint64_t bits = 1 + Random64(&rng) % max_quotient_bits;
          x = y * static_cast<T>(Random64(&rng) >> (64 - bits));
          if (i % 8 >= 4) x = std::nextafter(x, T(0));
        }
        xs.push_back(x);
        ys.push_back(y);
      }
    }
    while (xs.size() % N != 0) {
      xs.push_back(T(1));
      ys.push_back(T(1));
    }

    auto actual = AllocateAligned<T>(N);
    HWY_ASSERT(actual);
    for (size_t i = 0; i < xs.size(); i += N) {
      Store(Fmod(d, LoadU(d, &xs[i]), LoadU(d, &ys[i])), d, actual.get());
      for (size_t j = 0; j < N; ++j) {
        const T x = xs[i + j];
        const T y = ys[i + j];
        const T expected = std::fmod(x, y);
#if HWY_TARGET <= HWY_NEON_WITHOUT_AES && HWY_ARCH_ARM_V7
        // ARMv7 NEON flushes subnormals to zero in hardware.
        if ((x != T(0) && std::abs(x) < 1e-37f) ||
            (y != T(0) && std::abs(y) < 1e-37f) ||
            (expected != T(0) && std::abs(expected) < 1e-37f)) {
          continue;
        }
#endif
        if (!BitEqual(expected, actual[j])) {
          HWY_ABORT("%s Fmod(%.17g, %.17g): expected %.17g actual %.17g\n",
                    TypeName(T(), N).c_str(), static_cast<double>(x),
                    static_cast<double>(y), static_cast<double>(expected),
                    static_cast<double>(actual[j]));
        }
      }
    }
  }
};

void TestAllIlogb() { ForFloat3264Types(ForPartialVectors<TestIlogb>()); }
void TestAllLogb() { ForFloat3264Types(ForPartialVectors<TestLogb>()); }
void TestAllModf() { ForFloat3264Types(ForPartialVectors<TestModf>()); }
void TestAllNextAfter() {
  ForFloat3264Types(ForPartialVectors<TestNextAfter>());
}
void TestAllFmod() { ForFloat3264Types(ForPartialVectors<TestFmod>()); }

}  // namespace
// NOLINTNEXTLINE(google-readability-namespace-comments)
}  // namespace HWY_NAMESPACE
}  // namespace hwy
HWY_AFTER_NAMESPACE();

#if HWY_ONCE
namespace hwy {
HWY_BEFORE_TEST(FloatManipTest);
HWY_EXPORT_AND_TEST_P(FloatManipTest, TestAllIlogb);
HWY_EXPORT_AND_TEST_P(FloatManipTest, TestAllLogb);
HWY_EXPORT_AND_TEST_P(FloatManipTest, TestAllModf);
HWY_EXPORT_AND_TEST_P(FloatManipTest, TestAllNextAfter);
HWY_EXPORT_AND_TEST_P(FloatManipTest, TestAllFmod);
HWY_AFTER_TEST();
}  // namespace hwy
HWY_TEST_MAIN();
#endif  // HWY_ONCE
