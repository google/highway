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

#include <stdio.h>

#include <utility>
#include <vector>

#include "hwy/aligned_allocator.h"
#include "hwy/base.h"

// clang-format off
#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "hwy/contrib/algo/minmax_value_test.cc"
#include "hwy/foreach_target.h"  // IWYU pragma: keep
#include "hwy/highway.h"
#include "hwy/contrib/algo/minmax-inl.h"
#include "hwy/tests/test_util-inl.h"
// clang-format on

HWY_BEFORE_NAMESPACE();
namespace hwy {
namespace HWY_NAMESPACE {
namespace {

template <typename T>
T Random(RandomState& rng) {
  const int32_t bits = static_cast<int32_t>(Random32(&rng)) & 1023;
  double val = (bits - 512) / 64.0;
  if (!hwy::IsSigned<T>() && val < 0.0) {
    val = -val;
  }
  return ConvertScalarTo<T>(val);
}

template <typename T>
T ScalarMin(const T* in, size_t count) {
  T result = hwy::PositiveInfOrHighestValue<T>();
  for (size_t i = 0; i < count; ++i) {
    if (in[i] < result) {
      result = in[i];
    }
  }
  return result;
}

template <typename T>
T ScalarMax(const T* in, size_t count) {
  T result = hwy::NegativeInfOrLowestValue<T>();
  for (size_t i = 0; i < count; ++i) {
    if (in[i] > result) {
      result = in[i];
    }
  }
  return result;
}

template <typename T>
size_t ScalarIndexOfMin(const T* in, size_t count) {
  if (count == 0) return count;
  size_t best = 0;
  for (size_t i = 1; i < count; ++i) {
    if (in[i] < in[best]) best = i;
  }
  return best;
}

template <typename T>
size_t ScalarIndexOfMax(const T* in, size_t count) {
  if (count == 0) return count;
  size_t best = 0;
  for (size_t i = 1; i < count; ++i) {
    if (in[i] > in[best]) best = i;
  }
  return best;
}

template <class Test>
struct ForeachCountAndMisalign {
  template <typename T, class D>
  HWY_NOINLINE void operator()(T /*unused*/, D d) const {
    RandomState rng;
    const size_t N = Lanes(d);
    const size_t misalignments[3] = {0, N / 4, 3 * N / 5};

    std::vector<size_t> counts(AdjustedReps(512));
    for (size_t& count : counts) {
      count = static_cast<size_t>(rng()) % (16 * N + 1);
    }
    counts[0] = 0;

    for (size_t count : counts) {
      for (size_t m : misalignments) {
        Test()(d, count, m, rng);
      }
    }
  }
};

struct TestMinValue {
  template <class D>
  void operator()(D d, size_t count, size_t misalign, RandomState& rng) {
    using T = TFromD<D>;
    AlignedPtr<T> storage = AllocateAligned<T>(HWY_MAX(1, misalign + count));
    HWY_ASSERT(storage);
    T* in = storage.get() + misalign;
    for (size_t i = 0; i < count; ++i) {
      in[i] = Random<T>(rng);
    }

    const T expected = ScalarMin(in, count);
    const T actual = MinValue(d, in, count);

    if (!IsEqual(expected, actual)) {
      fprintf(stderr, "%s count %d misalign %d: MinValue expected %f got %f\n",
              hwy::TypeName(T(), Lanes(d)).c_str(), static_cast<int>(count),
              static_cast<int>(misalign), ConvertScalarTo<double>(expected),
              ConvertScalarTo<double>(actual));
      HWY_ASSERT(false);
    }
  }
};

struct TestMaxValue {
  template <class D>
  void operator()(D d, size_t count, size_t misalign, RandomState& rng) {
    using T = TFromD<D>;
    AlignedPtr<T> storage = AllocateAligned<T>(HWY_MAX(1, misalign + count));
    HWY_ASSERT(storage);
    T* in = storage.get() + misalign;
    for (size_t i = 0; i < count; ++i) {
      in[i] = Random<T>(rng);
    }

    const T expected = ScalarMax(in, count);
    const T actual = MaxValue(d, in, count);

    if (!IsEqual(expected, actual)) {
      fprintf(stderr, "%s count %d misalign %d: MaxValue expected %f got %f\n",
              hwy::TypeName(T(), Lanes(d)).c_str(), static_cast<int>(count),
              static_cast<int>(misalign), ConvertScalarTo<double>(expected),
              ConvertScalarTo<double>(actual));
      HWY_ASSERT(false);
    }
  }
};

struct TestIndexOfMin {
  template <class D>
  void operator()(D d, size_t count, size_t misalign, RandomState& rng) {
    using T = TFromD<D>;
    AlignedPtr<T> storage = AllocateAligned<T>(HWY_MAX(1, misalign + count));
    HWY_ASSERT(storage);
    T* in = storage.get() + misalign;
    for (size_t i = 0; i < count; ++i) {
      in[i] = Random<T>(rng);
    }

    const size_t expected = ScalarIndexOfMin(in, count);
    const size_t actual = IndexOfMin(d, in, count);

    if (expected != actual) {
      fprintf(stderr,
              "%s count %d misalign %d: IndexOfMin expected %d got %d\n",
              hwy::TypeName(T(), Lanes(d)).c_str(), static_cast<int>(count),
              static_cast<int>(misalign), static_cast<int>(expected),
              static_cast<int>(actual));
      HWY_ASSERT(false);
    }
  }
};

struct TestIndexOfMax {
  template <class D>
  void operator()(D d, size_t count, size_t misalign, RandomState& rng) {
    using T = TFromD<D>;
    AlignedPtr<T> storage = AllocateAligned<T>(HWY_MAX(1, misalign + count));
    HWY_ASSERT(storage);
    T* in = storage.get() + misalign;
    for (size_t i = 0; i < count; ++i) {
      in[i] = Random<T>(rng);
    }

    const size_t expected = ScalarIndexOfMax(in, count);
    const size_t actual = IndexOfMax(d, in, count);

    if (expected != actual) {
      fprintf(stderr,
              "%s count %d misalign %d: IndexOfMax expected %d got %d\n",
              hwy::TypeName(T(), Lanes(d)).c_str(), static_cast<int>(count),
              static_cast<int>(misalign), static_cast<int>(expected),
              static_cast<int>(actual));
      HWY_ASSERT(false);
    }
  }
};

struct TestMinMaxValue {
  template <class D>
  void operator()(D d, size_t count, size_t misalign, RandomState& rng) {
    using T = TFromD<D>;
    AlignedPtr<T> storage = AllocateAligned<T>(HWY_MAX(1, misalign + count));
    HWY_ASSERT(storage);
    T* in = storage.get() + misalign;
    for (size_t i = 0; i < count; ++i) {
      in[i] = Random<T>(rng);
    }

    const T expected_min = ScalarMin(in, count);
    const T expected_max = ScalarMax(in, count);
    const std::pair<T, T> actual = MinMaxValue(d, in, count);

    if (!IsEqual(expected_min, actual.first) ||
        !IsEqual(expected_max, actual.second)) {
      fprintf(stderr,
              "%s count %d misalign %d: MinMaxValue expected {%f, %f} got "
              "{%f, %f}\n",
              hwy::TypeName(T(), Lanes(d)).c_str(), static_cast<int>(count),
              static_cast<int>(misalign), ConvertScalarTo<double>(expected_min),
              ConvertScalarTo<double>(expected_max),
              ConvertScalarTo<double>(actual.first),
              ConvertScalarTo<double>(actual.second));
      HWY_ASSERT(false);
    }
  }
};

struct TestIndexOfMinMax {
  template <class D>
  void operator()(D d, size_t count, size_t misalign, RandomState& rng) {
    using T = TFromD<D>;
    AlignedPtr<T> storage = AllocateAligned<T>(HWY_MAX(1, misalign + count));
    HWY_ASSERT(storage);
    T* in = storage.get() + misalign;
    for (size_t i = 0; i < count; ++i) {
      in[i] = Random<T>(rng);
    }

    const size_t expected_min = ScalarIndexOfMin(in, count);
    const size_t expected_max = ScalarIndexOfMax(in, count);
    const std::pair<size_t, size_t> actual = IndexOfMinMax(d, in, count);

    if (expected_min != actual.first || expected_max != actual.second) {
      fprintf(stderr,
              "%s count %d misalign %d: IndexOfMinMax expected {%d, %d} got "
              "{%d, %d}\n",
              hwy::TypeName(T(), Lanes(d)).c_str(), static_cast<int>(count),
              static_cast<int>(misalign), static_cast<int>(expected_min),
              static_cast<int>(expected_max), static_cast<int>(actual.first),
              static_cast<int>(actual.second));
      HWY_ASSERT(false);
    }
  }
};

// The random test above never reaches the block counter's limit, so this walks
// a single extreme value through a span long enough to need several segments.
struct TestIndexOfExtremeInLongSpan {
  template <typename T, class D>
  HWY_NOINLINE void operator()(T /*unused*/, D d) const {
    const size_t N = Lanes(d);
    // 8-bit lanes can only count 255 blocks, so this spans more than one
    // segment for them. Wider lanes run it as a single segment.
    const size_t count = 300 * N;
    AlignedPtr<T> storage = AllocateAligned<T>(count);
    HWY_ASSERT(storage);
    T* in = storage.get();

    // A flat span means every position ties; the lowest index must win.
    for (size_t i = 0; i < count; ++i) {
      in[i] = ConvertScalarTo<T>(1);
    }
    HWY_ASSERT_EQ(size_t{0}, IndexOfMin(d, in, count));
    HWY_ASSERT_EQ(size_t{0}, IndexOfMax(d, in, count));
    HWY_ASSERT_EQ(size_t{0}, IndexOfMinMax(d, in, count).first);
    HWY_ASSERT_EQ(size_t{0}, IndexOfMinMax(d, in, count).second);

    // A unique extreme either side of the 8-bit segment boundary, and at both
    // ends, so a mishandled segment base shows up as a wrong index.
    const size_t positions[] = {0, N - 1, 254 * N, 255 * N, 256 * N, count - 1};
    for (size_t pos : positions) {
      if (pos >= count) continue;
      const size_t first_flat = (pos == 0) ? 1 : 0;
      in[pos] = ConvertScalarTo<T>(0);
      HWY_ASSERT_EQ(pos, IndexOfMin(d, in, count));
      HWY_ASSERT_EQ(pos, IndexOfMinMax(d, in, count).first);
      HWY_ASSERT_EQ(first_flat, IndexOfMinMax(d, in, count).second);
      in[pos] = ConvertScalarTo<T>(1);

      in[pos] = ConvertScalarTo<T>(2);
      HWY_ASSERT_EQ(pos, IndexOfMax(d, in, count));
      HWY_ASSERT_EQ(pos, IndexOfMinMax(d, in, count).second);
      HWY_ASSERT_EQ(first_flat, IndexOfMinMax(d, in, count).first);
      in[pos] = ConvertScalarTo<T>(1);
    }

    // A span made entirely of the identity value never compares strictly
    // better than the accumulator, so no lane's block counter is ever written
    // and no segment ever beats the running best. Index 0 is the only correct
    // answer, since every position ties.
    for (size_t i = 0; i < count; ++i) {
      in[i] = hwy::PositiveInfOrHighestValue<T>();
    }
    HWY_ASSERT_EQ(size_t{0}, IndexOfMin(d, in, count));
    HWY_ASSERT_EQ(size_t{0}, IndexOfMinMax(d, in, count).first);
    HWY_ASSERT_EQ(size_t{0}, IndexOfMinMax(d, in, count).second);

    for (size_t i = 0; i < count; ++i) {
      in[i] = hwy::NegativeInfOrLowestValue<T>();
    }
    HWY_ASSERT_EQ(size_t{0}, IndexOfMax(d, in, count));
    HWY_ASSERT_EQ(size_t{0}, IndexOfMinMax(d, in, count).first);
    HWY_ASSERT_EQ(size_t{0}, IndexOfMinMax(d, in, count).second);
  }
};

struct TestIndexOfExtremeNaN {
  template <typename T, class D>
  HWY_NOINLINE void operator()(T /*unused*/, D d) const {
    const size_t N = Lanes(d);
    const T nan = GetLane(NaN(d));
    // Cover scalar, sub-vector, single-vector, and unrolled + tail paths
    const size_t counts[] = {1, N > 1 ? N - 1 : 1, N, 2 * N + 1, 6 * N + 3};

    for (size_t count : counts) {
      AlignedPtr<T> storage = AllocateAligned<T>(count);
      HWY_ASSERT(storage);
      T* in = storage.get();

      for (size_t i = 0; i < count; ++i) {
        in[i] = nan;
      }
      HWY_ASSERT_EQ(size_t{0}, IndexOfMin(d, in, count));
      HWY_ASSERT_EQ(size_t{0}, IndexOfMax(d, in, count));
      HWY_ASSERT_EQ(size_t{0}, IndexOfMinMax(d, in, count).first);
      HWY_ASSERT_EQ(size_t{0}, IndexOfMinMax(d, in, count).second);

      if (count > 1) {
        for (size_t i = 1; i < count; ++i) {
          in[i] = ConvertScalarTo<T>(0);
        }
        HWY_ASSERT_EQ(size_t{1}, IndexOfMin(d, in, count));
        HWY_ASSERT_EQ(size_t{1}, IndexOfMax(d, in, count));
        HWY_ASSERT_EQ(size_t{1}, IndexOfMinMax(d, in, count).first);
        HWY_ASSERT_EQ(size_t{1}, IndexOfMinMax(d, in, count).second);

        if (2 * N < count) {
          in[2 * N] = nan;
        }
        in[count - 1] = nan;

        const size_t positions[] = {1, N, 4 * N, 5 * N, count - 1};
        for (size_t pos : positions) {
          if (pos >= count) continue;
          const T old = in[pos];
          in[pos] = ConvertScalarTo<T>(-2);
          HWY_ASSERT_EQ(pos, IndexOfMin(d, in, count));
          HWY_ASSERT_EQ(pos, IndexOfMinMax(d, in, count).first);

          in[pos] = ConvertScalarTo<T>(2);
          HWY_ASSERT_EQ(pos, IndexOfMax(d, in, count));
          HWY_ASSERT_EQ(pos, IndexOfMinMax(d, in, count).second);
          in[pos] = old;
        }
      }
    }
  }
};

void TestAllIndexOfMin() {
  ForAllTypes(ForPartialVectors<ForeachCountAndMisalign<TestIndexOfMin>>());
}

void TestAllIndexOfMax() {
  ForAllTypes(ForPartialVectors<ForeachCountAndMisalign<TestIndexOfMax>>());
}

void TestAllIndexOfExtremeInLongSpan() {
  ForAllTypes(ForPartialVectors<TestIndexOfExtremeInLongSpan>());
}

void TestAllIndexOfExtremeNaN() {
  ForFloatTypes(ForPartialVectors<TestIndexOfExtremeNaN>());
}

void TestAllMinValue() {
  ForAllTypes(ForPartialVectors<ForeachCountAndMisalign<TestMinValue>>());
}

void TestAllMaxValue() {
  ForAllTypes(ForPartialVectors<ForeachCountAndMisalign<TestMaxValue>>());
}

void TestAllMinMaxValue() {
  ForAllTypes(ForPartialVectors<ForeachCountAndMisalign<TestMinMaxValue>>());
}

void TestAllIndexOfMinMax() {
  ForAllTypes(ForPartialVectors<ForeachCountAndMisalign<TestIndexOfMinMax>>());
}

}  // namespace
// NOLINTNEXTLINE(google-readability-namespace-comments)
}  // namespace HWY_NAMESPACE
}  // namespace hwy
HWY_AFTER_NAMESPACE();

#if HWY_ONCE
namespace hwy {
namespace {
HWY_BEFORE_TEST(MinMaxTest);
HWY_EXPORT_AND_TEST_P(MinMaxTest, TestAllMinValue);
HWY_EXPORT_AND_TEST_P(MinMaxTest, TestAllMaxValue);
HWY_EXPORT_AND_TEST_P(MinMaxTest, TestAllIndexOfMin);
HWY_EXPORT_AND_TEST_P(MinMaxTest, TestAllIndexOfMax);
HWY_EXPORT_AND_TEST_P(MinMaxTest, TestAllIndexOfExtremeInLongSpan);
HWY_EXPORT_AND_TEST_P(MinMaxTest, TestAllIndexOfExtremeNaN);
HWY_EXPORT_AND_TEST_P(MinMaxTest, TestAllMinMaxValue);
HWY_EXPORT_AND_TEST_P(MinMaxTest, TestAllIndexOfMinMax);
HWY_AFTER_TEST();
}  // namespace
}  // namespace hwy
HWY_TEST_MAIN();
#endif  // HWY_ONCE
