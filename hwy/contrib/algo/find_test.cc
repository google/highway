// Copyright 2022 Google LLC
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

#include <algorithm>  // std::find_if, std::any_of, std::unique, std::mismatch
#include <vector>

#include "hwy/aligned_allocator.h"
#include "hwy/base.h"
#include "hwy/print.h"

// clang-format off
#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "hwy/contrib/algo/find_test.cc"
#include "hwy/foreach_target.h"  // IWYU pragma: keep
#include "hwy/highway.h"
#include "hwy/contrib/algo/find-inl.h"
#include "hwy/tests/test_util-inl.h"
// clang-format on

HWY_BEFORE_NAMESPACE();
namespace hwy {
namespace HWY_NAMESPACE {
namespace {

// Returns random number in [-8, 8] - we use knowledge of the range to Find()
// values we know are not present.
template <typename T>
T Random(RandomState& rng) {
  const int32_t bits = static_cast<int32_t>(Random32(&rng)) & 1023;
  double val = (bits - 512) / 64.0;
  // Clamp negative to zero for unsigned types.
  if (!hwy::IsSigned<T>() && val < 0.0) {
    val = -val;
  }
  return ConvertScalarTo<T>(val);
}

// Invokes Test (e.g. TestFind) with all arg combinations.
template <class Test>
struct ForeachCountAndMisalign {
  template <typename T, class D>
  HWY_NOINLINE void operator()(T /*unused*/, D d) const {
    RandomState rng;
    const size_t N = Lanes(d);
    const size_t misalignments[3] = {0, N / 4, 3 * N / 5};

    // Find() checks 8 vectors at a time, so we want to cover a fairly large
    // range without oversampling (checking every possible count).
    std::vector<size_t> counts(AdjustedReps(512));
    for (size_t& count : counts) {
      count = static_cast<size_t>(rng()) % (16 * N + 1);
    }
    counts[0] = 0;  // ensure we test count=0.

    for (size_t count : counts) {
      for (size_t m : misalignments) {
        Test()(d, count, m, rng);
      }
    }
  }
};

struct TestFind {
  template <class D>
  void operator()(D d, size_t count, size_t misalign, RandomState& rng) {
    using T = TFromD<D>;
    // Must allocate at least one even if count is zero.
    AlignedPtr<T> storage = AllocateAligned<T>(HWY_MAX(1, misalign + count));
    HWY_ASSERT(storage);
    T* in = storage.get() + misalign;
    for (size_t i = 0; i < count; ++i) {
      in[i] = Random<T>(rng);
    }

    // For each position, search for that element (which we know is there)
    for (size_t pos = 0; pos < count; ++pos) {
      const size_t actual = Find(d, in[pos], in, count);
      const size_t actual_last = FindLast(d, in[pos], in, count);
      size_t expected_last = count;
      for (size_t i = count; i != 0; --i) {
        if (IsEqual(in[i - 1], in[pos])) {
          expected_last = i - 1;
          break;
        }
      }
      HWY_ASSERT_EQ(expected_last, actual_last);

      // We may have found an earlier occurrence of the same value; ensure the
      // value is the same, and that it is the first.
      if (!IsEqual(in[pos], in[actual])) {
        fprintf(stderr, "%s count %d, found %.15f at %d but wanted %.15f\n",
                hwy::TypeName(T(), Lanes(d)).c_str(), static_cast<int>(count),
                ConvertScalarTo<double>(in[actual]), static_cast<int>(actual),
                ConvertScalarTo<double>(in[pos]));
        HWY_ASSERT(false);
      }
      for (size_t i = 0; i < actual; ++i) {
        if (IsEqual(in[i], in[pos])) {
          fprintf(stderr, "%s count %d, found %f at %d but Find returned %d\n",
                  hwy::TypeName(T(), Lanes(d)).c_str(), static_cast<int>(count),
                  ConvertScalarTo<double>(in[i]), static_cast<int>(i),
                  static_cast<int>(actual));
          HWY_ASSERT(false);
        }
      }
    }

    // Also search for values we know not to be present (out of range)
    HWY_ASSERT_EQ(count, Find(d, ConvertScalarTo<T>(9), in, count));
    HWY_ASSERT_EQ(count, Find(d, ConvertScalarTo<T>(-9), in, count));
    HWY_ASSERT_EQ(count, FindLast(d, ConvertScalarTo<T>(9), in, count));
    HWY_ASSERT_EQ(count, FindLast(d, ConvertScalarTo<T>(-9), in, count));
  }
};

void TestAllFind() {
  ForAllTypes(ForPartialVectors<ForeachCountAndMisalign<TestFind>>());
}

struct TestFindIf {
  template <class D>
  void operator()(D d, size_t count, size_t misalign, RandomState& rng) {
    using T = TFromD<D>;
    using TI = MakeSigned<T>;
    // Must allocate at least one even if count is zero.
    AlignedPtr<T> storage = AllocateAligned<T>(HWY_MAX(1, misalign + count));
    HWY_ASSERT(storage);
    T* in = storage.get() + misalign;
    for (size_t i = 0; i < count; ++i) {
      in[i] = Random<T>(rng);
      HWY_ASSERT(ConvertScalarTo<TI>(in[i]) <= 8);
      HWY_ASSERT(!hwy::IsSigned<T>() || ConvertScalarTo<TI>(in[i]) >= -8);
    }

    bool found_any = false;
    bool not_found_any = false;

    // unsigned T would be promoted to signed and compare greater than any
    // negative val, whereas Set() would just cast to an unsigned value and the
    // comparison remains unsigned, so avoid negative numbers there.
    const int min_val = IsSigned<T>() ? -9 : 0;
    // Includes out-of-range value 9 to test the not-found path.
    for (int val = min_val; val <= 9; ++val) {
      const auto greater = [val](const auto d2, const auto v) HWY_ATTR {
        return Gt(v, Set(d2, ConvertScalarTo<T>(val)));
      };
      const size_t actual = FindIf(d, in, count, greater);
      const size_t actual_last = FindLastIf(d, in, count, greater);
      found_any |= actual < count;
      not_found_any |= actual == count;

      const auto pos = std::find_if(
          in, in + count, [val](T x) { return x > ConvertScalarTo<T>(val); });
      // Convert returned iterator to index.
      const size_t expected = static_cast<size_t>(pos - in);
      if (expected != actual) {
        fprintf(stderr, "%s count %d val %d, expected %d actual %d\n",
                hwy::TypeName(T(), Lanes(d)).c_str(), static_cast<int>(count),
                val, static_cast<int>(expected), static_cast<int>(actual));
        hwy::detail::PrintArray(hwy::detail::MakeTypeInfo<T>(), "in", in, count,
                                0, count);
        HWY_ASSERT(false);
      }

      size_t expected_last = count;
      for (size_t i = count; i != 0; --i) {
        if (in[i - 1] > ConvertScalarTo<T>(val)) {
          expected_last = i - 1;
          break;
        }
      }
      HWY_ASSERT_EQ(expected_last, actual_last);
    }

    // We will always not-find something due to val=9.
    HWY_ASSERT(not_found_any);
    // We'll find something unless the input is empty or {0} - because 0 > i
    // is false for all i=[0,9].
    if (count != 0 && in[0] != ConvertScalarTo<T>(0)) {
      HWY_ASSERT(found_any);
    }

    const auto always = [](const auto /*d2*/, const auto v) HWY_ATTR {
      return Eq(v, v);
    };
    const auto never = [](const auto /*d2*/, const auto v) HWY_ATTR {
      return Ne(v, v);
    };
    HWY_ASSERT_EQ(count == 0 ? count : count - 1,
                  FindLastIf(d, in, count, always));
    HWY_ASSERT_EQ(count, FindLastIf(d, in, count, never));
  }
};

void TestAllFindIf() {
  ForAllTypes(ForPartialVectors<ForeachCountAndMisalign<TestFindIf>>());
}

struct TestAnyAllNone {
  template <class D>
  void operator()(D d, size_t count, size_t misalign, RandomState& rng) {
    using T = TFromD<D>;
    // Must allocate at least one even if count is zero.
    AlignedPtr<T> storage = AllocateAligned<T>(HWY_MAX(1, misalign + count));
    HWY_ASSERT(storage);
    T* in = storage.get() + misalign;
    for (size_t i = 0; i < count; ++i) {
      in[i] = Random<T>(rng);
    }

    // Same sweep as TestFindIf: unsigned T must not be compared against a
    // negative value, and 9 is out of range so the predicate is never true.
    const int min_val = IsSigned<T>() ? -9 : 0;
    for (int val = min_val; val <= 9; ++val) {
      const auto greater = [val](const auto d2, const auto v) HWY_ATTR {
        return Gt(v, Set(d2, ConvertScalarTo<T>(val)));
      };
      const auto scalar = [val](T x) { return x > ConvertScalarTo<T>(val); };

      const bool any = AnyOf(d, in, count, greater);
      const bool all = AllOf(d, in, count, greater);
      const bool none = NoneOf(d, in, count, greater);

      const bool expected_any = std::any_of(in, in + count, scalar);
      const bool expected_all = std::all_of(in, in + count, scalar);
      const bool expected_none = std::none_of(in, in + count, scalar);

      if (any != expected_any || all != expected_all || none != expected_none) {
        fprintf(stderr,
                "%s count %d val %d: any %d want %d, all %d want %d, none %d "
                "want %d\n",
                hwy::TypeName(T(), Lanes(d)).c_str(), static_cast<int>(count),
                val, any, expected_any, all, expected_all, none, expected_none);
        hwy::detail::PrintArray(hwy::detail::MakeTypeInfo<T>(), "in", in, count,
                                0, count);
        HWY_ASSERT(false);
      }
    }

    // The sweep above never satisfies the predicate for every element of an
    // unsigned array, because zero is not greater than zero. Pin both extremes
    // explicitly: a predicate that holds everywhere, and one that holds
    // nowhere.
    const auto always = [](const auto d2, const auto v) HWY_ATTR {
      return Ge(v, Set(d2, LowestValue<TFromD<decltype(d2)>>()));
    };
    const auto never = [](const auto d2, const auto v) HWY_ATTR {
      return Lt(v, Set(d2, LowestValue<TFromD<decltype(d2)>>()));
    };
    HWY_ASSERT(AllOf(d, in, count, always));
    HWY_ASSERT(NoneOf(d, in, count, never));
    HWY_ASSERT(!AnyOf(d, in, count, never));
    // Empty input has nothing to find, but vacuously satisfies AllOf.
    HWY_ASSERT_EQ(count != 0, AnyOf(d, in, count, always));
    HWY_ASSERT(AllOf(d, in, 0, never));
  }
};

void TestAllAnyAllNone() {
  ForAllTypes(ForPartialVectors<ForeachCountAndMisalign<TestAnyAllNone>>());
}

struct TestUnique {
  template <class D>
  void operator()(D d, size_t count, size_t misalign, RandomState& rng) {
    using T = TFromD<D>;
    if (count == 0) return;  // Unique requires count > 0.

    AlignedPtr<T> storage = AllocateAligned<T>(HWY_MAX(1, misalign + count));
    HWY_ASSERT(storage);
    T* in = storage.get() + misalign;

    // Fill with sorted values that have various duplicate patterns.
    // Use small range to encourage duplicates.
    T val = ConvertScalarTo<T>(0);
    for (size_t i = 0; i < count; ++i) {
      in[i] = val;
      // Advance value sometimes (random skip), creating variable-length runs.
      if ((Random32(&rng) & 3) != 0) {
        val = static_cast<T>(static_cast<MakeUnsigned<T>>(val) + 1);
      }
    }

    // Compute reference via std::unique on a copy.
    std::vector<T> expected(in, in + count);
    auto end = std::unique(expected.begin(), expected.end());
    const size_t expected_count = static_cast<size_t>(end - expected.begin());

    // Must come before Unique, which modifies `in`.
    HWY_ASSERT_EQ(expected_count == count, AllUnique(d, in, count));

    const size_t actual_count = Unique(d, in, count);
    if (actual_count != expected_count) {
      HWY_ABORT("%s count %zu: expected %zu unique, got %zu\n",
                hwy::TypeName(T(), Lanes(d)).c_str(), count, expected_count,
                actual_count);
    }
    for (size_t i = 0; i < expected_count; ++i) {
      if (!IsEqual(in[i], expected[i])) {
        HWY_ABORT("%s count %zu: mismatch at %zu, expected %f got %f\n",
                  hwy::TypeName(T(), Lanes(d)).c_str(), count, i,
                  ConvertScalarTo<double>(expected[i]),
                  ConvertScalarTo<double>(in[i]));
      }
    }
  }
};

// Targeted test for duplicates that straddle the vector boundary, i.e. the
// last element of one vector equals the first element of the next. Random
// TestUnique may not reliably hit this alignment.
struct TestUniqueBoundary {
  template <class T, class D>
  HWY_NOINLINE void operator()(T /*unused*/, D d) {
    const size_t N = Lanes(d);
    if (N < 2) return;

    // Test various counts near multiples of N.
    for (size_t extra = 1; extra <= HWY_MIN(N, size_t{4}); ++extra) {
      const size_t count = N + extra;  // crosses at least one boundary

      AlignedPtr<T> storage = AllocateAligned<T>(count);
      HWY_ASSERT(storage);
      T* in = storage.get();

      // Fill with all-distinct sorted values.
      for (size_t i = 0; i < count; ++i) {
        in[i] = ConvertScalarTo<T>(i);
      }
      HWY_ASSERT(AllUnique(d, in, count));

      // Force a duplicate pair that straddles the vector boundary.
      in[N] = in[N - 1];
      HWY_ASSERT(!AllUnique(d, in, count));

      // Compute reference.
      std::vector<T> expected(in, in + count);
      auto end = std::unique(expected.begin(), expected.end());
      const size_t expected_count = static_cast<size_t>(end - expected.begin());

      const size_t actual_count = Unique(d, in, count);
      if (actual_count != expected_count) {
        HWY_ABORT(
            "%s boundary count %zu (N=%zu, extra=%zu): "
            "expected %zu unique, got %zu\n",
            hwy::TypeName(T(), Lanes(d)).c_str(), count, N, extra,
            expected_count, actual_count);
      }
      for (size_t i = 0; i < expected_count; ++i) {
        if (!IsEqual(in[i], expected[i])) {
          HWY_ABORT("%s boundary count %zu: mismatch at %zu\n",
                    hwy::TypeName(T(), Lanes(d)).c_str(), count, i);
        }
      }

      // Also test: all elements the same (worst case for Unique).
      for (size_t i = 0; i < count; ++i) {
        in[i] = ConvertScalarTo<T>(42);
      }
      HWY_ASSERT(!AllUnique(d, in, count));
      const size_t all_same_count = Unique(d, in, count);
      if (all_same_count != 1) {
        HWY_ABORT("%s boundary count %zu: all-same expected 1, got %zu\n",
                  hwy::TypeName(T(), Lanes(d)).c_str(), count, all_same_count);
      }
    }
  }
};

// Alternating 0/1 has no equal neighbors; then plant one pair at every
// position.
struct TestAllUniqueEveryPos {
  template <class T, class D>
  HWY_NOINLINE void operator()(T /*unused*/, D d) {
    const size_t N = Lanes(d);
    for (size_t count : {size_t{0}, size_t{1}, size_t{2}, N, N + 1, 2 * N,
                         2 * N + 1, 3 * N - 1, 3 * N, 9 * N + 3}) {
      AlignedPtr<T> storage = AllocateAligned<T>(count + 1);
      HWY_ASSERT(storage);
      T* in = storage.get() + 1;  // misaligned
      for (size_t i = 0; i < count; ++i) in[i] = ConvertScalarTo<T>(i & 1);
      HWY_ASSERT(AllUnique(d, in, count));
      for (size_t k = 1; k < count; ++k) {
        in[k] = in[k - 1];
        HWY_ASSERT(!AllUnique(d, in, count));
        in[k] = ConvertScalarTo<T>(k & 1);
      }
    }
  }
};

struct TestEqualSpan {
  template <class D>
  void operator()(D d, size_t count, size_t misalign, RandomState& rng) {
    using T = TFromD<D>;
    // Two separate allocations: EqualSpan takes HWY_RESTRICT pointers, so the
    // spans must not overlap. Must allocate at least one even if count is zero.
    AlignedPtr<T> storage_a = AllocateAligned<T>(HWY_MAX(1, misalign + count));
    AlignedPtr<T> storage_b = AllocateAligned<T>(HWY_MAX(1, misalign + count));
    HWY_ASSERT(storage_a && storage_b);
    T* a = storage_a.get() + misalign;
    T* b = storage_b.get() + misalign;
    for (size_t i = 0; i < count; ++i) {
      a[i] = Random<T>(rng);
      b[i] = a[i];
    }

    // HWY_ATTR because the lambda calls EqualSpan: clang does not propagate
    // the enclosing function's target attribute into a lambda body.
    const auto check = [&](bool expected, size_t pos) HWY_ATTR {
      const bool actual = EqualSpan(d, a, b, count);
      // std::equal is the reference; `expected` additionally pins down what the
      // caller believes, so a bug in either one is visible.
      const bool reference = std::equal(a, a + count, b);
      if (actual != expected || reference != expected) {
        fprintf(stderr,
                "%s count %d misalign %d differing pos %d: got %d, std %d, "
                "want %d\n",
                hwy::TypeName(T(), Lanes(d)).c_str(), static_cast<int>(count),
                static_cast<int>(misalign), static_cast<int>(pos), actual,
                reference, expected);
        HWY_ASSERT(false);
      }
    };

    // Identical contents, including count == 0.
    check(true, count);

    // Random<T> returns values in [-8, 8], so 9 never occurs and is guaranteed
    // to differ from whatever is already there.
    const T differs = ConvertScalarTo<T>(9);

    // A single differing element must be found wherever it is. Sweeping the
    // final N indices is what catches a tail that is skipped, over-read, or
    // masked off: those are the lanes LoadN zero-fills.
    const size_t N = Lanes(d);
    const size_t tail_begin = count > N ? count - N : 0;
    for (size_t pos = tail_begin; pos < count; ++pos) {
      const T old = b[pos];
      b[pos] = differs;
      check(false, pos);
      b[pos] = old;
    }

    // Plus the first and middle elements, which land in the unrolled loop.
    for (size_t pos : {size_t{0}, count / 2}) {
      if (pos >= count) continue;
      const T old = b[pos];
      b[pos] = differs;
      check(false, pos);
      b[pos] = old;
    }

    // Restored: equal again.
    check(true, count);

    // A shorter count must ignore a difference beyond it.
    if (count != 0) {
      const T old = b[count - 1];
      b[count - 1] = differs;
      HWY_ASSERT(EqualSpan(d, a, b, count - 1));
      b[count - 1] = old;
    }
  }
};

// As with std::equal, spans holding a NaN at the same index are unequal.
struct TestEqualSpanNaN {
  template <class D>
  void operator()(D d, size_t count, size_t misalign, RandomState& rng) {
    using T = TFromD<D>;
    if (count == 0) return;

    AlignedPtr<T> storage_a = AllocateAligned<T>(misalign + count);
    AlignedPtr<T> storage_b = AllocateAligned<T>(misalign + count);
    HWY_ASSERT(storage_a && storage_b);
    T* a = storage_a.get() + misalign;
    T* b = storage_b.get() + misalign;
    for (size_t i = 0; i < count; ++i) {
      a[i] = Random<T>(rng);
      b[i] = a[i];
    }

    const T nan = GetLane(NaN(d));
    for (size_t pos : {size_t{0}, count / 2, count - 1}) {
      const T old = a[pos];
      a[pos] = nan;
      b[pos] = nan;
      HWY_ASSERT(!std::equal(a, a + count, b));
      if (EqualSpan(d, a, b, count)) {
        fprintf(stderr, "%s count %d misalign %d NaN at %d: got equal\n",
                hwy::TypeName(T(), Lanes(d)).c_str(), static_cast<int>(count),
                static_cast<int>(misalign), static_cast<int>(pos));
        HWY_ASSERT(false);
      }
      a[pos] = old;
      b[pos] = old;
    }
  }
};

void TestAllEqualSpan() {
  ForAllTypes(ForPartialVectors<ForeachCountAndMisalign<TestEqualSpan>>());
  ForFloatTypes(ForPartialVectors<ForeachCountAndMisalign<TestEqualSpanNaN>>());
}

struct TestMismatch {
  template <class D>
  void operator()(D d, size_t count, size_t misalign, RandomState& rng) {
    using T = TFromD<D>;
    // Two separate allocations: Mismatch takes HWY_RESTRICT pointers, so the
    // spans must not overlap. Must allocate at least one even if count is zero.
    AlignedPtr<T> storage_a = AllocateAligned<T>(HWY_MAX(1, misalign + count));
    AlignedPtr<T> storage_b = AllocateAligned<T>(HWY_MAX(1, misalign + count));
    HWY_ASSERT(storage_a && storage_b);
    T* a = storage_a.get() + misalign;
    T* b = storage_b.get() + misalign;
    for (size_t i = 0; i < count; ++i) {
      a[i] = Random<T>(rng);
      b[i] = a[i];
    }

    const auto check = [&](size_t expected, size_t pos) HWY_ATTR {
      const size_t actual = Mismatch(d, a, b, count);
      const size_t reference =
          static_cast<size_t>(std::mismatch(a, a + count, b).first - a);
      if (actual != expected || reference != expected) {
        fprintf(stderr,
                "%s count %d misalign %d differing pos %d: got %d, std %d, "
                "want %d\n",
                hwy::TypeName(T(), Lanes(d)).c_str(), static_cast<int>(count),
                static_cast<int>(misalign), static_cast<int>(pos),
                static_cast<int>(actual), static_cast<int>(reference),
                static_cast<int>(expected));
        HWY_ASSERT(false);
      }
    };

    // Identical contents, including count == 0: first differing index is
    // `count`.
    check(count, count);
    HWY_ASSERT(EqualSpan(d, a, b, count));

    // Random<T> returns values in [-8, 8], so 9 never occurs and is guaranteed
    // to differ from whatever is already there.
    const T differs = ConvertScalarTo<T>(9);

    // A single differing element must return its index wherever it is.
    // Sweeping the final N indices is what catches a tail that is skipped,
    // over-read, or masked off: those are the lanes LoadN zero-fills.
    const size_t N = Lanes(d);
    const size_t tail_begin = count > N ? count - N : 0;
    for (size_t pos = tail_begin; pos < count; ++pos) {
      const T old = b[pos];
      b[pos] = differs;
      check(pos, pos);
      HWY_ASSERT(!EqualSpan(d, a, b, count));
      b[pos] = old;
    }

    // Plus the first and middle elements, which land in the unrolled loop.
    for (size_t pos : {size_t{0}, count / 2}) {
      if (pos >= count) continue;
      const T old = b[pos];
      b[pos] = differs;
      check(pos, pos);
      b[pos] = old;
    }

    // Two differences: the first index wins.
    if (count >= 2) {
      const T old0 = b[0];
      const T old1 = b[count - 1];
      b[0] = differs;
      b[count - 1] = differs;
      check(0, 0);
      b[0] = old0;
      b[count - 1] = old1;
    }

    // Restored: equal again.
    check(count, count);

    // A shorter count must ignore a difference beyond it.
    if (count != 0) {
      const T old = b[count - 1];
      b[count - 1] = differs;
      HWY_ASSERT(Mismatch(d, a, b, count - 1) == count - 1);
      b[count - 1] = old;
    }
  }
};

// As with EqualSpan and std::equal, a NaN at the same index is a mismatch.
struct TestMismatchNaN {
  template <class D>
  void operator()(D d, size_t count, size_t misalign, RandomState& rng) {
    using T = TFromD<D>;
    if (count == 0) return;

    AlignedPtr<T> storage_a = AllocateAligned<T>(misalign + count);
    AlignedPtr<T> storage_b = AllocateAligned<T>(misalign + count);
    HWY_ASSERT(storage_a && storage_b);
    T* a = storage_a.get() + misalign;
    T* b = storage_b.get() + misalign;
    for (size_t i = 0; i < count; ++i) {
      a[i] = Random<T>(rng);
      b[i] = a[i];
    }

    const T nan = GetLane(NaN(d));
    for (size_t pos : {size_t{0}, count / 2, count - 1}) {
      const T old = a[pos];
      a[pos] = nan;
      b[pos] = nan;
      HWY_ASSERT(!std::equal(a, a + count, b));
      const size_t actual = Mismatch(d, a, b, count);
      if (actual != pos) {
        fprintf(stderr, "%s count %d misalign %d NaN at %d: got %d\n",
                hwy::TypeName(T(), Lanes(d)).c_str(), static_cast<int>(count),
                static_cast<int>(misalign), static_cast<int>(pos),
                static_cast<int>(actual));
        HWY_ASSERT(false);
      }
      a[pos] = old;
      b[pos] = old;
    }
  }
};

void TestAllMismatch() {
  ForAllTypes(ForPartialVectors<ForeachCountAndMisalign<TestMismatch>>());
  ForFloatTypes(ForPartialVectors<ForeachCountAndMisalign<TestMismatchNaN>>());
}

void TestAllUnique() {
  ForUI(ForPartialVectors<ForeachCountAndMisalign<TestUnique>>());
  ForUI(ForGEVectors<64, TestUniqueBoundary>());
  ForAllTypes(ForPartialVectors<TestAllUniqueEveryPos>());
}

}  // namespace
// NOLINTNEXTLINE(google-readability-namespace-comments)
}  // namespace HWY_NAMESPACE
}  // namespace hwy
HWY_AFTER_NAMESPACE();

#if HWY_ONCE
namespace hwy {
namespace {
HWY_BEFORE_TEST(FindTest);
HWY_EXPORT_AND_TEST_P(FindTest, TestAllFind);
HWY_EXPORT_AND_TEST_P(FindTest, TestAllFindIf);
HWY_EXPORT_AND_TEST_P(FindTest, TestAllAnyAllNone);
HWY_EXPORT_AND_TEST_P(FindTest, TestAllEqualSpan);
HWY_EXPORT_AND_TEST_P(FindTest, TestAllMismatch);
HWY_EXPORT_AND_TEST_P(FindTest, TestAllUnique);
HWY_AFTER_TEST();
}  // namespace
}  // namespace hwy
HWY_TEST_MAIN();
#endif  // HWY_ONCE
