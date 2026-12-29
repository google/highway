// Copyright 2021 Google LLC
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
#include <stdio.h>

#include <algorithm>
#include <unordered_map>
#include <utility>
#include <vector>

#include "hwy/aligned_allocator.h"  // IsAligned
#include "hwy/base.h"
#include "hwy/contrib/sort/vqsort.h"
#include "hwy/detect_compiler_arch.h"

// clang-format off
#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "hwy/contrib/sort/sort_unit_test.cc"  // NOLINT
// clang-format on
#include "hwy/foreach_target.h"  // IWYU pragma: keep
#include "hwy/highway.h"
// After highway.h
#include "hwy/contrib/sort/algo-inl.h"
#include "hwy/contrib/sort/result-inl.h"
#include "hwy/contrib/sort/traits128-inl.h"
#include "hwy/contrib/sort/vqsort-inl.h"  // BaseCase
#include "hwy/print-inl.h"
#include "hwy/tests/test_util-inl.h"

HWY_BEFORE_NAMESPACE();
namespace hwy {
namespace HWY_NAMESPACE {
namespace {

using detail::OrderAscending;
using detail::SharedTraits;
using detail::TraitsLane;

#if !HAVE_INTEL && HWY_TARGET != HWY_SCALAR
using detail::OrderAscending128;
using detail::OrderDescending128;
using detail::Traits128;
#endif  // !HAVE_INTEL && HWY_TARGET != HWY_SCALAR

#if VQSORT_ENABLED || HWY_IDE

// Verify the corner cases of LargerSortValue/SmallerSortValue, used to
// implement PrevValue/NextValue.
struct TestFloatLargerSmaller {
  template <typename T, class D>
  HWY_NOINLINE void operator()(T, D d) {
    const Vec<D> p0 = Zero(d);
    const Vec<D> p1 = Set(d, ConvertScalarTo<T>(1));
    const Vec<D> pinf = Inf(d);
    const Vec<D> peps = Set(d, hwy::Epsilon<T>());
    const Vec<D> pmax = Set(d, hwy::HighestValue<T>());

    const Vec<D> n0 = Neg(p0);
    const Vec<D> n1 = Neg(p1);
    const Vec<D> ninf = Neg(pinf);
    const Vec<D> neps = Neg(peps);
    const Vec<D> nmax = Neg(pmax);

    // Larger(0) is the smallest subnormal, typically eps * FLT_MIN.
    const RebindToUnsigned<D> du;
    const Vec<D> psub = BitCast(d, Set(du, 1));
    const Vec<D> nsub = Neg(psub);
    HWY_ASSERT(AllTrue(d, Lt(psub, peps)));
    HWY_ASSERT(AllTrue(d, Gt(nsub, neps)));

    // +/-0 moves to +/- smallest subnormal.
    HWY_ASSERT_VEC_EQ(d, psub, detail::LargerSortValue(d, p0));
    HWY_ASSERT_VEC_EQ(d, nsub, detail::SmallerSortValue(d, p0));
    HWY_ASSERT_VEC_EQ(d, psub, detail::LargerSortValue(d, n0));
    HWY_ASSERT_VEC_EQ(d, nsub, detail::SmallerSortValue(d, n0));

    // The next magnitude larger than 1 is (1 + eps) by definition.
    HWY_ASSERT_VEC_EQ(d, Add(p1, peps), detail::LargerSortValue(d, p1));
    HWY_ASSERT_VEC_EQ(d, Add(n1, neps), detail::SmallerSortValue(d, n1));
    // 1-eps and -1+eps are slightly different, but we can still ensure the
    // next values are less than 1 / greater than -1.
    HWY_ASSERT(AllTrue(d, Gt(p1, detail::SmallerSortValue(d, p1))));
    HWY_ASSERT(AllTrue(d, Lt(n1, detail::LargerSortValue(d, n1))));

    // Even for large (finite) values, we can move toward/away from infinity.
    HWY_ASSERT_VEC_EQ(d, pinf, detail::LargerSortValue(d, pmax));
    HWY_ASSERT_VEC_EQ(d, ninf, detail::SmallerSortValue(d, nmax));
    HWY_ASSERT(AllTrue(d, Gt(pmax, detail::SmallerSortValue(d, pmax))));
    HWY_ASSERT(AllTrue(d, Lt(nmax, detail::LargerSortValue(d, nmax))));

    // For infinities, results are unchanged or the extremal finite value.
    HWY_ASSERT_VEC_EQ(d, pinf, detail::LargerSortValue(d, pinf));
    HWY_ASSERT_VEC_EQ(d, pmax, detail::SmallerSortValue(d, pinf));
    HWY_ASSERT_VEC_EQ(d, nmax, detail::LargerSortValue(d, ninf));
    HWY_ASSERT_VEC_EQ(d, ninf, detail::SmallerSortValue(d, ninf));
  }
};
HWY_NOINLINE void TestAllFloatLargerSmaller() {
  ForFloatTypesDynamic(ForPartialVectors<TestFloatLargerSmaller>());
}

// Previously, LastValue was the largest normal float, so we injected that
// value into arrays containing only infinities. Ensure that does not happen.
struct TestFloatInf {
  template <typename T, class D>
  HWY_NOINLINE void operator()(T, D d) {
#if HWY_HAVE_FLOAT64
    if (hwy::IsSame<T, double>() && !hwy::VQSortHaveFloat64()) {
      return;
    }
#endif
#if HWY_HAVE_FLOAT16
    if (hwy::IsSame<T, float16_t>() && !hwy::VQSortHaveFloat16()) {
      return;
    }
#endif
    const size_t N = Lanes(d);
    const size_t num = N * 3;
    auto in = hwy::AllocateAligned<T>(num);
    HWY_ASSERT(in);
    Fill(d, GetLane(Inf(d)), num, in.get());
    VQSort(in.get(), num, SortAscending());
    for (size_t i = 0; i < num; i += N) {
      HWY_ASSERT(AllTrue(d, IsInf(LoadU(d, in.get() + i))));
    }
  }
};

HWY_NOINLINE void TestAllFloatInf() {
  // TODO(janwas): bfloat16_t not yet supported.
  ForFloatTypesDynamic(ForPartialVectors<TestFloatInf>());
}

template <class Traits>
static HWY_NOINLINE void TestMedian3() {
  using LaneType = typename Traits::LaneType;
  using D = CappedTag<LaneType, 1>;
  SharedTraits<Traits> st;
  const D d;
  using V = Vec<D>;
  for (uint32_t bits = 0; bits < 8; ++bits) {
    const V v0 = Set(d, LaneType{(bits & (1u << 0)) ? 1u : 0u});
    const V v1 = Set(d, LaneType{(bits & (1u << 1)) ? 1u : 0u});
    const V v2 = Set(d, LaneType{(bits & (1u << 2)) ? 1u : 0u});
    const LaneType m = GetLane(detail::MedianOf3(st, v0, v1, v2));
    // If at least half(rounded up) of bits are 1, so is the median.
    const size_t count = PopCount(bits);
    HWY_ASSERT_EQ((count >= 2) ? static_cast<LaneType>(1) : 0, m);
  }
}

HWY_NOINLINE void TestAllMedian() {
  TestMedian3<TraitsLane<OrderAscending<uint64_t> > >();
}

template <class Traits>
static HWY_NOINLINE void TestBaseCaseAscDesc() {
  using LaneType = typename Traits::LaneType;
  SharedTraits<Traits> st;
  const SortTag<LaneType> d;
  const size_t N = Lanes(d);
  constexpr size_t N1 = st.LanesPerKey();
  const size_t base_case_num = SortConstants::BaseCaseNumLanes(N);

  constexpr int kDebug = 0;
  auto aligned_lanes = hwy::AllocateAligned<LaneType>(N + base_case_num + N);
  auto buf = hwy::AllocateAligned<LaneType>(base_case_num + 2 * N);
  HWY_ASSERT(aligned_lanes && buf);

  std::vector<size_t> lengths;
  lengths.push_back(HWY_MAX(1, N1));
  lengths.push_back(3 * N1);
  if ((base_case_num / 8) % N1 == 0) lengths.push_back(base_case_num / 8);
  if ((base_case_num / 4) % N1 == 0) lengths.push_back(base_case_num / 4);
  lengths.push_back(base_case_num / 2);
  lengths.push_back(base_case_num / 2 + N1);
  lengths.push_back(base_case_num - N1);
  lengths.push_back(base_case_num);

  std::vector<size_t> misalignments;
  misalignments.push_back(0);
  misalignments.push_back(1);
  if (N >= 6) misalignments.push_back(N / 2 - 1);
  misalignments.push_back(N / 2);
  misalignments.push_back(N / 2 + 1);
  misalignments.push_back(HWY_MIN(2 * N / 3 + 3, size_t{N - 1}));

  for (bool asc : {false, true}) {
    for (size_t len : lengths) {
      for (size_t misalign : misalignments) {
        LaneType* HWY_RESTRICT lanes = aligned_lanes.get() + misalign;
        if (kDebug) {
          printf("============%s asc %d N1 %d len %d misalign %d\n",
                 st.KeyString(), asc, static_cast<int>(N1),
                 static_cast<int>(len), static_cast<int>(misalign));
        }

        for (size_t i = 0; i < misalign; ++i) {
          aligned_lanes[i] = hwy::LowestValue<LaneType>();
        }
        InputStats<LaneType> input_stats;
        for (size_t i = 0; i < len; ++i) {
          lanes[i] = asc ? static_cast<LaneType>(LaneType(i) + 1)
                         : static_cast<LaneType>(LaneType(len) - LaneType(i));
          input_stats.Notify(lanes[i]);
          if (kDebug >= 2) {
            printf("%3zu: %f\n", i, static_cast<double>(lanes[i]));
          }
        }
        for (size_t i = len; i < base_case_num + N; ++i) {
          lanes[i] = hwy::LowestValue<LaneType>();
        }

        detail::BaseCase(d, st, lanes, len, buf.get());

        if (kDebug >= 2) {
          printf("out>>>>>>\n");
          for (size_t i = 0; i < len; ++i) {
            printf("%3zu: %f\n", i, static_cast<double>(lanes[i]));
          }
        }

        SortOrderVerifier<Traits>()(Algo::kVQSort, input_stats, lanes, len / N1,
                                    len / N1);
        for (size_t i = 0; i < misalign; ++i) {
          if (aligned_lanes[i] != hwy::LowestValue<LaneType>())
            HWY_ABORT("Overrun misalign at %d\n", static_cast<int>(i));
        }
        for (size_t i = len; i < base_case_num + N; ++i) {
          if (lanes[i] != hwy::LowestValue<LaneType>())
            HWY_ABORT("Overrun right at %d\n", static_cast<int>(i));
        }
      }  // misalign
    }    // len
  }      // asc
}

template <class Traits>
static HWY_NOINLINE void TestBaseCase01() {
  using LaneType = typename Traits::LaneType;
  SharedTraits<Traits> st;
  const SortTag<LaneType> d;
  const size_t N = Lanes(d);
  constexpr size_t N1 = st.LanesPerKey();
  const size_t base_case_num = SortConstants::BaseCaseNumLanes(N);

  constexpr int kDebug = 0;
  auto lanes = hwy::AllocateAligned<LaneType>(base_case_num + N);
  auto buf = hwy::AllocateAligned<LaneType>(base_case_num + 2 * N);
  HWY_ASSERT(lanes && buf);

  std::vector<size_t> lengths;
  lengths.push_back(HWY_MAX(1, N1));
  lengths.push_back(3 * N1);
  if ((base_case_num / 8) % N1 == 0) lengths.push_back(base_case_num / 8);
  if ((base_case_num / 4) % N1 == 0) lengths.push_back(base_case_num / 4);
  lengths.push_back(base_case_num / 2);
  lengths.push_back(base_case_num / 2 + N1);
  lengths.push_back(base_case_num - N1);
  lengths.push_back(base_case_num);

  for (size_t len : lengths) {
    if (kDebug) {
      printf("============%s 01 N1 %d len %d\n", st.KeyString(),
             static_cast<int>(N1), static_cast<int>(len));
    }
    const uint64_t kMaxBits = AdjustedLog2Reps(HWY_MIN(len, size_t{14}));
    for (uint64_t bits = 0; bits < ((1ull << kMaxBits) - 1); ++bits) {
      InputStats<LaneType> input_stats;
      for (size_t i = 0; i < len; ++i) {
        lanes[i] = (i < 64 && (bits & (1ull << i))) ? 1 : 0;
        input_stats.Notify(lanes[i]);
        if (kDebug >= 2) {
          printf("%3zu: %f\n", i, static_cast<double>(lanes[i]));
        }
      }
      for (size_t i = len; i < base_case_num + N; ++i) {
        lanes[i] = hwy::LowestValue<LaneType>();
      }

      detail::BaseCase(d, st, lanes.get(), len, buf.get());

      if (kDebug >= 2) {
        printf("out>>>>>>\n");
        for (size_t i = 0; i < len; ++i) {
          printf("%3zu: %f\n", i, static_cast<double>(lanes[i]));
        }
      }

      SortOrderVerifier<Traits>()(Algo::kVQSort, input_stats, lanes.get(),
                                  len / N1, len / N1);
      for (size_t i = len; i < base_case_num + N; ++i) {
        if (lanes[i] != hwy::LowestValue<LaneType>())
          HWY_ABORT("Overrun right at %d\n", static_cast<int>(i));
      }
    }  // bits
  }    // len
}

template <class Traits>
static HWY_NOINLINE void TestBaseCase() {
  TestBaseCaseAscDesc<Traits>();
  TestBaseCase01<Traits>();
}

template <class Traits>
static HWY_NOINLINE void TestBaseCaseSignedZero() {
  using T = typename Traits::LaneType;
  const SortTag<T> d;
  const size_t num = SortConstants::BaseCaseNumLanes(Lanes(d));
  auto keys = hwy::AllocateAligned<T>(num);
  auto buf = hwy::AllocateAligned<T>(SortConstants::BufNum<T>(Lanes(d)));
  HWY_ASSERT(keys && buf);
  // Two keys exercise one compare-exchange. The full network also compares
  // lanes within the same vector; place the negative zero on either side.
  for (size_t len : {size_t{2}, num}) {
    for (size_t pos = 0; pos < len; ++pos) {
      for (size_t i = 0; i < len; ++i) keys[i] = i == pos ? -T{0} : T{0};
      detail::BaseCase(d, SharedTraits<Traits>(), keys.get(), len, buf.get());
      size_t count = 0;
      for (size_t i = 0; i < len; ++i) count += ScalarSignBit(keys[i]);
      HWY_ASSERT_EQ(size_t{1}, count);
    }
  }
}

HWY_NOINLINE void TestAllBaseCase() {
  // Workaround for stack overflow on MSVC debug.
#if defined(_MSC_VER)
  return;
#endif

  TestBaseCase<TraitsLane<OrderAscending<int32_t> > >();
  TestBaseCase<TraitsLane<OtherOrder<int64_t> > >();
  TestBaseCaseSignedZero<TraitsLane<OrderAscending<float>>>();
#if HWY_HAVE_FLOAT64
  TestBaseCaseSignedZero<TraitsLane<detail::OrderDescending<double>>>();
#endif
#if !HAVE_INTEL
  TestBaseCase<Traits128<OrderAscending128> >();
  TestBaseCase<Traits128<OrderDescending128> >();
#endif
}

template <class Traits>
static HWY_NOINLINE void VerifyPartition(
    Traits st, typename Traits::LaneType* HWY_RESTRICT lanes, size_t left,
    size_t border, size_t right, const size_t N1,
    const typename Traits::LaneType* pivot) {
  /* for (size_t i = left; i < right; ++i) {
     if (i == border) printf("--\n");
     printf("%4zu: %3d\n", i, lanes[i]);
   }*/

  HWY_ASSERT(left % N1 == 0);
  HWY_ASSERT(border % N1 == 0);
  HWY_ASSERT(right % N1 == 0);
  constexpr bool kAscending = Traits::Order::IsAscending();
  for (size_t i = left; i < border; i += N1) {
    if (st.Compare1(pivot, lanes + i)) {
      HWY_ABORT(
          "%s: asc %d left[%d] piv %.0f %.0f compares before %.0f %.0f "
          "border %d",
          st.KeyString(), kAscending, static_cast<int>(i),
          static_cast<double>(pivot[1]), static_cast<double>(pivot[0]),
          static_cast<double>(lanes[i + 1]), static_cast<double>(lanes[i + 0]),
          static_cast<int>(border));
    }
  }
  for (size_t i = border; i < right; i += N1) {
    if (!st.Compare1(pivot, lanes + i)) {
      HWY_ABORT(
          "%s: asc %d right[%d] piv %.0f %.0f compares after %.0f %.0f "
          "border %d",
          st.KeyString(), kAscending, static_cast<int>(i),
          static_cast<double>(pivot[1]), static_cast<double>(pivot[0]),
          static_cast<double>(lanes[i + 1]), static_cast<double>(lanes[i]),
          static_cast<int>(border));
    }
  }
}

template <class Traits>
static HWY_NOINLINE void TestPartition() {
  using LaneType = typename Traits::LaneType;
  // See HandleSpecialCases and HWY_ASSERT below.
  const CappedTag<LaneType, 64 / sizeof(LaneType)> d;
  SharedTraits<Traits> st;
  constexpr bool kAscending = Traits::Order::IsAscending();
  const size_t N = Lanes(d);
  constexpr int kDebug = 0;
  constexpr size_t N1 = st.LanesPerKey();
  const size_t base_case_num = SortConstants::BaseCaseNumLanes(N);
  HWY_ASSERT(2 * N <= base_case_num);  // See HandleSpecialCases

  // left + len + align
  const size_t total = 32 + (base_case_num + 4 * HWY_MAX(N, 4)) + 2 * N;
  auto aligned_lanes = hwy::AllocateAligned<LaneType>(total);
  HWY_ASSERT(aligned_lanes);
  HWY_ALIGN LaneType buf[SortConstants::BufBytes<LaneType>(HWY_MAX_BYTES) /
                         sizeof(LaneType)];

  for (bool in_asc : {false, true}) {
    for (int left_i : {0, 1, 7, 8, 30, 31}) {
      const size_t left = static_cast<size_t>(left_i) & ~(N1 - 1);
      for (size_t ofs :
           {N, N + 3, 2 * N, 2 * N + 2, 2 * N + 3, 3 * N - 1, 4 * N - 2}) {
        const size_t len = (base_case_num + ofs) & ~(N1 - 1);
        for (LaneType pivot1 : {LaneType(0), LaneType(len / 3),
                                LaneType(2 * len / 3), LaneType(len)}) {
          const LaneType pivot2[2] = {pivot1, 0};
          const auto pivot = st.SetKey(d, pivot2);
          for (size_t misalign = 0; misalign < N; misalign += N1) {
            LaneType* HWY_RESTRICT lanes = aligned_lanes.get() + misalign;
            const size_t right = left + len;
            if (kDebug) {
              printf(
                  "=========%s asc %d left %d len %d right %d piv %.0f %.0f\n",
                  st.KeyString(), kAscending, static_cast<int>(left),
                  static_cast<int>(len), static_cast<int>(right),
                  static_cast<double>(pivot2[1]),
                  static_cast<double>(pivot2[0]));
            }

            for (size_t i = 0; i < misalign; ++i) {
              aligned_lanes[i] = hwy::LowestValue<LaneType>();
            }
            for (size_t i = 0; i < left; ++i) {
              lanes[i] = hwy::LowestValue<LaneType>();
            }
            std::unordered_map<LaneType, int> counts;
            for (size_t i = left; i < right; ++i) {
              lanes[i] = static_cast<LaneType>(
                  in_asc ? LaneType(i + 1) - static_cast<LaneType>(left)
                         : static_cast<LaneType>(right) - LaneType(i));
              ++counts[lanes[i]];
              if (kDebug >= 2) {
                printf("%3zu: %f\n", i, static_cast<double>(lanes[i]));
              }
            }
            for (size_t i = right; i < total - misalign; ++i) {
              lanes[i] = hwy::LowestValue<LaneType>();
            }

            size_t border = left + detail::Partition(d, st, lanes + left,
                                                     right - left, pivot, buf);

            if (kDebug >= 2) {
              printf("out>>>>>>\n");
              for (size_t i = left; i < right; ++i) {
                printf("%3zu: %f\n", i, static_cast<double>(lanes[i]));
              }
              for (size_t i = right; i < total - misalign; ++i) {
                printf("%3zu: sentinel %f\n", i, static_cast<double>(lanes[i]));
              }
            }
            for (size_t i = left; i < right; ++i) {
              --counts[lanes[i]];
            }
            for (auto kv : counts) {
              if (kv.second != 0) {
                PrintValue(kv.first);
                HWY_ABORT("Incorrect count %d\n", kv.second);
              }
            }
            VerifyPartition(st, lanes, left, border, right, N1, pivot2);
            for (size_t i = 0; i < misalign; ++i) {
              if (aligned_lanes[i] != hwy::LowestValue<LaneType>())
                HWY_ABORT("Overrun misalign at %d\n", static_cast<int>(i));
            }
            for (size_t i = 0; i < left; ++i) {
              if (lanes[i] != hwy::LowestValue<LaneType>())
                HWY_ABORT("Overrun left at %d\n", static_cast<int>(i));
            }
            for (size_t i = right; i < total - misalign; ++i) {
              if (lanes[i] != hwy::LowestValue<LaneType>())
                HWY_ABORT("Overrun right at %d\n", static_cast<int>(i));
            }
          }  // misalign
        }    // pivot
      }      // len
    }        // left
  }          // asc
}

#undef HWY_BROKEN_U128
#if HWY_COMPILER_GCC_ACTUAL && HWY_COMPILER_GCC_ACTUAL < 1400 && \
    HWY_TARGET == HWY_RVV
#define HWY_BROKEN_U128 1
#else
#define HWY_BROKEN_U128 0
#endif

HWY_NOINLINE void TestSignedZeroPartition() {
  const CappedTag<float, 16> d;
  const SharedTraits<TraitsLane<OrderAscending<float>>> st;
  HWY_ALIGN float buf[16] = {};
  for (bool from_right : {false, true}) {
    for (size_t num : {size_t{128}, size_t{129}}) {
      float keys[129] = {};
      keys[num / 2] = 1.0f;
      // Encounter -0 at the end of the scan, in a full or partial vector.
      keys[from_right ? 0 : num - 1] = -0.0f;
      auto third = Zero(d);
      if (from_right) {
        detail::MaybePartitionTwoValueR(d, st, keys, num, Zero(d), Set(d, 1.0f),
                                        third, buf);
      } else {
        detail::MaybePartitionTwoValue(d, st, keys, num, Zero(d), Set(d, 1.0f),
                                       third, buf);
      }
      size_t negative_zeros = 0;
      for (size_t i = 0; i < num; ++i) {
        negative_zeros += BitCastScalar<uint32_t>(keys[i]) ==
                          BitCastScalar<uint32_t>(-0.0f);
      }
      HWY_ASSERT_EQ(size_t{1}, negative_zeros);
    }
  }
}

HWY_NOINLINE void TestAllPartition() {
  TestPartition<TraitsLane<OtherOrder<int32_t> > >();

#if !HAVE_INTEL && !HWY_BROKEN_U128
  TestPartition<Traits128<OrderAscending128> >();
#endif

#if !HWY_IS_DEBUG_BUILD
  TestPartition<TraitsLane<OrderAscending<int16_t> > >();
  TestPartition<TraitsLane<OrderAscending<int64_t> > >();
  TestPartition<TraitsLane<OtherOrder<float> > >();
  // OK to check current target, not using dynamic dispatch here.
#if HWY_HAVE_FLOAT64
  TestPartition<TraitsLane<OtherOrder<double> > >();
#endif
#if !HAVE_INTEL && !HWY_BROKEN_U128
  TestPartition<Traits128<OrderDescending128> >();
#endif
#endif
}

// (used for sample selection for choosing a pivot)
template <typename TU>
static HWY_NOINLINE void TestRandomGenerator() {
  static_assert(!hwy::IsSigned<TU>(), "");
  SortTag<TU> du;
  const size_t N = Lanes(du);

  uint64_t* state = GetGeneratorState();

  // Ensure lower and upper 32 bits are uniformly distributed.
  uint64_t sum_lo = 0, sum_hi = 0;
  for (size_t i = 0; i < 1000; ++i) {
    const uint64_t bits = RandomBits(state);
    sum_lo += bits & 0xFFFFFFFF;
    sum_hi += bits >> 32;
  }
  {
    const double expected = 1000 * (1ULL << 31);
    HWY_ASSERT(0.9 * expected <= static_cast<double>(sum_lo) &&
               static_cast<double>(sum_lo) <= 1.1 * expected);
    HWY_ASSERT(0.9 * expected <= static_cast<double>(sum_hi) &&
               static_cast<double>(sum_hi) <= 1.1 * expected);
  }

  const size_t lanes_per_block = HWY_MAX(64 / sizeof(TU), N);  // power of two

  for (uint32_t num_blocks = 2; num_blocks < 100000;
       num_blocks = 3 * num_blocks / 2) {
    // Generate some numbers and ensure all are in range
    uint64_t sum = 0;
    constexpr size_t kReps = 10000;
    for (size_t rep = 0; rep < kReps; ++rep) {
      const uint32_t bits = RandomBits(state) & 0xFFFFFFFF;
      const size_t index = detail::RandomChunkIndex(num_blocks, bits);
      HWY_ASSERT(((index + 1) * lanes_per_block) <=
                 num_blocks * lanes_per_block);

      sum += index;
    }

    // Also ensure the mean is near the middle of the range
    const double expected = (num_blocks - 1) / 2.0;
    const double actual = static_cast<double>(sum) / kReps;
    HWY_ASSERT(0.9 * expected <= actual && actual <= 1.1 * expected);
  }
}

HWY_NOINLINE void TestAllGenerator() {
  TestRandomGenerator<uint32_t>();
  TestRandomGenerator<uint64_t>();
}

template <class Traits>
static HWY_NOINLINE void TestSmallPivotForTraits() {
  using LaneType = typename Traits::LaneType;
  const CappedTag<LaneType, 64 / sizeof(LaneType)> d;
  SharedTraits<Traits> st;
  const size_t N = Lanes(d);
  constexpr size_t kLPK = st.LanesPerKey();
  const size_t base_case_num = SortConstants::BaseCaseNumLanes(N);
  const size_t max_len = 8 * base_case_num + N + kLPK;

  auto aligned_keys = hwy::AllocateAligned<LaneType>(max_len);
  HWY_ASSERT(aligned_keys);
  HWY_ALIGN LaneType
      buf[SortConstants::BufBytes<LaneType>(HWY_MAX_BYTES) / sizeof(LaneType)];

  const size_t lengths[] = {base_case_num + kLPK, base_case_num + N,
                            2 * base_case_num,    4 * base_case_num,
                            8 * base_case_num,    8 * base_case_num + kLPK};
  for (size_t raw_len : lengths) {
    const size_t len = raw_len & ~(kLPK - 1);
    if (len <= base_case_num || len > max_len) continue;
    const size_t nkeys = len / kLPK;
    for (int pattern = 0; pattern < 6; ++pattern) {
      LaneType* keys = aligned_keys.get();
      for (size_t k = 0; k < nkeys; ++k) {
        size_t val = 0;
        if (pattern == 0) {
          val = 7;
        } else if (pattern == 1) {
          val = (k & 1) ? 10 : 3;
        } else if (pattern == 2) {
          val = k + 1;
        } else if (pattern == 3) {
          val = nkeys - k;
        } else if (pattern == 4) {
          val = (k < nkeys - 1 - k ? k : nkeys - 1 - k) + 1;
        } else {
          val = ((k * 37 + 13) % 19) + 1;
        }
        if constexpr (kLPK == 1) {
          if constexpr (Traits::IsKV()) {
            keys[k] = static_cast<LaneType>((static_cast<uint64_t>(val) << 32) |
                                            static_cast<uint64_t>(k));
          } else {
            keys[k] = static_cast<LaneType>(val);
          }
        } else {
          keys[2 * k] = static_cast<LaneType>(Traits::IsKV() ? k : val);
          keys[2 * k + 1] = static_cast<LaneType>(val);
        }
      }

      Vec<decltype(d)> pivot = Zero(d);
      const bool ok = detail::TrySmallPivot(d, st, keys, len, buf, pivot);
      if (pattern == 0) {
        HWY_ASSERT(!ok);
      } else if (pattern == 2 || pattern == 3 || pattern == 4) {
        HWY_ASSERT(ok);
      }
      if (ok) {
        const size_t bound = detail::Partition(d, st, keys, len, pivot, buf);
        HWY_ASSERT(bound >= kLPK && bound <= len - kLPK);
        HWY_ASSERT_EQ(size_t{0}, bound % kLPK);
        HWY_ALIGN LaneType pivot_lanes[HWY_MAX_BYTES / sizeof(LaneType)];
        Store(pivot, d, pivot_lanes);
        for (size_t i = 0; i < bound; i += kLPK) {
          HWY_ASSERT(!st.Compare1(pivot_lanes, keys + i));
        }
        for (size_t i = bound; i < len; i += kLPK) {
          HWY_ASSERT(st.Compare1(pivot_lanes, keys + i));
        }
      }

      // Also verify full Sort output on this pattern and length.
      VQSort(HWY_RCAST_ALIGNED(typename Traits::KeyType*, keys), nkeys,
             typename Traits::Order());
      for (size_t i = kLPK; i < len; i += kLPK) {
        HWY_ASSERT(!st.Compare1(keys + i, keys + i - kLPK));
      }
    }
  }
}

HWY_NOINLINE void TestAllSmallPivot() {
  TestSmallPivotForTraits<TraitsLane<OrderAscending<int16_t>>>();
  TestSmallPivotForTraits<TraitsLane<OrderAscending<int32_t>>>();
  TestSmallPivotForTraits<TraitsLane<detail::OrderDescending<int32_t>>>();
  TestSmallPivotForTraits<TraitsLane<OrderAscending<int64_t>>>();
  TestSmallPivotForTraits<TraitsLane<detail::OrderDescending<int64_t>>>();
  TestSmallPivotForTraits<TraitsLane<OrderAscending<uint64_t>>>();
  TestSmallPivotForTraits<TraitsLane<detail::OrderDescending<uint64_t>>>();
  TestSmallPivotForTraits<TraitsLane<OrderAscending<float>>>();
  TestSmallPivotForTraits<TraitsLane<detail::OrderDescending<float>>>();
  TestSmallPivotForTraits<TraitsLane<detail::OrderAscendingKV64>>();
  TestSmallPivotForTraits<TraitsLane<detail::OrderDescendingKV64>>();
#if HWY_HAVE_FLOAT64
  TestSmallPivotForTraits<TraitsLane<OrderAscending<double>>>();
  TestSmallPivotForTraits<TraitsLane<detail::OrderDescending<double>>>();
#endif
#if !HAVE_INTEL && !HWY_BROKEN_U128
  TestSmallPivotForTraits<Traits128<OrderAscending128>>();
  TestSmallPivotForTraits<Traits128<OrderDescending128>>();
  TestSmallPivotForTraits<Traits128<detail::OrderAscendingKV128>>();
  TestSmallPivotForTraits<Traits128<detail::OrderDescendingKV128>>();
#endif

  // Signed-zero float edge case: all -0.0f / +0.0f must fall back cleanly.
  {
    const CappedTag<float, 64 / sizeof(float)> df;
    SharedTraits<TraitsLane<OrderAscending<float>>> stf;
    const size_t len = SortConstants::BaseCaseNumLanes(Lanes(df)) + Lanes(df);
    auto keys = hwy::AllocateAligned<float>(len);
    HWY_ASSERT(keys);
    HWY_ALIGN float
        buf[SortConstants::BufBytes<float>(HWY_MAX_BYTES) / sizeof(float)];
    for (size_t i = 0; i < len; ++i) keys[i] = (i & 1) ? -0.0f : 0.0f;
    Vec<decltype(df)> pivot = Zero(df);
    HWY_ASSERT(!detail::TrySmallPivot(df, stf, keys.get(), len, buf, pivot));
    for (size_t i = len / 2; i < len; ++i) keys[i] = 1.0f;
    HWY_ASSERT(detail::TrySmallPivot(df, stf, keys.get(), len, buf, pivot));
    const size_t bound =
        detail::Partition(df, stf, keys.get(), len, pivot, buf);
    HWY_ASSERT(bound > 0 && bound < len);
  }
}

template <class Traits>
static HWY_NOINLINE void TestPartitionGuardsForTraits() {
  using LaneType = typename Traits::LaneType;
  // Cap to 512 bits for >512-bit RVV safety (matching TestPartition).
  const CappedTag<LaneType, 64 / sizeof(LaneType)> d;
  const SharedTraits<Traits> st;
  const size_t N = Lanes(d);
  constexpr size_t N1 = st.LanesPerKey();
  constexpr bool kIs128 = Traits::Is128();
  constexpr bool kIsKV64 = Traits::IsKV() && !kIs128;
  constexpr size_t kGuard = 16;

  LaneType kCanary;
  if constexpr (kIs128 || kIsKV64) {
    kCanary = static_cast<LaneType>((uint64_t{0x3C3C} << 32) | 0x3C3Cu);
  } else {
    kCanary = static_cast<LaneType>(0x3C3C);
  }

  const size_t buf_n = SortConstants::BufNum<LaneType>(N);
  auto buf = hwy::AllocateAligned<LaneType>(buf_n + 2 * kGuard);
  HWY_ASSERT(buf);
  uint64_t rng = 2026;

  auto make_key = [](int64_t key_val, uint64_t payload, LaneType* out) {
    if constexpr (kIs128) {
      out[0] = static_cast<LaneType>(payload);
      out[1] = static_cast<LaneType>(key_val);
    } else if constexpr (kIsKV64) {
      out[0] = static_cast<LaneType>((static_cast<uint64_t>(key_val) << 32) |
                                     (payload & 0xFFFFFFFFULL));
      out[1] = 0;
    } else {
      (void)payload;
      out[0] = static_cast<LaneType>(key_val);
      out[1] = 0;
    }
  };

  std::vector<size_t> sizes;
#if HWY_IS_DEBUG_BUILD
  for (size_t n = 2 * N + N1; n <= 3 * N + 3; n += N1) sizes.push_back(n);
  for (size_t n = 9 * N; n <= 11 * N + 3; n += N1) sizes.push_back(n);
  // Also cover num >= 13 * N so -c dbg executes the hoisted load_ptr
  // while (readL != readR) loop with HWY_DASSERTs enabled.
  sizes.push_back(13 * N);
  sizes.push_back(13 * N + N1);
  sizes.push_back(14 * N + (N1 == 1 ? size_t{3} : N1));
  sizes.push_back(17 * N + N1);
#else
  for (size_t n = 2 * N + N1; n <= 20 * N + 5; n += N1) sizes.push_back(n);
#endif

  // Test positive pivots (exercises LoadN zero-padded tail masking in
  // OrderDescending) and, for signed/float types, negative pivots (exercises
  // LoadN zero-padded tail masking in OrderAscending).
  const int num_shifts = hwy::IsSigned<LaneType>() ? 2 : 1;
  for (int shift_idx = 0; shift_idx < num_shifts; ++shift_idx) {
    const int64_t shift = (shift_idx == 0) ? 0 : -100;
    LaneType piv_key[2] = {0, 0};
    make_key(50 + shift, 5, piv_key);
    const auto pivot = st.SetKey(d, piv_key);

    for (size_t n : sizes) {
      for (int mode = 0; mode < 4; ++mode) {
        std::vector<LaneType> raw(n + 2 * kGuard, kCanary);
        std::vector<LaneType> orig(n);
        for (size_t i = 0; i < n; i += N1) {
          int64_t key_val;
          if (mode == 0) {
            rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
            key_val = static_cast<int64_t>((rng >> 32) % 100) + shift;
          } else if (mode == 1) {
            key_val = 10 + shift;  // all <= pivot (asc) / > pivot (desc)
          } else if (mode == 2) {
            key_val = 90 + shift;  // all > pivot (asc) / <= pivot (desc)
          } else {
            key_val = (((i / N1) & 1) ? 10 : 90) + shift;  // alternating
          }
          LaneType elem[2] = {0, 0};
          make_key(key_val, static_cast<uint64_t>(i + 1), elem);
          for (size_t lane = 0; lane < N1; ++lane) {
            orig[i + lane] = elem[lane];
            raw[kGuard + i + lane] = elem[lane];
          }
        }
        for (size_t i = buf_n; i < buf_n + 2 * kGuard; ++i) buf[i] = kCanary;
        const size_t border =
            detail::Partition(d, st, raw.data() + kGuard, n, pivot, buf.get());
        HWY_ASSERT(border <= n);
        for (size_t i = 0; i < kGuard; ++i) {
          HWY_ASSERT_EQ(kCanary, raw[i]);
          HWY_ASSERT_EQ(kCanary, raw[kGuard + n + i]);
        }
        for (size_t i = buf_n; i < buf_n + 2 * kGuard; ++i) {
          HWY_ASSERT_EQ(kCanary, buf[i]);
        }
        VerifyPartition(st, raw.data() + kGuard, 0, border, n, N1, piv_key);
        if constexpr (kIs128) {
          std::vector<std::pair<LaneType, LaneType>> orig_pairs;
          std::vector<std::pair<LaneType, LaneType>> out_pairs;
          orig_pairs.reserve(n / 2);
          out_pairs.reserve(n / 2);
          for (size_t i = 0; i < n; i += 2) {
            orig_pairs.emplace_back(orig[i], orig[i + 1]);
            out_pairs.emplace_back(raw[kGuard + i], raw[kGuard + i + 1]);
          }
          std::sort(orig_pairs.begin(), orig_pairs.end());
          std::sort(out_pairs.begin(), out_pairs.end());
          HWY_ASSERT(orig_pairs == out_pairs);
        } else {
          std::vector<LaneType> out(raw.data() + kGuard,
                                    raw.data() + kGuard + n);
          std::sort(orig.begin(), orig.end());
          std::sort(out.begin(), out.end());
          HWY_ASSERT(orig == out);
        }
      }
    }
  }
}

HWY_NOINLINE void TestAllPartitionGuards() {
  TestPartitionGuardsForTraits<TraitsLane<OrderAscending<uint16_t>>>();
  TestPartitionGuardsForTraits<TraitsLane<detail::OrderDescending<uint16_t>>>();
  TestPartitionGuardsForTraits<TraitsLane<OrderAscending<int32_t>>>();
  TestPartitionGuardsForTraits<TraitsLane<detail::OrderDescending<int32_t>>>();
  TestPartitionGuardsForTraits<TraitsLane<OrderAscending<int64_t>>>();
  TestPartitionGuardsForTraits<TraitsLane<detail::OrderDescending<int64_t>>>();
  TestPartitionGuardsForTraits<TraitsLane<OrderAscending<uint64_t>>>();
  TestPartitionGuardsForTraits<TraitsLane<detail::OrderDescending<uint64_t>>>();
  TestPartitionGuardsForTraits<TraitsLane<OrderAscending<float>>>();
  TestPartitionGuardsForTraits<TraitsLane<detail::OrderDescending<float>>>();
  TestPartitionGuardsForTraits<TraitsLane<detail::OrderAscendingKV64>>();
  TestPartitionGuardsForTraits<TraitsLane<detail::OrderDescendingKV64>>();
#if HWY_HAVE_FLOAT64
  TestPartitionGuardsForTraits<TraitsLane<OrderAscending<double>>>();
  TestPartitionGuardsForTraits<TraitsLane<detail::OrderDescending<double>>>();
#endif
#if !HAVE_INTEL && !HWY_BROKEN_U128
  TestPartitionGuardsForTraits<Traits128<OrderAscending128>>();
  TestPartitionGuardsForTraits<Traits128<OrderDescending128>>();
  TestPartitionGuardsForTraits<Traits128<detail::OrderAscendingKV128>>();
  TestPartitionGuardsForTraits<Traits128<detail::OrderDescendingKV128>>();
#endif
}

template <typename T>
bool IsNegZeroScalar(T x) {
  using U = MakeUnsigned<T>;
  return BitCastScalar<U>(x) == BitCastScalar<U>(static_cast<T>(-0.0));
}

template <typename T>
bool IsPosZeroScalar(T x) {
  using U = MakeUnsigned<T>;
  return BitCastScalar<U>(x) == BitCastScalar<U>(static_cast<T>(+0.0));
}

template <class Order>
static HWY_NOINLINE void TestSignedZeroNetworkFor() {
  using T = typename Order::LaneType;
  const CappedTag<T, 64 / sizeof(T)> d;
  const SharedTraits<TraitsLane<Order>> st;
  const size_t N = Lanes(d);

  auto in = hwy::AllocateAligned<T>(N);
  auto out_a = hwy::AllocateAligned<T>(N);
  auto out_b = hwy::AllocateAligned<T>(N);
  HWY_ASSERT(in && out_a && out_b);

  const T vals[] = {T(+0.0), T(-0.0), T(+1.0), T(-1.0)};
  for (T x : vals) {
    for (T y : vals) {
      auto a = Set(d, x);
      auto b = Set(d, y);
      st.template Sort2<detail::PairLayout::kIndependent>(d, a, b);
      StoreU(a, d, out_a.get());
      StoreU(b, d, out_b.get());
      for (size_t i = 0; i < N; ++i) {
        HWY_ASSERT(!st.Compare1(&out_b[i], &out_a[i]));
        HWY_ASSERT((out_a[i] == x && out_b[i] == y) ||
                   (out_a[i] == y && out_b[i] == x));
        const size_t in_nz =
            size_t{IsNegZeroScalar(x)} + size_t{IsNegZeroScalar(y)};
        const size_t in_pz =
            size_t{IsPosZeroScalar(x)} + size_t{IsPosZeroScalar(y)};
        const size_t out_nz = size_t{IsNegZeroScalar(out_a[i])} +
                              size_t{IsNegZeroScalar(out_b[i])};
        const size_t out_pz = size_t{IsPosZeroScalar(out_a[i])} +
                              size_t{IsPosZeroScalar(out_b[i])};
        HWY_ASSERT_EQ(in_nz, out_nz);
        HWY_ASSERT_EQ(in_pz, out_pz);
      }
    }
  }

  if (N >= 2) {
    for (T x : vals) {
      for (T y : vals) {
        for (size_t i = 0; i < N; i += 2) {
          in[i] = x;
          in[i + 1] = y;
        }
        StoreU(st.SortPairsDistance1(d, LoadU(d, in.get())), d, out_a.get());
        const size_t in_nz =
            size_t{IsNegZeroScalar(x)} + size_t{IsNegZeroScalar(y)};
        const size_t in_pz =
            size_t{IsPosZeroScalar(x)} + size_t{IsPosZeroScalar(y)};
        for (size_t i = 0; i < N; i += 2) {
          HWY_ASSERT(!st.Compare1(&out_a[i + 1], &out_a[i]));
          HWY_ASSERT((out_a[i] == x && out_a[i + 1] == y) ||
                     (out_a[i] == y && out_a[i + 1] == x));
          const size_t out_nz = size_t{IsNegZeroScalar(out_a[i])} +
                                size_t{IsNegZeroScalar(out_a[i + 1])};
          const size_t out_pz = size_t{IsPosZeroScalar(out_a[i])} +
                                size_t{IsPosZeroScalar(out_a[i + 1])};
          HWY_ASSERT_EQ(in_nz, out_nz);
          HWY_ASSERT_EQ(in_pz, out_pz);
        }
      }
    }

    const size_t num_masks = size_t{1} << HWY_MIN(N, size_t{8});
    for (size_t mask = 0; mask < num_masks; ++mask) {
      size_t in_nz = 0;
      size_t in_pz = 0;
      for (size_t i = 0; i < N; ++i) {
        in[i] = ((mask >> (i & 7)) & 1) ? T(-0.0) : T(+0.0);
        in_nz += size_t{IsNegZeroScalar(in[i])};
        in_pz += size_t{IsPosZeroScalar(in[i])};
      }
      StoreU(st.SortPairsDistance1(d, LoadU(d, in.get())), d, out_a.get());
      size_t out_nz = 0;
      size_t out_pz = 0;
      for (size_t i = 0; i < N; ++i) {
        out_nz += size_t{IsNegZeroScalar(out_a[i])};
        out_pz += size_t{IsPosZeroScalar(out_a[i])};
      }
      HWY_ASSERT_EQ(in_nz, out_nz);
      HWY_ASSERT_EQ(in_pz, out_pz);
    }
  }

  if (N >= 4) {
    const size_t num_masks = size_t{1} << HWY_MIN(N, size_t{8});
    for (size_t mask = 0; mask < num_masks; ++mask) {
      size_t in_nz = 0;
      size_t in_pz = 0;
      for (size_t i = 0; i < N; ++i) {
        in[i] = ((mask >> (i & 7)) & 1) ? T(-0.0) : T(+0.0);
        in_nz += size_t{IsNegZeroScalar(in[i])};
        in_pz += size_t{IsPosZeroScalar(in[i])};
      }
      StoreU(st.SortPairsReverse4(d, LoadU(d, in.get())), d, out_a.get());
      size_t out_nz = 0;
      size_t out_pz = 0;
      for (size_t i = 0; i < N; ++i) {
        out_nz += size_t{IsNegZeroScalar(out_a[i])};
        out_pz += size_t{IsPosZeroScalar(out_a[i])};
      }
      HWY_ASSERT_EQ(in_nz, out_nz);
      HWY_ASSERT_EQ(in_pz, out_pz);
    }
  }

  const size_t max_base =
      HWY_MIN(SortConstants::BaseCaseNumLanes(N), size_t{140});
  auto buf = hwy::AllocateAligned<T>(SortConstants::BufNum<T>(N) + N);
  HWY_ASSERT(buf);
  uint64_t rng = 42;
  for (size_t n = 2; n <= max_base; ++n) {
    auto arr = hwy::AllocateAligned<T>(n);
    HWY_ASSERT(arr);
    size_t in_nz = 0;
    size_t in_pz = 0;
    for (size_t i = 0; i < n; ++i) {
      rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
      const uint64_t r = (rng >> 32) & 3;
      arr[i] = (r == 0)   ? T(-0.0)
               : (r == 1) ? T(+0.0)
               : (r == 2) ? T(-1.0)
                          : T(1.0);
      in_nz += size_t{IsNegZeroScalar(arr[i])};
      in_pz += size_t{IsPosZeroScalar(arr[i])};
    }
    detail::BaseCase(d, st, arr.get(), n, buf.get());
    size_t out_nz = 0;
    size_t out_pz = 0;
    for (size_t i = 0; i < n; ++i) {
      out_nz += size_t{IsNegZeroScalar(arr[i])};
      out_pz += size_t{IsPosZeroScalar(arr[i])};
      if (i > 0) HWY_ASSERT(!st.Compare1(&arr[i], &arr[i - 1]));
    }
    HWY_ASSERT_EQ(in_nz, out_nz);
    HWY_ASSERT_EQ(in_pz, out_pz);
  }
}

HWY_NOINLINE void TestAllSignedZeroNetwork() {
  // Workaround for stack overflow on MSVC debug.
#if defined(_MSC_VER)
  return;
#endif

  TestSignedZeroNetworkFor<OrderAscending<float>>();
  TestSignedZeroNetworkFor<detail::OrderDescending<float>>();
#if HWY_HAVE_FLOAT64
  TestSignedZeroNetworkFor<OrderAscending<double>>();
  TestSignedZeroNetworkFor<detail::OrderDescending<double>>();
#endif
}

template <class Order>
static HWY_NOINLINE void TestU64SignBoundaryFor() {
  const CappedTag<uint64_t, 64 / sizeof(uint64_t)> d;
  const CappedTag<uint64_t, 1> d1;
  const SharedTraits<TraitsLane<Order>> st;
  const size_t N = Lanes(d);
  constexpr uint64_t kVals[] = {0ULL,
                                1ULL,
                                2ULL,
                                (1ULL << 63) - 2,
                                (1ULL << 63) - 1,
                                (1ULL << 63),
                                (1ULL << 63) + 1,
                                UINT64_MAX - 1,
                                UINT64_MAX};
  constexpr size_t kNumVals = sizeof(kVals) / sizeof(kVals[0]);
  auto in_a = hwy::AllocateAligned<uint64_t>(N);
  auto in_b = hwy::AllocateAligned<uint64_t>(N);
  auto in_c = hwy::AllocateAligned<uint64_t>(N);
  auto out = hwy::AllocateAligned<uint64_t>(N);
  HWY_ASSERT(in_a && in_b && in_c && out);
  for (uint64_t a : kVals) {
    for (uint64_t b : kVals) {
      for (uint64_t c : kVals) {
        uint64_t tmp[3] = {a, b, c};
        std::sort(tmp, tmp + 3);
        StoreU(detail::MedianOf3(st, Set(d, a), Set(d, b), Set(d, c)), d,
               out.get());
        for (size_t i = 0; i < N; ++i) HWY_ASSERT_EQ(tmp[1], out[i]);
        uint64_t out1 = 0;
        StoreU(detail::MedianOf3(st, Set(d1, a), Set(d1, b), Set(d1, c)), d1,
               &out1);
        HWY_ASSERT_EQ(tmp[1], out1);
      }
    }
  }

  // Exercise varied per-lane boundary triples across all N lanes.
  uint64_t med_rng = 314159;
  for (size_t iter = 0; iter < 128; ++iter) {
    for (size_t i = 0; i < N; ++i) {
      med_rng = med_rng * 6364136223846793005ULL + 1442695040888963407ULL;
      in_a[i] = kVals[(med_rng >> 32) % kNumVals];
      med_rng = med_rng * 6364136223846793005ULL + 1442695040888963407ULL;
      in_b[i] = kVals[(med_rng >> 32) % kNumVals];
      med_rng = med_rng * 6364136223846793005ULL + 1442695040888963407ULL;
      in_c[i] = kVals[(med_rng >> 32) % kNumVals];
    }
    StoreU(detail::MedianOf3(st, LoadU(d, in_a.get()), LoadU(d, in_b.get()),
                             LoadU(d, in_c.get())),
           d, out.get());
    for (size_t i = 0; i < N; ++i) {
      uint64_t tmp[3] = {in_a[i], in_b[i], in_c[i]};
      std::sort(tmp, tmp + 3);
      HWY_ASSERT_EQ(tmp[1], out[i]);
    }
  }

  auto buf =
      hwy::AllocateAligned<uint64_t>(SortConstants::BufNum<uint64_t>(N) + N);
  HWY_ASSERT(buf);
  uint64_t rng = 777;
  for (size_t n = 2; n <= SortConstants::BaseCaseNumLanes(N); ++n) {
    std::vector<uint64_t> orig(n);
    auto arr = hwy::AllocateAligned<uint64_t>(n);
    HWY_ASSERT(arr);
    for (size_t i = 0; i < n; ++i) {
      rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
      orig[i] = kVals[(rng >> 32) % kNumVals];
      arr[i] = orig[i];
    }
    detail::BaseCase(d, st, arr.get(), n, buf.get());
    std::sort(orig.begin(), orig.end());
    if (!Order::Order::IsAscending()) std::reverse(orig.begin(), orig.end());
    for (size_t i = 0; i < n; ++i) HWY_ASSERT_EQ(orig[i], arr[i]);
  }
}

template <class Order>
static HWY_NOINLINE void TestKV64SignBoundaryFor() {
  const CappedTag<uint64_t, 64 / sizeof(uint64_t)> d;
  const SharedTraits<TraitsLane<Order>> st;
  const size_t N = Lanes(d);
  // Upper 32-bit sign-boundary keys (0x7FFFFFFF / 0x80000000) with equal-key
  // ties carrying distinct lower 32-bit payloads.
  constexpr uint64_t kVals[] = {
      (0x00000000ULL << 32) | 0x00000001ULL,
      (0x00000000ULL << 32) | 0xFFFFFFFFULL,
      (0x7FFFFFFEULL << 32) | 0x12345678ULL,
      (0x7FFFFFFFULL << 32) | 0x00000000ULL,
      (0x7FFFFFFFULL << 32) | 0x7FFFFFFFULL,
      (0x7FFFFFFFULL << 32) | 0xAAAAAAAAULL,
      (0x80000000ULL << 32) | 0x00000000ULL,
      (0x80000000ULL << 32) | 0x12345678ULL,
      (0x80000000ULL << 32) | 0xFFFFFFFFULL,
      (0x80000001ULL << 32) | 0x80000000ULL,
      (0xFFFFFFFFULL << 32) | 0x00000000ULL,
      (0xFFFFFFFFULL << 32) | 0xDEADBEEFULL,
  };
  constexpr size_t kNumVals = sizeof(kVals) / sizeof(kVals[0]);

  auto buf =
      hwy::AllocateAligned<uint64_t>(SortConstants::BufNum<uint64_t>(N) + N);
  HWY_ASSERT(buf);
  uint64_t rng = 888;
  for (size_t n = 2; n <= SortConstants::BaseCaseNumLanes(N); ++n) {
    std::vector<uint64_t> orig(n);
    auto arr = hwy::AllocateAligned<uint64_t>(n);
    HWY_ASSERT(arr);
    for (size_t i = 0; i < n; ++i) {
      rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
      orig[i] = kVals[(rng >> 32) % kNumVals];
      arr[i] = orig[i];
    }
    detail::BaseCase(d, st, arr.get(), n, buf.get());
    for (size_t i = 1; i < n; ++i) {
      HWY_ASSERT(!st.Compare1(&arr[i], &arr[i - 1]));
    }
    std::vector<uint64_t> out(arr.get(), arr.get() + n);
    std::sort(orig.begin(), orig.end());
    std::sort(out.begin(), out.end());
    HWY_ASSERT(orig == out);
  }
}

HWY_NOINLINE void TestAllU64SignBoundary() {
  // Workaround for stack overflow on MSVC debug.
#if defined(_MSC_VER)
  return;
#endif

  TestU64SignBoundaryFor<OrderAscending<uint64_t>>();
  TestU64SignBoundaryFor<detail::OrderDescending<uint64_t>>();
  TestKV64SignBoundaryFor<detail::OrderAscendingKV64>();
  TestKV64SignBoundaryFor<detail::OrderDescendingKV64>();
}

template <typename T>
static HWY_NOINLINE void TestBaseCaseGuardsFor() {
  const CappedTag<T, 64 / sizeof(T)> d;
  const SharedTraits<TraitsLane<OrderAscending<T>>> st;
  const size_t N = Lanes(d);
  const size_t max_n = SortConstants::BaseCaseNumLanes(N);
  constexpr size_t kGuard = 16;
  const T kCanary = static_cast<T>(0x5A5A);
  const size_t buf_n = SortConstants::BufNum<T>(N);
  auto buf = hwy::AllocateAligned<T>(buf_n + 2 * kGuard);
  HWY_ASSERT(buf);
  uint64_t rng = 999;
  for (size_t n = 1; n <= max_n; ++n) {
    std::vector<T> raw(n + 2 * kGuard, kCanary);
    std::vector<T> orig(n);
    for (size_t i = 0; i < n; ++i) {
      rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
      // Disjoint from kCanary (0x5A5A) so accidental canary copies fail.
      orig[i] = static_cast<T>((rng >> 32) & 0x3FFF);
      raw[kGuard + i] = orig[i];
    }
    for (size_t i = buf_n; i < buf_n + 2 * kGuard; ++i) buf[i] = kCanary;
    detail::BaseCase(d, st, raw.data() + kGuard, n, buf.get());
    for (size_t i = 0; i < kGuard; ++i) {
      HWY_ASSERT_EQ(kCanary, raw[i]);
      HWY_ASSERT_EQ(kCanary, raw[kGuard + n + i]);
    }
    for (size_t i = buf_n; i < buf_n + 2 * kGuard; ++i) {
      HWY_ASSERT_EQ(kCanary, buf[i]);
    }
    std::sort(orig.begin(), orig.end());
    for (size_t i = 0; i < n; ++i) HWY_ASSERT_EQ(orig[i], raw[kGuard + i]);
  }
}

HWY_NOINLINE void TestAllBaseCaseGuards() {
  // Workaround for stack overflow on MSVC debug.
#if defined(_MSC_VER)
  return;
#endif

  TestBaseCaseGuardsFor<uint16_t>();
  TestBaseCaseGuardsFor<int32_t>();
  TestBaseCaseGuardsFor<uint64_t>();
  TestBaseCaseGuardsFor<float>();
#if HWY_HAVE_FLOAT64
  TestBaseCaseGuardsFor<double>();
#endif
}

HWY_NOINLINE void TestAllTryPresortedGuard() {
  const SortTag<int64_t> d;
  const SharedTraits<TraitsLane<OrderAscending<int64_t>>> st;
  const size_t N = Lanes(d);
  constexpr size_t kS = SortConstants::SampleLanes<int64_t>();
  constexpr size_t kNum = 1024;
  auto keys = hwy::AllocateAligned<int64_t>(kNum);
  auto buf =
      hwy::AllocateAligned<int64_t>(SortConstants::BufNum<int64_t>(N) + N);
  HWY_ASSERT(keys && buf);
  for (size_t i = 0; i < kNum; ++i) keys[i] = static_cast<int64_t>(i);
  for (size_t i = 0; i < kS; ++i) buf[i] = static_cast<int64_t>(i * 10);
  // Below the level threshold (49), the inline guard must short-circuit.
  HWY_ASSERT(!detail::TryPresorted(d, st, keys.get(), kNum, buf.get(), 48));
  const bool res = detail::TryPresorted(d, st, keys.get(), kNum, buf.get(), 49);
  // Exercises both narrow targets (HWY_MIN_BYTES <= 16 and <= 4 int64_t lanes,
  // where remaining_levels >= 49 enters TryPresortedSlow and detects the
  // presorted input) and wider targets (where TryPresorted is disabled at
  // compile time and always returns false).
#if HWY_MIN_BYTES <= 16
  if (MaxLanes(d) <= 4) {
    HWY_ASSERT(res);
    // Unsorted sample (> 1 inversion) must still return false on the slow path.
    for (size_t i = 0; i < kS; ++i) {
      buf[i] = static_cast<int64_t>((i & 1) ? 0 : kS * 20);
    }
    HWY_ASSERT(!detail::TryPresorted(d, st, keys.get(), kNum, buf.get(), 49));
  } else {
    HWY_ASSERT(!res);
  }
#else
  HWY_ASSERT(!res);
#endif
}

#else
static void TestAllFloatLargerSmaller() {}
static void TestAllFloatInf() {}
static void TestAllMedian() {}
static void TestAllBaseCase() {}
static void TestAllPartition() {}
static void TestSignedZeroPartition() {}
static void TestAllGenerator() {}
static void TestAllSmallPivot() {}
static void TestAllPartitionGuards() {}
static void TestAllSignedZeroNetwork() {}
static void TestAllU64SignBoundary() {}
static void TestAllBaseCaseGuards() {}
static void TestAllTryPresortedGuard() {}
#endif  // VQSORT_ENABLED

}  // namespace
// NOLINTNEXTLINE(google-readability-namespace-comments)
}  // namespace HWY_NAMESPACE
}  // namespace hwy
HWY_AFTER_NAMESPACE();

#if HWY_ONCE
namespace hwy {
namespace {
HWY_BEFORE_TEST(SortTest);
HWY_EXPORT_AND_TEST_P(SortTest, TestAllFloatLargerSmaller);
HWY_EXPORT_AND_TEST_P(SortTest, TestAllFloatInf);
HWY_EXPORT_AND_TEST_P(SortTest, TestAllMedian);
HWY_EXPORT_AND_TEST_P(SortTest, TestAllBaseCase);
HWY_EXPORT_AND_TEST_P(SortTest, TestAllPartition);
HWY_EXPORT_AND_TEST_P(SortTest, TestSignedZeroPartition);
HWY_EXPORT_AND_TEST_P(SortTest, TestAllGenerator);
HWY_EXPORT_AND_TEST_P(SortTest, TestAllSmallPivot);
HWY_EXPORT_AND_TEST_P(SortTest, TestAllPartitionGuards);
HWY_EXPORT_AND_TEST_P(SortTest, TestAllSignedZeroNetwork);
HWY_EXPORT_AND_TEST_P(SortTest, TestAllU64SignBoundary);
HWY_EXPORT_AND_TEST_P(SortTest, TestAllBaseCaseGuards);
HWY_EXPORT_AND_TEST_P(SortTest, TestAllTryPresortedGuard);
HWY_AFTER_TEST();
}  // namespace
}  // namespace hwy
HWY_TEST_MAIN();
#endif  // HWY_ONCE
