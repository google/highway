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

// Per-target include guard
#if defined(HIGHWAY_HWY_CONTRIB_ALGO_IS_SORTED_INL_H_) == \
    defined(HWY_TARGET_TOGGLE)  // NOLINT
#ifdef HIGHWAY_HWY_CONTRIB_ALGO_IS_SORTED_INL_H_
#undef HIGHWAY_HWY_CONTRIB_ALGO_IS_SORTED_INL_H_
#else
#define HIGHWAY_HWY_CONTRIB_ALGO_IS_SORTED_INL_H_
#endif

#include <stddef.h>

#include "hwy/highway.h"

HWY_BEFORE_NAMESPACE();
namespace hwy {
namespace HWY_NAMESPACE {

namespace detail {

// Default comparator for IsSorted: strict less-than, which results in a
// check for non-decreasing order.
struct IsSortedLess {
  template <class D, class V>
  Mask<D> operator()(D /*d*/, V a, V b) const {
    return Lt(a, b);
  }
};

}  // namespace detail

// Returns true if `in[0, count)` is sorted with respect to `comp`: there is
// no i in [0, count - 1) for which `comp(d, in[i + 1], in[i])` is true.
// `comp(d, a, b)` returns a mask which is true in lanes where `a` is ordered
// strictly before `b`, matching the comparator semantics of std::is_sorted.
// For example, passing a comparator that returns `Gt(a, b)` checks for
// non-increasing (descending) order. A range of fewer than two elements is
// trivially sorted.
//
// `comp` need not be irreflexive, nor an ordering at all: the result depends
// only on `comp` of the adjacent pairs (in[i + 1], in[i]), in that argument
// order. Any lanes beyond the last pair are ignored. AllUnique relies on this.
template <class D, class Comp, typename T = TFromD<D>>
bool IsSorted(D d, const T* HWY_RESTRICT in, size_t count, const Comp& comp) {
  if (count < 2) return true;
  HWY_LANES_CONSTEXPR size_t N = Lanes(d);

  // There are count - 1 adjacent pairs. Each step loads a vector and its
  // successors via an overlapping load offset by one element, so pairs that
  // straddle two steps are also covered.
  const size_t num_pairs = count - 1;

  size_t i = 0;
#if (HWY_TARGET <= HWY_AVX3 || HWY_TARGET > HWY_SSE2) && \
    HWY_TARGET != HWY_SCALAR
  // On 64-byte AVX-512 vectors with 32/64-bit lanes (valignd/valignq) and on
  // non-x86 targets, CombineSlideDownLanes<1> halves load-port traffic and
  // avoids cache-line-splitting offset-by-1 loads.
  if constexpr (HWY_MAX_LANES_D(D) > 1 &&
                (HWY_TARGET > HWY_SSE2 ||
                 (sizeof(T) >= 4 && HWY_MAX_LANES_D(D) * sizeof(T) >= 64))) {
    if (HWY_LIKELY(N > 1 && count >= 3 * N)) {
      Vec<D> v0 = LoadU(d, in);
      for (; i + 3 * N <= count; i += 2 * N) {
        const Vec<D> v1 = LoadU(d, in + i + N);
        const Vec<D> v2 = LoadU(d, in + i + 2 * N);
        const Mask<D> bad0 = comp(d, CombineSlideDownLanes<1>(d, v1, v0), v0);
        const Mask<D> bad1 = comp(d, CombineSlideDownLanes<1>(d, v2, v1), v1);
        if (HWY_UNLIKELY(!AllFalse(d, Or(bad0, bad1)))) return false;
        v0 = v2;
      }
    }
  } else
#endif
  {
    if (HWY_LIKELY(num_pairs >= 2 * N)) {
      for (; i <= num_pairs - 2 * N; i += 2 * N) {
        const Mask<D> bad0 = comp(d, LoadU(d, in + i + 1), LoadU(d, in + i));
        const Mask<D> bad1 =
            comp(d, LoadU(d, in + i + N + 1), LoadU(d, in + i + N));
        if (HWY_UNLIKELY(!AllFalse(d, Or(bad0, bad1)))) return false;
      }
    }
  }

  for (; i + N < num_pairs; i += N) {
    const Mask<D> bad = comp(d, LoadU(d, in + i + 1), LoadU(d, in + i));
    if (HWY_UNLIKELY(!AllFalse(d, bad))) return false;
  }

  if (i < num_pairs) {
    if (HWY_LIKELY(num_pairs >= N)) {
      // Overlapping full-vector check avoids masked LoadN when count > N.
      const size_t last = num_pairs - N;
      const Mask<D> bad = comp(d, LoadU(d, in + last + 1), LoadU(d, in + last));
      if (HWY_UNLIKELY(!AllFalse(d, bad))) return false;
    } else {
      // `count <= N`, so a single LoadN (expensive before AVX-512) covers all
      // elements. Mask out the upper lanes so that the result only depends on
      // the `num_pairs` valid pairs, whatever `comp` may be.
      const Vec<D> v = LoadN(d, in, count);
      const Mask<D> valid = FirstN(d, num_pairs);
      const Mask<D> bad = comp(d, Slide1Down(d, v), v);
      if (!AllFalse(d, And(valid, bad))) return false;
    }
  }

  return true;
}

// Returns true if `in[0, count)` is sorted in non-decreasing order, i.e.
// `in[i] <= in[i + 1]` for all i (equivalent to std::is_sorted).
template <class D, typename T = TFromD<D>>
bool IsSorted(D d, const T* HWY_RESTRICT in, size_t count) {
  return IsSorted(d, in, count, detail::IsSortedLess());
}

// NOLINTNEXTLINE(google-readability-namespace-comments)
}  // namespace HWY_NAMESPACE
}  // namespace hwy
HWY_AFTER_NAMESPACE();

#endif  // HIGHWAY_HWY_CONTRIB_ALGO_IS_SORTED_INL_H_
