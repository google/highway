// Copyright 2021 Google LLC
// Copyright 2024 Arm Limited and/or its affiliates <open-source-office@arm.com>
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

// Normal include guard for target-independent parts
#ifndef HIGHWAY_HWY_CONTRIB_SORT_VQSORT_INL_H_
#define HIGHWAY_HWY_CONTRIB_SORT_VQSORT_INL_H_

// unconditional #include so we can use if(VQSORT_PRINT), which unlike #if does
// not interfere with code-folding.
#include <stdio.h>
#include <time.h>  // clock

// IWYU pragma: begin_exports
#include "hwy/base.h"
#include "hwy/contrib/sort/order.h"  // SortAscending
// IWYU pragma: end_exports

#include "hwy/cache_control.h"  // Prefetch
#include "hwy/print.h"          // unconditional, see above.

// If 1, VQSortStatic can be called without including vqsort.h, and we avoid
// any DLLEXPORT. This simplifies integration into other build systems, but
// decreases the security of random seeds.
#ifndef VQSORT_ONLY_STATIC
#define VQSORT_ONLY_STATIC 0
#endif

// Verbosity: 0 for none, 1 for brief per-sort, 2+ for more details.
#ifndef VQSORT_PRINT
#define VQSORT_PRINT 0
#endif

#if !VQSORT_ONLY_STATIC
#include "hwy/os_rng.h"
#endif

namespace hwy {
namespace detail {

HWY_INLINE void Fill16BytesStatic(void* bytes) {
#if !VQSORT_ONLY_STATIC
  if (Fill16BytesSecure(bytes)) return;
#endif

  uint64_t* words = reinterpret_cast<uint64_t*>(bytes);

  // Static-only, or Fill16BytesSecure failed. Get some entropy from the
  // stack/code location, and the clock() timer.
  uint64_t** seed_stack = &words;
  void (*seed_code)(void*) = &Fill16BytesStatic;
  const uintptr_t bits_stack = reinterpret_cast<uintptr_t>(seed_stack);
  const uintptr_t bits_code = reinterpret_cast<uintptr_t>(seed_code);
  const uint64_t bits_time = static_cast<uint64_t>(clock());
  words[0] = bits_stack ^ bits_time ^ 0xFEDCBA98;  // "Nothing up my sleeve"
  words[1] = bits_code ^ bits_time ^ 0x01234567;   // constants.
}

HWY_INLINE uint64_t* GetGeneratorStateStatic() {
  thread_local uint64_t state[3] = {0};
  // This is a counter; zero indicates not yet initialized.
  if (HWY_UNLIKELY(state[2] == 0)) {
    Fill16BytesStatic(state);
    state[2] = 1;
  }
  return state;
}

}  // namespace detail
}  // namespace hwy

#endif  // HIGHWAY_HWY_CONTRIB_SORT_VQSORT_INL_H_

// Per-target
#if defined(HIGHWAY_HWY_CONTRIB_SORT_VQSORT_TOGGLE) == \
    defined(HWY_TARGET_TOGGLE)
#ifdef HIGHWAY_HWY_CONTRIB_SORT_VQSORT_TOGGLE
#undef HIGHWAY_HWY_CONTRIB_SORT_VQSORT_TOGGLE
#else
#define HIGHWAY_HWY_CONTRIB_SORT_VQSORT_TOGGLE
#endif

#if VQSORT_PRINT
#include "hwy/print-inl.h"
#endif

#include "hwy/contrib/algo/copy-inl.h"
#include "hwy/contrib/sort/shared-inl.h"
#include "hwy/contrib/sort/sorting_networks-inl.h"
#include "hwy/contrib/sort/traits-inl.h"
#include "hwy/contrib/sort/traits128-inl.h"
// Placeholder for internal instrumentation. Do not remove.
#include "hwy/highway.h"

HWY_BEFORE_NAMESPACE();
namespace hwy {
namespace HWY_NAMESPACE {
namespace detail {

using Constants = hwy::SortConstants;

// Wrapper avoids #if in user code (interferes with code folding)
template <class D>
HWY_INLINE void MaybePrintVector(D d, const char* label, Vec<D> v,
                                 size_t start = 0, size_t max_lanes = 16) {
#if VQSORT_PRINT >= 2  // Print is only defined #if
  Print(d, label, v, start, max_lanes);
#else
  (void)d;
  (void)label;
  (void)v;
  (void)start;
  (void)max_lanes;
#endif
}

// ------------------------------ HeapSort

template <class Traits, typename T>
void SiftDown(Traits st, T* HWY_RESTRICT lanes, const size_t num_lanes,
              size_t start) {
  constexpr size_t N1 = st.LanesPerKey();
  const FixedTag<T, N1> d;

  while (start < num_lanes) {
    const size_t left = 2 * start + N1;
    const size_t right = 2 * start + 2 * N1;
    if (left >= num_lanes) break;
    size_t idx_larger = start;
    const auto key_j = st.SetKey(d, lanes + start);
    if (AllTrue(d, st.Compare(d, key_j, st.SetKey(d, lanes + left)))) {
      idx_larger = left;
    }
    if (right < num_lanes &&
        AllTrue(d, st.Compare(d, st.SetKey(d, lanes + idx_larger),
                              st.SetKey(d, lanes + right)))) {
      idx_larger = right;
    }
    if (idx_larger == start) break;
    st.Swap(lanes + start, lanes + idx_larger);
    start = idx_larger;
  }
}

// Heapsort: O(1) space, O(N*logN) worst-case comparisons.
// Based on LLVM sanitizer_common.h, licensed under Apache-2.0.
template <class Traits, typename T>
void HeapSort(Traits st, T* HWY_RESTRICT lanes, const size_t num_lanes) {
  constexpr size_t N1 = st.LanesPerKey();
  HWY_DASSERT(num_lanes % N1 == 0);
  // 0 or 1 key is already sorted. Also avoids the (num_lanes - N1) underflow in
  // the build-heap loop below when num_lanes == 0.
  if (num_lanes <= N1) return;

  // Build heap.
  for (size_t i = ((num_lanes - N1) / N1 / 2) * N1; i != (~N1 + 1); i -= N1) {
    SiftDown(st, lanes, num_lanes, i);
  }

  for (size_t i = num_lanes - N1; i != 0; i -= N1) {
// Workaround for -Waggressive-loop-optimizations warning that might be emitted
// by GCC
#if HWY_COMPILER_GCC_ACTUAL
    HWY_DIAGNOSTICS(push)
    HWY_DIAGNOSTICS_OFF(disable : 4756,
                        ignored "-Waggressive-loop-optimizations")
#endif
    // Swap root with last
    st.Swap(lanes + 0, lanes + i);

#if HWY_COMPILER_GCC_ACTUAL
    HWY_DIAGNOSTICS(pop)
#endif

    // Sift down the new root.
    SiftDown(st, lanes, i, 0);
  }
}

template <class Traits, typename T>
void HeapSelect(Traits st, T* HWY_RESTRICT lanes, const size_t num_lanes,
                const size_t k_lanes) {
  constexpr size_t N1 = st.LanesPerKey();
  const size_t k = k_lanes + N1;
  HWY_DASSERT(num_lanes % N1 == 0);
  if (num_lanes == N1) return;

  const FixedTag<T, N1> d;

  // Build heap.
  for (size_t i = ((k - N1) / N1 / 2) * N1; i != (~N1 + 1); i -= N1) {
    SiftDown(st, lanes, k, i);
  }

  for (size_t i = k; i <= num_lanes - N1; i += N1) {
    if (AllTrue(d, st.Compare(d, st.SetKey(d, lanes + i),
                              st.SetKey(d, lanes + 0)))) {
// Workaround for -Waggressive-loop-optimizations warning that might be emitted
// by GCC
#if HWY_COMPILER_GCC_ACTUAL
      HWY_DIAGNOSTICS(push)
      HWY_DIAGNOSTICS_OFF(disable : 4756,
                          ignored "-Waggressive-loop-optimizations")
#endif

      // Swap root with last
      st.Swap(lanes + 0, lanes + i);

#if HWY_COMPILER_GCC_ACTUAL
      HWY_DIAGNOSTICS(pop)
#endif

      // Sift down the new root.
      SiftDown(st, lanes, k, 0);
    }
  }

  st.Swap(lanes + 0, lanes + k - N1);
}

template <class Traits, typename T>
void HeapPartialSort(Traits st, T* HWY_RESTRICT lanes, const size_t num_lanes,
                     const size_t k_lanes) {
  // Selecting/sorting 0 keys is a no-op; return before HeapSelect/HeapSort,
  // whose build-heap loops underflow (k_lanes - N1) when k_lanes == 0.
  if (k_lanes == 0) return;
  // When k_lanes == num_lanes, selecting all elements is a no-op; skip to
  // avoid out-of-bounds access in HeapSelect.
  if (k_lanes < num_lanes) {
    HeapSelect(st, lanes, num_lanes, k_lanes);
  }
  HeapSort(st, lanes, k_lanes);
}

#if VQSORT_ENABLED || HWY_IDE

// ------------------------------ BaseCase

// Special cases where `num_lanes` is in the specified range (inclusive).
template <class Traits, typename T>
HWY_INLINE void Sort2To2(Traits st, T* HWY_RESTRICT keys, size_t num_lanes,
                         T* HWY_RESTRICT /* buf */) {
  constexpr size_t kLPK = st.LanesPerKey();
  const size_t num_keys = num_lanes / kLPK;
  HWY_DASSERT(num_keys == 2);
  HWY_ASSUME(num_keys == 2);

  // One key per vector, required to avoid reading past the end of `keys`.
  const CappedTag<T, kLPK> d;
  using V = Vec<decltype(d)>;

  V v0 = LoadU(d, keys + 0x0 * kLPK);
  V v1 = LoadU(d, keys + 0x1 * kLPK);

  Sort2(d, st, v0, v1);

  StoreU(v0, d, keys + 0x0 * kLPK);
  StoreU(v1, d, keys + 0x1 * kLPK);
}

template <class Traits, typename T>
HWY_INLINE void Sort3To4(Traits st, T* HWY_RESTRICT keys, size_t num_lanes,
                         T* HWY_RESTRICT buf) {
  constexpr size_t kLPK = st.LanesPerKey();
  const size_t num_keys = num_lanes / kLPK;
  HWY_DASSERT(3 <= num_keys && num_keys <= 4);
  HWY_ASSUME(num_keys >= 3);
  HWY_ASSUME(num_keys <= 4);  // reduces branches

  // One key per vector, required to avoid reading past the end of `keys`.
  const CappedTag<T, kLPK> d;
  using V = Vec<decltype(d)>;

  // If num_keys == 3, initialize padding for the last sorting network element
  // so that it does not influence the other elements.
  Store(st.LastValue(d), d, buf);

  // Points to a valid key, or padding. This avoids special-casing
  // HWY_MEM_OPS_MIGHT_FAULT because there is only a single key per vector.
  T* in_out3 = num_keys == 3 ? buf : keys + 0x3 * kLPK;

  V v0 = LoadU(d, keys + 0x0 * kLPK);
  V v1 = LoadU(d, keys + 0x1 * kLPK);
  V v2 = LoadU(d, keys + 0x2 * kLPK);
  V v3 = LoadU(d, in_out3);

  Sort4(d, st, v0, v1, v2, v3);

  StoreU(v0, d, keys + 0x0 * kLPK);
  StoreU(v1, d, keys + 0x1 * kLPK);
  StoreU(v2, d, keys + 0x2 * kLPK);
  StoreU(v3, d, in_out3);
}

#if HWY_MEM_OPS_MIGHT_FAULT

template <size_t kRows, size_t kLanesPerRow, class D, class Traits,
          typename T = TFromD<D>>
HWY_INLINE void CopyHalfToPaddedBuf(D /* d */, Traits st, T* HWY_RESTRICT keys,
                                    size_t num_lanes, T* HWY_RESTRICT buf) {
  constexpr size_t kMinLanes = kRows / 2 * kLanesPerRow;
  // Must cap for correctness: we will load up to the last valid lane, so
  // Lanes(dmax) must not exceed `num_lanes` (known to be at least kMinLanes).
  const CappedTag<T, kMinLanes> dmax;
  const size_t Nmax = Lanes(dmax);
  HWY_DASSERT(Nmax < num_lanes);
  HWY_DASSERT(kMinLanes % Nmax == 0);
  HWY_ASSUME(Nmax <= kMinLanes);

  // Copy full aligned vectors of valid lanes first so subsequent row loads from
  // `buf` forward cleanly without store-to-load forwarding stalls.
  size_t i = kMinLanes;
  for (; i <= num_lanes - Nmax; i += Nmax) {
    Store(LoadU(dmax, keys + i), dmax, buf + i);
  }
  // Pad only the remaining unwritten tail [i, kRows * kLanesPerRow), so
  // full-row calls (num_lanes == kRows * kLanesPerRow) execute zero padding
  // stores.
  const Vec<decltype(dmax)> kPadding = st.LastValue(dmax);
  for (size_t j = i; j < kRows * kLanesPerRow; j += Nmax) {
    Store(kPadding, dmax, buf + j);
  }
  if (i < num_lanes) {
    const size_t last = num_lanes - Nmax;
    StoreU(LoadU(dmax, keys + last), dmax, buf + last);
  }
}

#endif  // HWY_MEM_OPS_MIGHT_FAULT

#if VQSORT_USE_FIXED128

// Inline, call-free half-array pad+copy into `buf` for fixed-width 128-bit
// base cases. Avoids libc memset/memcpy calls and callee-saved frame spills
// while never reading outside `keys[0..num_lanes-1]`.
template <size_t kRows, size_t kLanesPerRow, class D, class Traits,
          typename T = TFromD<D>>
HWY_INLINE void PadAndCopyTail128(D d, Traits st, const T* HWY_RESTRICT keys,
                                  size_t num_lanes, T* HWY_RESTRICT buf) {
  constexpr size_t kHalfRows = kRows / 2;
  constexpr size_t kMinLanes = kHalfRows * kLanesPerRow;
  HWY_DASSERT(kMinLanes < num_lanes && num_lanes <= kRows * kLanesPerRow);
  const Vec<D> kPad = st.LastValue(d);

  // Write each second-half row once: full rows strictly before the final
  // overlapping vector copy directly from `keys`, and remaining rows receive
  // `kPad`. The final overlapping store then fills [num_lanes - L, num_lanes).
  for (size_t r = 0; r < kHalfRows; ++r) {
    const size_t offset = kMinLanes + r * kLanesPerRow;
    const Vec<D> v = (r + 1 < kHalfRows && num_lanes > offset + kLanesPerRow)
                         ? LoadU(d, keys + offset)
                         : kPad;
    StoreU(v, d, buf + offset);
  }
  const size_t tail = num_lanes - kLanesPerRow;
  StoreU(LoadU(d, keys + tail), d, buf + tail);
}

// Dedicated 4-lane 128-bit BaseCase for 32-bit non-KV keys across
// kRows in {2, 4, 8, 16} (capacities 8, 16, 32, 64). Kept separate from
// Sort8Rows/Sort16Rows so wider-vector and non-32-bit paths are unaffected.
template <size_t kRows, class Traits, typename T>
HWY_NOINLINE void Sort32x4Rows(Traits st, T* HWY_RESTRICT keys,
                               size_t num_lanes, T* HWY_RESTRICT buf) {
  static_assert(kRows == 2 || kRows == 4 || kRows == 8 || kRows == 16,
                "Only 2x4 (8), 4x4 (16), 8x4 (32), and 16x4 (64)");
  constexpr size_t kLanesPerRow = 4;
  HWY_DASSERT(kRows / 2 * kLanesPerRow < num_lanes &&
              num_lanes <= kRows * kLanesPerRow);

  const CappedTag<T, kLanesPerRow> d;
  using V = Vec<decltype(d)>;

  PadAndCopyTail128<kRows, kLanesPerRow>(d, st, keys, num_lanes, buf);

  HWY_IF_CONSTEXPR (kRows == 2) {
    V v0 = LoadU(d, keys);
    V v1 = LoadU(d, buf + kLanesPerRow);
    net32x4::Sort8_32x4(d, st, v0, v1);
    StoreU(v0, d, keys);
    StoreU(v0, d, buf);
    StoreU(v1, d, buf + kLanesPerRow);
  } else HWY_IF_CONSTEXPR (kRows == 4) {
    V v0 = LoadU(d, keys + 0 * kLanesPerRow);
    V v1 = LoadU(d, keys + 1 * kLanesPerRow);
    V v2 = LoadU(d, buf + 2 * kLanesPerRow);
    V v3 = LoadU(d, buf + 3 * kLanesPerRow);
    net32x4::Sort16_32x4(d, st, v0, v1, v2, v3);
    StoreU(v0, d, keys + 0 * kLanesPerRow);
    StoreU(v1, d, keys + 1 * kLanesPerRow);
    StoreU(v1, d, buf + 1 * kLanesPerRow);
    StoreU(v2, d, buf + 2 * kLanesPerRow);
    StoreU(v3, d, buf + 3 * kLanesPerRow);
    if (num_lanes > 12) StoreU(v2, d, keys + 8);
  } else HWY_IF_CONSTEXPR (kRows == 8) {
    V v0 = LoadU(d, keys + 0x0 * kLanesPerRow);
    V v1 = LoadU(d, keys + 0x1 * kLanesPerRow);
    V v2 = LoadU(d, keys + 0x2 * kLanesPerRow);
    V v3 = LoadU(d, keys + 0x3 * kLanesPerRow);
    V v4 = LoadU(d, buf + 0x4 * kLanesPerRow);
    V v5 = LoadU(d, buf + 0x5 * kLanesPerRow);
    V v6 = LoadU(d, buf + 0x6 * kLanesPerRow);
    V v7 = LoadU(d, buf + 0x7 * kLanesPerRow);
    net32x4::Sort32_32x4(d, st, v0, v1, v2, v3, v4, v5, v6, v7);
    StoreU(v0, d, keys + 0x0 * kLanesPerRow);
    StoreU(v1, d, keys + 0x1 * kLanesPerRow);
    StoreU(v2, d, keys + 0x2 * kLanesPerRow);
    StoreU(v3, d, keys + 0x3 * kLanesPerRow);
    StoreU(v3, d, buf + 0x3 * kLanesPerRow);
    StoreU(v4, d, buf + 0x4 * kLanesPerRow);
    StoreU(v5, d, buf + 0x5 * kLanesPerRow);
    StoreU(v6, d, buf + 0x6 * kLanesPerRow);
    StoreU(v7, d, buf + 0x7 * kLanesPerRow);
    if (num_lanes > 20) StoreU(v4, d, keys + 16);
    if (num_lanes > 24) StoreU(v5, d, keys + 20);
    if (num_lanes > 28) StoreU(v6, d, keys + 24);
  } else {
    V v0 = LoadU(d, keys + 0x0 * kLanesPerRow);
    V v1 = LoadU(d, keys + 0x1 * kLanesPerRow);
    V v2 = LoadU(d, keys + 0x2 * kLanesPerRow);
    V v3 = LoadU(d, keys + 0x3 * kLanesPerRow);
    V v4 = LoadU(d, keys + 0x4 * kLanesPerRow);
    V v5 = LoadU(d, keys + 0x5 * kLanesPerRow);
    V v6 = LoadU(d, keys + 0x6 * kLanesPerRow);
    V v7 = LoadU(d, keys + 0x7 * kLanesPerRow);
    V v8 = LoadU(d, buf + 0x8 * kLanesPerRow);
    V v9 = LoadU(d, buf + 0x9 * kLanesPerRow);
    V va = LoadU(d, buf + 0xa * kLanesPerRow);
    V vb = LoadU(d, buf + 0xb * kLanesPerRow);
    V vc = LoadU(d, buf + 0xc * kLanesPerRow);
    V vd = LoadU(d, buf + 0xd * kLanesPerRow);
    V ve = LoadU(d, buf + 0xe * kLanesPerRow);
    V vf = LoadU(d, buf + 0xf * kLanesPerRow);
    net32x4::Sort64_32x4(d, st, v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, va, vb,
                         vc, vd, ve, vf);
    StoreU(v0, d, keys + 0x0 * kLanesPerRow);
    StoreU(v1, d, keys + 0x1 * kLanesPerRow);
    StoreU(v2, d, keys + 0x2 * kLanesPerRow);
    StoreU(v3, d, keys + 0x3 * kLanesPerRow);
    StoreU(v4, d, keys + 0x4 * kLanesPerRow);
    StoreU(v5, d, keys + 0x5 * kLanesPerRow);
    StoreU(v6, d, keys + 0x6 * kLanesPerRow);
    StoreU(v7, d, keys + 0x7 * kLanesPerRow);
    StoreU(v7, d, buf + 0x7 * kLanesPerRow);
    StoreU(v8, d, buf + 0x8 * kLanesPerRow);
    StoreU(v9, d, buf + 0x9 * kLanesPerRow);
    StoreU(va, d, buf + 0xa * kLanesPerRow);
    StoreU(vb, d, buf + 0xb * kLanesPerRow);
    StoreU(vc, d, buf + 0xc * kLanesPerRow);
    StoreU(vd, d, buf + 0xd * kLanesPerRow);
    StoreU(ve, d, buf + 0xe * kLanesPerRow);
    StoreU(vf, d, buf + 0xf * kLanesPerRow);
    if (num_lanes > 36) StoreU(v8, d, keys + 32);
    if (num_lanes > 40) StoreU(v9, d, keys + 36);
    if (num_lanes > 44) StoreU(va, d, keys + 40);
    if (num_lanes > 48) StoreU(vb, d, keys + 44);
    if (num_lanes > 52) StoreU(vc, d, keys + 48);
    if (num_lanes > 56) StoreU(vd, d, keys + 52);
    if (num_lanes > 60) StoreU(ve, d, keys + 56);
  }
  const size_t tail = num_lanes - kLanesPerRow;
  StoreU(LoadU(d, buf + tail), d, keys + tail);
}

// Dedicated 2-lane 128-bit BaseCase for 64-bit single-lane keys (int64_t,
// uint64_t, double, K32V32, and 32-bit VQArgSort) across kRows in {4, 8, 16}
// (capacities 8, 16, 32).
template <size_t kRows, class Traits, typename T>
HWY_NOINLINE void Sort64x2Rows(Traits st, T* HWY_RESTRICT keys,
                               size_t num_lanes, T* HWY_RESTRICT buf) {
  static_assert(kRows == 4 || kRows == 8 || kRows == 16,
                "Only 4x2 (8), 8x2 (16), and 16x2 (32)");
  constexpr size_t kLanesPerRow = 2;
  HWY_DASSERT(kRows / 2 * kLanesPerRow < num_lanes &&
              num_lanes <= kRows * kLanesPerRow);

  const CappedTag<T, kLanesPerRow> d;
  using V = Vec<decltype(d)>;

  PadAndCopyTail128<kRows, kLanesPerRow>(d, st, keys, num_lanes, buf);

  HWY_IF_CONSTEXPR (kRows == 4) {
    V v0 = LoadU(d, keys + 0 * kLanesPerRow);
    V v1 = LoadU(d, keys + 1 * kLanesPerRow);
    V v2 = LoadU(d, buf + 2 * kLanesPerRow);
    V v3 = LoadU(d, buf + 3 * kLanesPerRow);
    net64x2::Sort8_64x2(d, st, v0, v1, v2, v3);
    StoreU(v0, d, keys + 0 * kLanesPerRow);
    StoreU(v1, d, keys + 1 * kLanesPerRow);
    StoreU(v1, d, buf + 1 * kLanesPerRow);
    StoreU(v2, d, buf + 2 * kLanesPerRow);
    StoreU(v3, d, buf + 3 * kLanesPerRow);
    if (num_lanes > 6) StoreU(v2, d, keys + 4);
  } else HWY_IF_CONSTEXPR (kRows == 8) {
    V v0 = LoadU(d, keys + 0 * kLanesPerRow);
    V v1 = LoadU(d, keys + 1 * kLanesPerRow);
    V v2 = LoadU(d, keys + 2 * kLanesPerRow);
    V v3 = LoadU(d, keys + 3 * kLanesPerRow);
    V v4 = LoadU(d, buf + 4 * kLanesPerRow);
    V v5 = LoadU(d, buf + 5 * kLanesPerRow);
    V v6 = LoadU(d, buf + 6 * kLanesPerRow);
    V v7 = LoadU(d, buf + 7 * kLanesPerRow);
    net64x2::Sort16_64x2(d, st, v0, v1, v2, v3, v4, v5, v6, v7);
    StoreU(v0, d, keys + 0 * kLanesPerRow);
    StoreU(v1, d, keys + 1 * kLanesPerRow);
    StoreU(v2, d, keys + 2 * kLanesPerRow);
    StoreU(v3, d, keys + 3 * kLanesPerRow);
    StoreU(v3, d, buf + 3 * kLanesPerRow);
    StoreU(v4, d, buf + 4 * kLanesPerRow);
    StoreU(v5, d, buf + 5 * kLanesPerRow);
    StoreU(v6, d, buf + 6 * kLanesPerRow);
    StoreU(v7, d, buf + 7 * kLanesPerRow);
    if (num_lanes > 10) StoreU(v4, d, keys + 8);
    if (num_lanes > 12) StoreU(v5, d, keys + 10);
    if (num_lanes > 14) StoreU(v6, d, keys + 12);
  } else {
    V v0 = LoadU(d, keys + 0x0 * kLanesPerRow);
    V v1 = LoadU(d, keys + 0x1 * kLanesPerRow);
    V v2 = LoadU(d, keys + 0x2 * kLanesPerRow);
    V v3 = LoadU(d, keys + 0x3 * kLanesPerRow);
    V v4 = LoadU(d, keys + 0x4 * kLanesPerRow);
    V v5 = LoadU(d, keys + 0x5 * kLanesPerRow);
    V v6 = LoadU(d, keys + 0x6 * kLanesPerRow);
    V v7 = LoadU(d, keys + 0x7 * kLanesPerRow);
    V v8 = LoadU(d, buf + 0x8 * kLanesPerRow);
    V v9 = LoadU(d, buf + 0x9 * kLanesPerRow);
    V va = LoadU(d, buf + 0xa * kLanesPerRow);
    V vb = LoadU(d, buf + 0xb * kLanesPerRow);
    V vc = LoadU(d, buf + 0xc * kLanesPerRow);
    V vd = LoadU(d, buf + 0xd * kLanesPerRow);
    V ve = LoadU(d, buf + 0xe * kLanesPerRow);
    V vf = LoadU(d, buf + 0xf * kLanesPerRow);
    net64x2::Sort32_64x2(d, st, v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, va, vb,
                         vc, vd, ve, vf);
    StoreU(v0, d, keys + 0x0 * kLanesPerRow);
    StoreU(v1, d, keys + 0x1 * kLanesPerRow);
    StoreU(v2, d, keys + 0x2 * kLanesPerRow);
    StoreU(v3, d, keys + 0x3 * kLanesPerRow);
    StoreU(v4, d, keys + 0x4 * kLanesPerRow);
    StoreU(v5, d, keys + 0x5 * kLanesPerRow);
    StoreU(v6, d, keys + 0x6 * kLanesPerRow);
    StoreU(v7, d, keys + 0x7 * kLanesPerRow);
    StoreU(v7, d, buf + 0x7 * kLanesPerRow);
    StoreU(v8, d, buf + 0x8 * kLanesPerRow);
    StoreU(v9, d, buf + 0x9 * kLanesPerRow);
    StoreU(va, d, buf + 0xa * kLanesPerRow);
    StoreU(vb, d, buf + 0xb * kLanesPerRow);
    StoreU(vc, d, buf + 0xc * kLanesPerRow);
    StoreU(vd, d, buf + 0xd * kLanesPerRow);
    StoreU(ve, d, buf + 0xe * kLanesPerRow);
    StoreU(vf, d, buf + 0xf * kLanesPerRow);
    if (num_lanes > 18) StoreU(v8, d, keys + 16);
    if (num_lanes > 20) StoreU(v9, d, keys + 18);
    if (num_lanes > 22) StoreU(va, d, keys + 20);
    if (num_lanes > 24) StoreU(vb, d, keys + 22);
    if (num_lanes > 26) StoreU(vc, d, keys + 24);
    if (num_lanes > 28) StoreU(vd, d, keys + 26);
    if (num_lanes > 30) StoreU(ve, d, keys + 28);
  }
  const size_t tail = num_lanes - kLanesPerRow;
  StoreU(LoadU(d, buf + tail), d, keys + tail);
}

#endif  // VQSORT_USE_FIXED128

template <size_t kKeysPerRow, class D, class Traits, class V>
HWY_INLINE void SortAndMerge8Impl(D d, Traits st, V& v0, V& v1, V& v2, V& v3,
                                  V& v4, V& v5, V& v6, V& v7) {
  Sort8(d, st, v0, v1, v2, v3, v4, v5, v6, v7);
  // Merge8x2 is a no-op if kKeysPerRow < 2 etc.
  Merge8x2<kKeysPerRow>(d, st, v0, v1, v2, v3, v4, v5, v6, v7);
  Merge8x4<kKeysPerRow>(d, st, v0, v1, v2, v3, v4, v5, v6, v7);
}

template <size_t kKeysPerRow, class D, class Traits, class V>
HWY_INLINE void SortAndMerge16Impl(D d, Traits st, V& v0, V& v1, V& v2, V& v3,
                                   V& v4, V& v5, V& v6, V& v7, V& v8, V& v9,
                                   V& va, V& vb, V& vc, V& vd, V& ve, V& vf) {
  Sort16(d, st, v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, va, vb, vc, vd, ve, vf);
  // Merge16x4 is a no-op if kKeysPerRow < 4 etc.
  Merge16x2<kKeysPerRow>(d, st, v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, va, vb,
                         vc, vd, ve, vf);
  Merge16x4<kKeysPerRow>(d, st, v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, va, vb,
                         vc, vd, ve, vf);
  Merge16x8<kKeysPerRow>(d, st, v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, va, vb,
                         vc, vd, ve, vf);
#if !HWY_COMPILER_MSVC && !HWY_IS_DEBUG_BUILD
  Merge16x16<kKeysPerRow>(d, st, v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, va, vb,
                          vc, vd, ve, vf);
#endif
}

// On pre-AVX3 x86, uint64_t comparisons require XORing both operands with the
// sign bit. Flipping once before and after the sorting network eliminates two
// vpxor instructions from every comparator in Sort8/Sort16/Merge.
enum class NetworkSignMode {
  kNative,
  kFlipU64SignBit,
};

template <class Traits>
struct SignedNetworkTraits {
  static constexpr NetworkSignMode kMode = NetworkSignMode::kNative;
  using Type = Traits;
};
#if HWY_AVX3 < HWY_TARGET && HWY_TARGET <= HWY_SSSE3
template <>
struct SignedNetworkTraits<SharedTraits<TraitsLane<OrderAscending<uint64_t>>>> {
  static constexpr NetworkSignMode kMode = NetworkSignMode::kFlipU64SignBit;
  using Type = SharedTraits<TraitsLane<OrderAscending<int64_t>>>;
};
template <>
struct SignedNetworkTraits<
    SharedTraits<TraitsLane<OrderDescending<uint64_t>>>> {
  static constexpr NetworkSignMode kMode = NetworkSignMode::kFlipU64SignBit;
  using Type = SharedTraits<TraitsLane<OrderDescending<int64_t>>>;
};
#endif

template <NetworkSignMode kMode>
struct NetworkRunner {
  template <size_t kKeysPerRow, class D, class Traits, class V>
  static HWY_INLINE void Run8(D d, Traits st, V& v0, V& v1, V& v2, V& v3, V& v4,
                              V& v5, V& v6, V& v7) {
    SortAndMerge8Impl<kKeysPerRow>(d, st, v0, v1, v2, v3, v4, v5, v6, v7);
  }
  template <size_t kKeysPerRow, class D, class Traits, class V>
  static HWY_INLINE void Run16(D d, Traits st, V& v0, V& v1, V& v2, V& v3,
                               V& v4, V& v5, V& v6, V& v7, V& v8, V& v9, V& va,
                               V& vb, V& vc, V& vd, V& ve, V& vf) {
    SortAndMerge16Impl<kKeysPerRow>(d, st, v0, v1, v2, v3, v4, v5, v6, v7, v8,
                                    v9, va, vb, vc, vd, ve, vf);
  }
  template <class D, class Traits, class V>
  static HWY_INLINE V RunMedianOf3(D d, Traits st, V v0, V v1, V v2) {
    st.Sort2(d, v0, v2);
    v1 = st.Last(d, v0, v1);
    v1 = st.First(d, v1, v2);
    return v1;
  }
};

template <>
struct NetworkRunner<NetworkSignMode::kFlipU64SignBit> {
  template <class DI, class V>
  static HWY_INLINE Vec<DI> FlipToSigned(DI di, V v, V sign) {
    return BitCast(di, Xor(v, sign));
  }

  template <class D, class VI, class V>
  static HWY_INLINE V FlipBack(D d, VI i, V sign) {
    return Xor(BitCast(d, i), sign);
  }

  template <size_t kKeysPerRow, class D, class Traits, class V>
  static HWY_INLINE void Run8(D d, Traits /* st */, V& v0, V& v1, V& v2, V& v3,
                              V& v4, V& v5, V& v6, V& v7) {
    const typename SignedNetworkTraits<Traits>::Type st_i;
    const RebindToSigned<D> di;
    const V sign = Set(d, uint64_t{1} << 63);
    auto i0 = FlipToSigned(di, v0, sign);
    auto i1 = FlipToSigned(di, v1, sign);
    auto i2 = FlipToSigned(di, v2, sign);
    auto i3 = FlipToSigned(di, v3, sign);
    auto i4 = FlipToSigned(di, v4, sign);
    auto i5 = FlipToSigned(di, v5, sign);
    auto i6 = FlipToSigned(di, v6, sign);
    auto i7 = FlipToSigned(di, v7, sign);
    SortAndMerge8Impl<kKeysPerRow>(di, st_i, i0, i1, i2, i3, i4, i5, i6, i7);
    v0 = FlipBack(d, i0, sign);
    v1 = FlipBack(d, i1, sign);
    v2 = FlipBack(d, i2, sign);
    v3 = FlipBack(d, i3, sign);
    v4 = FlipBack(d, i4, sign);
    v5 = FlipBack(d, i5, sign);
    v6 = FlipBack(d, i6, sign);
    v7 = FlipBack(d, i7, sign);
  }

  template <size_t kKeysPerRow, class D, class Traits, class V>
  static HWY_INLINE void Run16(D d, Traits /* st */, V& v0, V& v1, V& v2, V& v3,
                               V& v4, V& v5, V& v6, V& v7, V& v8, V& v9, V& va,
                               V& vb, V& vc, V& vd, V& ve, V& vf) {
    const typename SignedNetworkTraits<Traits>::Type st_i;
    const RebindToSigned<D> di;
    const V sign = Set(d, uint64_t{1} << 63);
    auto i0 = FlipToSigned(di, v0, sign);
    auto i1 = FlipToSigned(di, v1, sign);
    auto i2 = FlipToSigned(di, v2, sign);
    auto i3 = FlipToSigned(di, v3, sign);
    auto i4 = FlipToSigned(di, v4, sign);
    auto i5 = FlipToSigned(di, v5, sign);
    auto i6 = FlipToSigned(di, v6, sign);
    auto i7 = FlipToSigned(di, v7, sign);
    auto i8 = FlipToSigned(di, v8, sign);
    auto i9 = FlipToSigned(di, v9, sign);
    auto ia = FlipToSigned(di, va, sign);
    auto ib = FlipToSigned(di, vb, sign);
    auto ic = FlipToSigned(di, vc, sign);
    auto id = FlipToSigned(di, vd, sign);
    auto ie = FlipToSigned(di, ve, sign);
    auto if_ = FlipToSigned(di, vf, sign);
    SortAndMerge16Impl<kKeysPerRow>(di, st_i, i0, i1, i2, i3, i4, i5, i6, i7,
                                    i8, i9, ia, ib, ic, id, ie, if_);
    v0 = FlipBack(d, i0, sign);
    v1 = FlipBack(d, i1, sign);
    v2 = FlipBack(d, i2, sign);
    v3 = FlipBack(d, i3, sign);
    v4 = FlipBack(d, i4, sign);
    v5 = FlipBack(d, i5, sign);
    v6 = FlipBack(d, i6, sign);
    v7 = FlipBack(d, i7, sign);
    v8 = FlipBack(d, i8, sign);
    v9 = FlipBack(d, i9, sign);
    va = FlipBack(d, ia, sign);
    vb = FlipBack(d, ib, sign);
    vc = FlipBack(d, ic, sign);
    vd = FlipBack(d, id, sign);
    ve = FlipBack(d, ie, sign);
    vf = FlipBack(d, if_, sign);
  }

  template <class D, class Traits, class V>
  static HWY_INLINE V RunMedianOf3(D d, Traits /* st */, V v0, V v1, V v2) {
    const typename SignedNetworkTraits<Traits>::Type st_i;
    const RebindToSigned<D> di;
    const V sign = Set(d, uint64_t{1} << 63);
    auto i0 = FlipToSigned(di, v0, sign);
    auto i1 = FlipToSigned(di, v1, sign);
    auto i2 = FlipToSigned(di, v2, sign);
    i1 = NetworkRunner<NetworkSignMode::kNative>::RunMedianOf3(di, st_i, i0, i1,
                                                               i2);
    return FlipBack(d, i1, sign);
  }
};

template <size_t kKeysPerRow, class Traits, typename T>
HWY_NOINLINE void Sort8Rows(Traits st, T* HWY_RESTRICT keys, size_t num_lanes,
                            T* HWY_RESTRICT buf) {
  // kKeysPerRow <= 4 because 8 64-bit keys implies 512-bit vectors, which
  // are likely slower than 16x4, so 8x4 is the largest we handle here.
  static_assert(kKeysPerRow <= 4, "");

  constexpr size_t kLPK = st.LanesPerKey();

  // We reshape the 1D keys into kRows x kKeysPerRow.
  constexpr size_t kRows = 8;
  constexpr size_t kLanesPerRow = kKeysPerRow * kLPK;
  constexpr size_t kMinLanes = kRows / 2 * kLanesPerRow;
  HWY_DASSERT(kMinLanes < num_lanes && num_lanes <= kRows * kLanesPerRow);

  const CappedTag<T, kLanesPerRow> d;
  using V = Vec<decltype(d)>;
  V v4, v5, v6, v7;

  // At least half the kRows are valid, otherwise a different function would
  // have been called to handle this num_lanes.
  V v0 = LoadU(d, keys + 0x0 * kLanesPerRow);
  V v1 = LoadU(d, keys + 0x1 * kLanesPerRow);
  V v2 = LoadU(d, keys + 0x2 * kLanesPerRow);
  V v3 = LoadU(d, keys + 0x3 * kLanesPerRow);
#if HWY_MEM_OPS_MIGHT_FAULT
  CopyHalfToPaddedBuf<kRows, kLanesPerRow>(d, st, keys, num_lanes, buf);
  v4 = LoadU(d, buf + 0x4 * kLanesPerRow);
  v5 = LoadU(d, buf + 0x5 * kLanesPerRow);
  v6 = LoadU(d, buf + 0x6 * kLanesPerRow);
  v7 = LoadU(d, buf + 0x7 * kLanesPerRow);
#endif  // HWY_MEM_OPS_MIGHT_FAULT
#if !HWY_MEM_OPS_MIGHT_FAULT || HWY_IDE
  (void)buf;
  const V vnum_lanes = Set(d, ConvertScalarTo<T>(num_lanes));
  // First offset where not all vector are guaranteed valid.
  const V kIota = Iota(d, static_cast<T>(kMinLanes));
  const V k1 = Set(d, static_cast<T>(kLanesPerRow));
  const V k2 = Add(k1, k1);

  using M = Mask<decltype(d)>;
  const M m4 = Gt(vnum_lanes, kIota);
  const M m5 = Gt(vnum_lanes, Add(kIota, k1));
  const M m6 = Gt(vnum_lanes, Add(kIota, k2));
  const M m7 = Gt(vnum_lanes, Add(kIota, Add(k2, k1)));

  const V kPadding = st.LastValue(d);  // Not copied to keys.
  v4 = MaskedLoadOr(kPadding, m4, d, keys + 0x4 * kLanesPerRow);
  v5 = MaskedLoadOr(kPadding, m5, d, keys + 0x5 * kLanesPerRow);
  v6 = MaskedLoadOr(kPadding, m6, d, keys + 0x6 * kLanesPerRow);
  v7 = MaskedLoadOr(kPadding, m7, d, keys + 0x7 * kLanesPerRow);
#endif  // !HWY_MEM_OPS_MIGHT_FAULT

  NetworkRunner<SignedNetworkTraits<Traits>::kMode>::template Run8<kKeysPerRow>(
      d, st, v0, v1, v2, v3, v4, v5, v6, v7);

  StoreU(v0, d, keys + 0x0 * kLanesPerRow);
  StoreU(v1, d, keys + 0x1 * kLanesPerRow);
  StoreU(v2, d, keys + 0x2 * kLanesPerRow);
  StoreU(v3, d, keys + 0x3 * kLanesPerRow);

#if HWY_MEM_OPS_MIGHT_FAULT
  // Store remaining vectors into buf and safely copy them into keys.
  StoreU(v4, d, buf + 0x4 * kLanesPerRow);
  StoreU(v5, d, buf + 0x5 * kLanesPerRow);
  StoreU(v6, d, buf + 0x6 * kLanesPerRow);
  StoreU(v7, d, buf + 0x7 * kLanesPerRow);

  const ScalableTag<T> dmax;
  const size_t Nmax = Lanes(dmax);

  // The first half of vectors have already been stored unconditionally into
  // `keys`, so we do not copy them.
  size_t i = kMinLanes;
  HWY_UNROLL(1)
  for (; i + Nmax <= num_lanes; i += Nmax) {
    StoreU(LoadU(dmax, buf + i), dmax, keys + i);
  }

  // Last iteration: copy partial vector
  const size_t remaining = num_lanes - i;
  HWY_ASSUME(remaining < 256);  // helps FirstN
  SafeCopyN(remaining, dmax, buf + i, keys + i);
#endif  // HWY_MEM_OPS_MIGHT_FAULT
#if !HWY_MEM_OPS_MIGHT_FAULT || HWY_IDE
  BlendedStore(v4, m4, d, keys + 0x4 * kLanesPerRow);
  BlendedStore(v5, m5, d, keys + 0x5 * kLanesPerRow);
  BlendedStore(v6, m6, d, keys + 0x6 * kLanesPerRow);
  BlendedStore(v7, m7, d, keys + 0x7 * kLanesPerRow);
#endif  // !HWY_MEM_OPS_MIGHT_FAULT
}

template <size_t kKeysPerRow, class Traits, typename T>
HWY_NOINLINE void Sort16Rows(Traits st, T* HWY_RESTRICT keys, size_t num_lanes,
                             T* HWY_RESTRICT buf) {
  static_assert(kKeysPerRow <= SortConstants::kMaxCols, "");

  constexpr size_t kLPK = st.LanesPerKey();

  // We reshape the 1D keys into kRows x kKeysPerRow.
  constexpr size_t kRows = 16;
  constexpr size_t kLanesPerRow = kKeysPerRow * kLPK;
  constexpr size_t kMinLanes = kRows / 2 * kLanesPerRow;
  HWY_DASSERT(kMinLanes < num_lanes && num_lanes <= kRows * kLanesPerRow);

  const CappedTag<T, kLanesPerRow> d;
  using V = Vec<decltype(d)>;
  V v8, v9, va, vb, vc, vd, ve, vf;

  // At least half the kRows are valid, otherwise a different function would
  // have been called to handle this num_lanes.
  V v0 = LoadU(d, keys + 0x0 * kLanesPerRow);
  V v1 = LoadU(d, keys + 0x1 * kLanesPerRow);
  V v2 = LoadU(d, keys + 0x2 * kLanesPerRow);
  V v3 = LoadU(d, keys + 0x3 * kLanesPerRow);
  V v4 = LoadU(d, keys + 0x4 * kLanesPerRow);
  V v5 = LoadU(d, keys + 0x5 * kLanesPerRow);
  V v6 = LoadU(d, keys + 0x6 * kLanesPerRow);
  V v7 = LoadU(d, keys + 0x7 * kLanesPerRow);
#if HWY_MEM_OPS_MIGHT_FAULT
  CopyHalfToPaddedBuf<kRows, kLanesPerRow>(d, st, keys, num_lanes, buf);
  v8 = LoadU(d, buf + 0x8 * kLanesPerRow);
  v9 = LoadU(d, buf + 0x9 * kLanesPerRow);
  va = LoadU(d, buf + 0xa * kLanesPerRow);
  vb = LoadU(d, buf + 0xb * kLanesPerRow);
  vc = LoadU(d, buf + 0xc * kLanesPerRow);
  vd = LoadU(d, buf + 0xd * kLanesPerRow);
  ve = LoadU(d, buf + 0xe * kLanesPerRow);
  vf = LoadU(d, buf + 0xf * kLanesPerRow);
#endif  // HWY_MEM_OPS_MIGHT_FAULT
#if !HWY_MEM_OPS_MIGHT_FAULT || HWY_IDE
  (void)buf;
  const V vnum_lanes = Set(d, ConvertScalarTo<T>(num_lanes));
  // First offset where not all vector are guaranteed valid.
  const V kIota = Iota(d, static_cast<T>(kMinLanes));
  const V k1 = Set(d, static_cast<T>(kLanesPerRow));
  const V k2 = Add(k1, k1);
  const V k4 = Add(k2, k2);
  const V k8 = Add(k4, k4);

  using M = Mask<decltype(d)>;
  const M m8 = Gt(vnum_lanes, kIota);
  const M m9 = Gt(vnum_lanes, Add(kIota, k1));
  const M ma = Gt(vnum_lanes, Add(kIota, k2));
  const M mb = Gt(vnum_lanes, Add(kIota, Sub(k4, k1)));
  const M mc = Gt(vnum_lanes, Add(kIota, k4));
  const M md = Gt(vnum_lanes, Add(kIota, Add(k4, k1)));
  const M me = Gt(vnum_lanes, Add(kIota, Add(k4, k2)));
  const M mf = Gt(vnum_lanes, Add(kIota, Sub(k8, k1)));

  const V kPadding = st.LastValue(d);  // Not copied to keys.
  v8 = MaskedLoadOr(kPadding, m8, d, keys + 0x8 * kLanesPerRow);
  v9 = MaskedLoadOr(kPadding, m9, d, keys + 0x9 * kLanesPerRow);
  va = MaskedLoadOr(kPadding, ma, d, keys + 0xa * kLanesPerRow);
  vb = MaskedLoadOr(kPadding, mb, d, keys + 0xb * kLanesPerRow);
  vc = MaskedLoadOr(kPadding, mc, d, keys + 0xc * kLanesPerRow);
  vd = MaskedLoadOr(kPadding, md, d, keys + 0xd * kLanesPerRow);
  ve = MaskedLoadOr(kPadding, me, d, keys + 0xe * kLanesPerRow);
  vf = MaskedLoadOr(kPadding, mf, d, keys + 0xf * kLanesPerRow);
#endif  // !HWY_MEM_OPS_MIGHT_FAULT

  NetworkRunner<SignedNetworkTraits<Traits>::kMode>::template Run16<
      kKeysPerRow>(d, st, v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, va, vb, vc,
                   vd, ve, vf);

  StoreU(v0, d, keys + 0x0 * kLanesPerRow);
  StoreU(v1, d, keys + 0x1 * kLanesPerRow);
  StoreU(v2, d, keys + 0x2 * kLanesPerRow);
  StoreU(v3, d, keys + 0x3 * kLanesPerRow);
  StoreU(v4, d, keys + 0x4 * kLanesPerRow);
  StoreU(v5, d, keys + 0x5 * kLanesPerRow);
  StoreU(v6, d, keys + 0x6 * kLanesPerRow);
  StoreU(v7, d, keys + 0x7 * kLanesPerRow);

#if HWY_MEM_OPS_MIGHT_FAULT
  // Store remaining vectors into buf and safely copy them into keys.
  StoreU(v8, d, buf + 0x8 * kLanesPerRow);
  StoreU(v9, d, buf + 0x9 * kLanesPerRow);
  StoreU(va, d, buf + 0xa * kLanesPerRow);
  StoreU(vb, d, buf + 0xb * kLanesPerRow);
  StoreU(vc, d, buf + 0xc * kLanesPerRow);
  StoreU(vd, d, buf + 0xd * kLanesPerRow);
  StoreU(ve, d, buf + 0xe * kLanesPerRow);
  StoreU(vf, d, buf + 0xf * kLanesPerRow);

  const ScalableTag<T> dmax;
  const size_t Nmax = Lanes(dmax);

  // The first half of vectors have already been stored unconditionally into
  // `keys`, so we do not copy them.
  size_t i = kMinLanes;
  HWY_UNROLL(1)
  for (; i + Nmax <= num_lanes; i += Nmax) {
    StoreU(LoadU(dmax, buf + i), dmax, keys + i);
  }

  // Last iteration: copy partial vector
  const size_t remaining = num_lanes - i;
  HWY_ASSUME(remaining < 256);  // helps FirstN
  SafeCopyN(remaining, dmax, buf + i, keys + i);
#endif  // HWY_MEM_OPS_MIGHT_FAULT
#if !HWY_MEM_OPS_MIGHT_FAULT || HWY_IDE
  BlendedStore(v8, m8, d, keys + 0x8 * kLanesPerRow);
  BlendedStore(v9, m9, d, keys + 0x9 * kLanesPerRow);
  BlendedStore(va, ma, d, keys + 0xa * kLanesPerRow);
  BlendedStore(vb, mb, d, keys + 0xb * kLanesPerRow);
  BlendedStore(vc, mc, d, keys + 0xc * kLanesPerRow);
  BlendedStore(vd, md, d, keys + 0xd * kLanesPerRow);
  BlendedStore(ve, me, d, keys + 0xe * kLanesPerRow);
  BlendedStore(vf, mf, d, keys + 0xf * kLanesPerRow);
#endif  // !HWY_MEM_OPS_MIGHT_FAULT
}

// Sorts `keys` within the range [0, num_lanes) via sorting network.
// Reshapes into a matrix, sorts columns independently, and then merges
// into a sorted 1D array without transposing.
//
// `TraitsKV` is SharedTraits<Traits*<Order*>>. This abstraction layer bridges
//   differences in sort order and single-lane vs 128-bit keys. For key-value
//   types, items with the same key are not equivalent. Our sorting network
//   does not preserve order, thus we prevent mixing padding into the items by
//   comparing all the item bits, including the value (see *ForSortingNetwork).
//
// See M. Blacher's thesis: https://github.com/mark-blacher/masterthesis
template <class D, class TraitsKV, typename T>
HWY_INLINE void BaseCaseDispatch(D d, TraitsKV, T* HWY_RESTRICT keys,
                                 size_t num_lanes, T* buf) {
  using Traits = typename TraitsKV::SharedTraitsForSortingNetwork;
  Traits st;
  constexpr size_t kLPK = st.LanesPerKey();
  HWY_DASSERT(num_lanes <= Constants::BaseCaseNumLanes(Lanes(d)));
  const size_t num_keys = num_lanes / kLPK;

  // Can be zero when called through HandleSpecialCases, but also 1 (in which
  // case the array is already sorted). Also ensures num_lanes - 1 != 0.
  if (HWY_UNLIKELY(num_keys <= 1)) return;

  const size_t ceil_log2 =
      32 - Num0BitsAboveMS1Bit_Nonzero32(static_cast<uint32_t>(num_keys - 1));

  // Checking kMaxKeysPerVector avoids generating unreachable codepaths.
  constexpr size_t kMaxKeysPerVector = MaxLanes(d) / kLPK;

  using FuncPtr = decltype(&Sort2To2<Traits, T>);
#if VQSORT_USE_FIXED128
  constexpr bool kUse32x4 =
      (sizeof(T) == 4) && (kLPK == 1) && !Traits::Is128() &&
      (kMaxKeysPerVector == 4);
  constexpr bool kUse64x2 =
      (sizeof(T) == 8) && (kLPK == 1) && !Traits::Is128() &&
      (kMaxKeysPerVector == 2);
#else
  constexpr bool kUse32x4 = false;
  constexpr bool kUse64x2 = false;
#endif
  HWY_IF_CONSTEXPR (kUse32x4) {
#if VQSORT_USE_FIXED128
    const FuncPtr funcs_32x4[7] = {
        /* <= 1 */ nullptr,
        /* <= 2 */ &Sort2To2<Traits, T>,
        /* <= 4 */ &Sort3To4<Traits, T>,
        /* <= 8 */ &Sort32x4Rows<2, Traits, T>,
        /* <= 16 */ &Sort32x4Rows<4, Traits, T>,
        /* <= 32 */ &Sort32x4Rows<8, Traits, T>,
        /* <= 64 */ &Sort32x4Rows<16, Traits, T>,
    };
    funcs_32x4[ceil_log2](st, keys, num_lanes, buf);
#endif
  } else HWY_IF_CONSTEXPR (kUse64x2) {
#if VQSORT_USE_FIXED128
    const FuncPtr funcs_64x2[6] = {
        /* <= 1 */ nullptr,
        /* <= 2 */ &Sort2To2<Traits, T>,
        /* <= 4 */ &Sort3To4<Traits, T>,
        /* <= 8 */ &Sort64x2Rows<4, Traits, T>,
        /* <= 16 */ &Sort64x2Rows<8, Traits, T>,
        /* <= 32 */ &Sort64x2Rows<16, Traits, T>,
    };
    funcs_64x2[ceil_log2](st, keys, num_lanes, buf);
#endif
  } else {
    const FuncPtr funcs[9] = {
        /* <= 1 */ nullptr,  // We ensured num_keys > 1.
        /* <= 2 */ &Sort2To2<Traits, T>,
        /* <= 4 */ &Sort3To4<Traits, T>,
        /* <= 8 */ &Sort8Rows<1, Traits, T>,  // 1 key per row
        /* <= 16 */ kMaxKeysPerVector >= 2 ? &Sort8Rows<2, Traits, T> : &Sort16Rows<1, Traits, T>,
        /* <= 32 */ kMaxKeysPerVector >= 4 ? &Sort8Rows<4, Traits, T> :
                    kMaxKeysPerVector >= 2 ? &Sort16Rows<2, Traits, T> : nullptr,
        /* <= 64 */ kMaxKeysPerVector >= 4 ? &Sort16Rows<4, Traits, T> : nullptr,
        /* <= 128 */ kMaxKeysPerVector >= 8 ? &Sort16Rows<8, Traits, T> : nullptr,
#if !HWY_COMPILER_MSVC && !HWY_IS_DEBUG_BUILD
        /* <= 256 */ kMaxKeysPerVector >= 16 ? &Sort16Rows<16, Traits, T>
                                             : nullptr,
#endif
    };
    funcs[ceil_log2](st, keys, num_lanes, buf);
  }
}

template <class D, class TraitsKV, typename T>
HWY_NOINLINE void BaseCase(D d, TraitsKV st, T* HWY_RESTRICT keys,
                           size_t num_lanes, T* buf) {
  BaseCaseDispatch(d, st, keys, num_lanes, buf);
}

// ------------------------------ Partition

template <typename T, class Traits>
HWY_INLINE constexpr bool UseCompressKeys() {
  return hwy::HWY_NAMESPACE::CompressIsPartition<T>::value ||
         (HWY_MAX_BYTES == 16 && Traits::Is128());
}

// Partitions O(1) of the *rightmost* keys, at least `N`, until a multiple of
// kUnroll*N remains, or all keys if there are too few for that.
//
// Returns how many remain to partition at the *start* of `keys`, sets `bufL` to
// the number of keys for the left partition written to `buf`, and `writeR` to
// the start of the finished right partition at the end of `keys`.
template <class D, class Traits, class T>
HWY_INLINE size_t PartitionRightmost(D d, Traits st, T* const keys,
                                     const size_t num, const Vec<D> pivot,
                                     size_t& bufL, size_t& writeR,
                                     T* HWY_RESTRICT buf) {
  const size_t N = Lanes(d);
  HWY_DASSERT(num > 2 * N);  // BaseCase handles smaller arrays

  constexpr size_t kUnroll = Constants::kPartitionUnroll;
  size_t num_here;  // how many to process here
  size_t num_main;  // how many for main Partition loop (return value)
  {
    // The main Partition loop increments by kUnroll * N, so at least handle
    // the remainders here.
    const size_t remainder = num & (kUnroll * N - 1);
    // Ensure we handle at least one vector to prevent overruns (see below), but
    // still leave a multiple of kUnroll * N.
    const size_t min = remainder + (remainder < N ? kUnroll * N : 0);
    // Do not exceed the input size.
    num_here = HWY_MIN(min, num);
    num_main = num - num_here;
    // Before the main Partition loop we load two blocks; if not enough left for
    // that, handle everything here.
    if (num_main < 2 * kUnroll * N) {
      num_here = num;
      num_main = 0;
    }
  }

  // Note that `StoreLeftRight` uses `CompressBlendedStore`, which may load and
  // store a whole vector starting at `writeR`, and thus overrun `keys`. To
  // prevent this, we partition at least `N` of the rightmost `keys` so that
  // `StoreLeftRight` will be able to safely blend into them.
  HWY_DASSERT(num_here >= N);

  // We cannot use `CompressBlendedStore` for the same reason, so we instead
  // write the right-of-partition keys into a buffer. `min` may be up to
  // (kUnroll + 1) * N, hence `num_here` could be as much as
  // (3 * kUnroll + 1) * N, and they might all fall on one side of the pivot.
  const size_t max_buf = (3 * kUnroll + 1) * N;
  HWY_DASSERT(num_here <= max_buf);
  HWY_DASSERT(2 * max_buf <= Constants::PartitionBufNum(N));

  const T* pReadR = keys + num;  // pre-decremented by N

  bufL = 0;
  // When using CompressKeys, grow bufR downward from 2*max_buf (since
  // PartitionBufNum(N) == 2*max_buf, bufL + N <= max_buf <= bufR - N).
  // Otherwise grow bufR upward from max_buf using CompressStore.
  constexpr bool kUseCompressKeys = UseCompressKeys<T, Traits>();
  size_t bufR = kUseCompressKeys ? 2 * max_buf : max_buf;

  size_t i = 0;
  // For whole vectors, we can LoadU.
  for (; i <= num_here - N; i += N) {
    pReadR -= N;
    HWY_DASSERT(pReadR >= keys);
    const Vec<D> v = LoadU(d, pReadR);

    const Mask<D> comp = st.Compare(d, pivot, v);
    if constexpr (kUseCompressKeys) {
      HWY_DASSERT(bufL + N <= bufR);
      const Vec<D> lr = st.CompressKeys(v, comp);
      const size_t numR = CountTrue(d, comp);
      StoreU(lr, d, buf + bufL);
      StoreU(lr, d, buf + bufR - N);
      bufL += N - numR;
      bufR -= numR;
    } else {
      const size_t numL = CompressStore(v, Not(comp), d, buf + bufL);
      bufL += numL;
      (void)CompressStore(v, comp, d, buf + bufR);
      bufR += (N - numL);
    }
  }

  // Last iteration: avoid reading past the end.
  const size_t remaining = num_here - i;
  if (HWY_LIKELY(remaining != 0)) {
    const Mask<D> mask = FirstN(d, remaining);
    pReadR -= remaining;
    HWY_DASSERT(pReadR >= keys);
    const Vec<D> v = LoadN(d, pReadR, remaining);

    if constexpr (kUseCompressKeys) {
      HWY_DASSERT(bufL + N <= bufR);
      const Mask<D> comp = And(st.Compare(d, pivot, v), mask);
      const Vec<D> lr = st.CompressKeys(v, comp);
      const size_t numR = CountTrue(d, comp);
      StoreU(lr, d, buf + bufL);
      StoreU(lr, d, buf + bufR - N);
      bufL += remaining - numR;
      bufR -= numR;
    } else {
      const Mask<D> comp = st.Compare(d, pivot, v);
      const size_t numL = CompressStore(v, AndNot(comp, mask), d, buf + bufL);
      bufL += numL;
      (void)CompressStore(v, comp, d, buf + bufR);
      bufR += (remaining - numL);
    }
  }

  const size_t numWrittenR =
      kUseCompressKeys ? (2 * max_buf - bufR) : (bufR - max_buf);
  const size_t bufR_start = kUseCompressKeys ? bufR : max_buf;
// Prior to 2022-10, Clang MSAN did not understand AVX-512 CompressStore.
#if HWY_COMPILER_CLANG && HWY_COMPILER_CLANG < 1600
  if constexpr (!kUseCompressKeys) {
    detail::MaybeUnpoison(buf, bufL);
    detail::MaybeUnpoison(buf + max_buf, numWrittenR);
  }
#endif

  // Overwrite already-read end of keys with right-side keys from buf.
  writeR = num - numWrittenR;
  hwy::CopyBytes(buf + bufR_start, keys + writeR, numWrittenR * sizeof(T));
  // Ensure we finished reading/writing all we wanted
  HWY_DASSERT(pReadR == keys + num_main);
  HWY_DASSERT(bufL + numWrittenR == num_here);
  return num_main;
}

// Note: we could track the OrXor of v and pivot to see if the entire left
// partition is equal, but that happens rarely and thus is a net loss.
template <class D, class Traits, typename T>
HWY_INLINE void StoreLeftRight(D d, Traits st, const Vec<D> v,
                               const Vec<D> pivot, T* HWY_RESTRICT keys,
                               size_t& writeL, size_t& remaining) {
  const size_t N = Lanes(d);

  const Mask<D> comp = st.Compare(d, pivot, v);

  // Otherwise StoreU/CompressStore overwrites right keys.
  HWY_DASSERT(remaining >= 2 * N);

  remaining -= N;
  if constexpr (UseCompressKeys<T, Traits>()) {
    // Non-native Compress (e.g. AVX2): we are able to partition a vector using
    // a single Compress+two StoreU instead of two Compress[Blended]Store. The
    // latter are more expensive. Because we store entire vectors, the contents
    // between the updated writeL and writeR are ignored and will be overwritten
    // by subsequent calls. This works because writeL and writeR are at least
    // two vectors apart.
    const Vec<D> lr = st.CompressKeys(v, comp);
    const size_t num_left = N - CountTrue(d, comp);
    StoreU(lr, d, keys + writeL);
    // Now write the right-side elements (if any), such that the previous writeR
    // is one past the end of the newly written right elements, then advance.
    StoreU(lr, d, keys + remaining + writeL);
    writeL += num_left;
  } else {
    // Native Compress[Store] (e.g. AVX3), which only keep the left or right
    // side, not both, hence we require two calls.
    const size_t num_left = CompressStore(v, Not(comp), d, keys + writeL);
    writeL += num_left;

    (void)CompressBlendedStore(v, comp, d, keys + remaining + writeL);
  }
}

template <class D, class Traits, typename T>
HWY_INLINE void StoreLeftRight4(D d, Traits st, const Vec<D> v0,
                                const Vec<D> v1, const Vec<D> v2,
                                const Vec<D> v3, const Vec<D> pivot,
                                T* HWY_RESTRICT keys, size_t& writeL,
                                size_t& remaining) {
  StoreLeftRight(d, st, v0, pivot, keys, writeL, remaining);
  StoreLeftRight(d, st, v1, pivot, keys, writeL, remaining);
  StoreLeftRight(d, st, v2, pivot, keys, writeL, remaining);
  StoreLeftRight(d, st, v3, pivot, keys, writeL, remaining);
}

// For the last two vectors, we cannot use StoreLeftRight because it might
// overwrite prior right-side keys. Instead write R and append L into `buf`.
template <class D, class Traits, typename T>
HWY_INLINE void StoreRightAndBuf(D d, Traits st, const Vec<D> v,
                                 const Vec<D> pivot, T* HWY_RESTRICT keys,
                                 size_t& writeR, T* HWY_RESTRICT buf,
                                 size_t& bufL) {
  const size_t N = Lanes(d);
  const Mask<D> comp = st.Compare(d, pivot, v);
  if constexpr (UseCompressKeys<T, Traits>()) {
    // CompressIsPartition<T> (pre-AVX3 x86, NEON, EMU128, and 64-bit lanes on
    // AVX-512 / SVE_256 / SVE2_128) or 128-bit keys on 128-bit vectors:
    // partition with a single CompressKeys + two StoreU. Safe because
    // bufL + N <= PartitionBufNum(N) and writeR - writeL >= N (the left lanes
    // stored at writeR - N are overwritten by the final CopyBytes from buf to
    // writeL).
    HWY_DASSERT(bufL + N <= Constants::PartitionBufNum(N));
    HWY_DASSERT(writeR >= N);
    const Vec<D> lr = st.CompressKeys(v, comp);
    const size_t numR = CountTrue(d, comp);
    StoreU(lr, d, buf + bufL);
    StoreU(lr, d, keys + writeR - N);
    bufL += N - numR;
    writeR -= numR;
  } else {
    const size_t numL = CompressStore(v, Not(comp), d, buf + bufL);
    const size_t numR = N - numL;
    bufL += numL;
    writeR -= numR;
    StoreN(Compress(v, comp), d, keys + writeR, numR);
  }
}

// Moves "<= pivot" keys to the front, and others to the back. pivot is
// broadcasted. Returns the index of the first key in the right partition.
//
// Time-critical, but aligned loads do not seem to be worthwhile because we
// are not bottlenecked by load ports.
template <class D, class Traits, typename T>
HWY_INLINE size_t Partition(D d, Traits st, T* const keys, const size_t num,
                            const Vec<D> pivot, T* HWY_RESTRICT buf) {
  using V = decltype(Zero(d));
  const size_t N = Lanes(d);

  size_t bufL, writeR;
  const size_t num_main =
      PartitionRightmost(d, st, keys, num, pivot, bufL, writeR, buf);
  HWY_DASSERT(num_main <= num && writeR <= num);
  HWY_DASSERT(bufL <= Constants::PartitionBufNum(N));
  HWY_DASSERT(num_main + bufL == writeR);

  if constexpr (VQSORT_PRINT >= 3) {
    fprintf(stderr, "  num_main %zu bufL %zu writeR %zu\n", num_main, bufL,
            writeR);
  }

  constexpr size_t kUnroll = Constants::kPartitionUnroll;

  // Partition splits the vector into 3 sections, left to right: Elements
  // smaller or equal to the pivot, unpartitioned elements and elements larger
  // than the pivot. To write elements unconditionally on the loop body without
  // overwriting existing data, we maintain two regions of the loop where all
  // elements have been copied elsewhere (e.g. vector registers.). I call these
  // bufferL and bufferR, for left and right respectively.
  //
  // These regions are tracked by the indices (writeL, writeR, left, right) as
  // presented in the diagram below.
  //
  //              writeL                                  writeR
  //               \/                                       \/
  //  |  <= pivot   | bufferL |   unpartitioned   | bufferR |   > pivot   |
  //                          \/                  \/                      \/
  //                         readL               readR                   num
  //
  // In the main loop body below we choose a side, load some elements out of the
  // vector and move either `readL` or `readR`. Next we call into StoreLeftRight
  // to partition the data, and the partitioned elements will be written either
  // to writeR or writeL and the corresponding index will be moved accordingly.
  //
  // Note that writeR is not explicitly tracked as an optimization for platforms
  // with conditional operations. Instead we track writeL and the number of
  // not yet written elements (`remaining`). From the diagram above we can see
  // that:
  //    writeR - writeL = remaining => writeR = remaining + writeL
  //
  // Tracking `remaining` is advantageous because each iteration reduces the
  // number of unpartitioned elements by a fixed amount, so we can compute
  // `remaining` without data dependencies.
  size_t writeL = 0;
  size_t remaining = writeR - writeL;

  const T* readL = keys;
  const T* readR = keys + num_main;
  // Cannot load if there were fewer than 2 * kUnroll * N.
  if (HWY_LIKELY(num_main != 0)) {
    HWY_DASSERT(num_main >= 2 * kUnroll * N);
    HWY_DASSERT((num_main & (kUnroll * N - 1)) == 0);

    // Make space for writing in-place by reading from readL/readR.
    const V vL0 = LoadU(d, readL + 0 * N);
    const V vL1 = LoadU(d, readL + 1 * N);
    const V vL2 = LoadU(d, readL + 2 * N);
    const V vL3 = LoadU(d, readL + 3 * N);
    readL += kUnroll * N;
    readR -= kUnroll * N;
    const V vR0 = LoadU(d, readR + 0 * N);
    const V vR1 = LoadU(d, readR + 1 * N);
    const V vR2 = LoadU(d, readR + 2 * N);
    const V vR3 = LoadU(d, readR + 3 * N);

    // readL/readR changed above, so check again before the loop.
    while (readL != readR) {
      // Data-dependent but branching is faster than forcing branch-free.
      const size_t capacityL =
          static_cast<size_t>((readL - keys) - static_cast<ptrdiff_t>(writeL));
      HWY_DASSERT(capacityL <= num_main);  // >= 0
      // Load data from the end of the vector with less data (front or back).
      // The next paragraphs explain how this works.
      //
      // let block_size = (kUnroll * N)
      // On the loop prelude we load block_size elements from the front of the
      // vector and an additional block_size elements from the back. On each
      // iteration k elements are written to the front of the vector and
      // (block_size - k) to the back.
      //
      // This creates a loop invariant where the capacity on the front
      // (capacityL) and on the back (capacityR) always add to 2 * block_size.
      // In other words:
      //    capacityL + capacityR = 2 * block_size
      //    capacityR = 2 * block_size - capacityL
      //
      // This means that:
      //    capacityL > capacityR <=>
      //    capacityL > 2 * block_size - capacityL <=>
      //    2 * capacityL > 2 * block_size <=>
      //    capacityL > block_size
      const T* load_ptr;
      if (capacityL > kUnroll * N) {  // equivalent to capacityL > capacityR.
        readR -= kUnroll * N;
        load_ptr = readR;
        hwy::Prefetch(readR - 3 * kUnroll * N);
      } else {
        load_ptr = readL;
        readL += kUnroll * N;
        hwy::Prefetch(readL + 3 * kUnroll * N);
      }
      const V v0 = LoadU(d, load_ptr + 0 * N);
      const V v1 = LoadU(d, load_ptr + 1 * N);
      const V v2 = LoadU(d, load_ptr + 2 * N);
      const V v3 = LoadU(d, load_ptr + 3 * N);

      StoreLeftRight4(d, st, v0, v1, v2, v3, pivot, keys, writeL, remaining);
    }

    // Now finish writing the saved vectors to the middle.
    StoreLeftRight4(d, st, vL0, vL1, vL2, vL3, pivot, keys, writeL, remaining);

    StoreLeftRight(d, st, vR0, pivot, keys, writeL, remaining);
    StoreLeftRight(d, st, vR1, pivot, keys, writeL, remaining);

    // Switch back to updating writeR for clarity. The middle is missing vR2/3
    // and what is in the buffer.
    HWY_DASSERT(remaining == bufL + 2 * N);
    writeR = writeL + remaining;
    // Switch to StoreRightAndBuf for the last two vectors because
    // StoreLeftRight may overwrite prior keys.
    HWY_DASSERT(writeR >= writeL && writeR - writeL >= N);
    StoreRightAndBuf(d, st, vR2, pivot, keys, writeR, buf, bufL);
    HWY_DASSERT(writeR >= writeL && writeR - writeL >= N);
    StoreRightAndBuf(d, st, vR3, pivot, keys, writeR, buf, bufL);
    HWY_DASSERT(writeR <= num);  // >= 0
    HWY_DASSERT(bufL <= Constants::PartitionBufNum(N));
  }

  // We have partitioned [0, num) into [0, writeL) and [writeR, num).
  // Now insert left keys from `buf` to empty space starting at writeL.
  HWY_DASSERT(writeL + bufL == writeR);
  CopyBytes(buf, keys + writeL, bufL * sizeof(T));

  return writeL + bufL;
}

// A two-value partition overwrites keys with copies of its representatives.
// Floating-point equality alone would allow replacing -0 with +0 or vice versa.
template <class D, class Traits>
HWY_INLINE Mask<D> EqualForPartitionFill(D d, Traits st, Vec<D> a, Vec<D> b) {
  if constexpr (IsFloat<TFromD<D>>()) {
    const RebindToUnsigned<D> du;
    return RebindMask(d, Eq(BitCast(du, a), BitCast(du, b)));
  } else {
    return st.EqualKeys(d, a, b);
  }
}

// Returns true and partitions if [keys, keys + num) contains only {valueL,
// valueR}. Otherwise, sets third to the first differing value; keys may have
// been reordered and a regular Partition is still necessary.
// Called from two locations, hence NOINLINE.
template <class D, class Traits, typename T>
HWY_NOINLINE bool MaybePartitionTwoValue(D d, Traits st, T* HWY_RESTRICT keys,
                                         size_t num, const Vec<D> valueL,
                                         const Vec<D> valueR, Vec<D>& third,
                                         T* HWY_RESTRICT buf) {
  const size_t N = Lanes(d);
  // No guarantee that num >= N because this is called for subarrays!

  size_t i = 0;
  size_t writeL = 0;

  // As long as all lanes are equal to L or R, we can overwrite with valueL.
  // This is faster than first counting, then backtracking to fill L and R.
  if (num >= N) {
    for (; i <= num - N; i += N) {
      const Vec<D> v = LoadU(d, keys + i);
      // It is not clear how to apply OrXor here - that can check if *both*
      // comparisons are true, but here we want *either*. Comparing the unsigned
      // min of differences to zero works, but is expensive for u64 prior to
      // AVX3.
      const Mask<D> eqL = EqualForPartitionFill(d, st, v, valueL);
      const Mask<D> eqR = EqualForPartitionFill(d, st, v, valueR);
      // At least one other value present; will require a regular partition.
      // On AVX-512, Or + AllTrue are folded into a single kortest if we are
      // careful with the FindKnownFirstTrue argument, see below.
      if (HWY_UNLIKELY(!AllTrue(d, Or(eqL, eqR)))) {
        // If we repeat Or(eqL, eqR) here, the compiler will hoist it into the
        // loop, which is a pessimization because this if-true branch is cold.
        // We can defeat this via Not(Xor), which is equivalent because eqL and
        // eqR cannot be true at the same time. Can we elide the additional Not?
        // FindFirstFalse instructions are generally unavailable, but we can
        // fuse Not and Xor/Or into one ExclusiveNeither.
        const size_t lane = FindKnownFirstTrue(d, ExclusiveNeither(eqL, eqR));
        third = st.SetKey(d, keys + i + lane);
        if constexpr (VQSORT_PRINT >= 2) {
          fprintf(stderr, "found 3rd value at vec %zu; writeL %zu\n", i,
                  writeL);
        }
        // 'Undo' what we did by filling the remainder of what we read with R.
        if (i >= N) {
          for (; writeL <= i - N; writeL += N) {
            StoreU(valueR, d, keys + writeL);
          }
        }
        StoreN(valueR, d, keys + writeL, i - writeL);
        return false;
      }
      StoreU(valueL, d, keys + writeL);
      writeL += CountTrue(d, eqL);
    }
  }

  // Final vector, masked comparison (no effect if i == num)
  const size_t remaining = num - i;
  SafeCopyN(remaining, d, keys + i, buf);
  const Vec<D> v = Load(d, buf);
  const Mask<D> valid = FirstN(d, remaining);
  const Mask<D> eqL = And(EqualForPartitionFill(d, st, v, valueL), valid);
  const Mask<D> eqR = EqualForPartitionFill(d, st, v, valueR);
  // Invalid lanes are considered equal.
  const Mask<D> eq = Or(Or(eqL, eqR), Not(valid));
  // At least one other value present; will require a regular partition.
  if (HWY_UNLIKELY(!AllTrue(d, eq))) {
    const size_t lane = FindKnownFirstTrue(d, Not(eq));
    third = st.SetKey(d, keys + i + lane);
    if constexpr (VQSORT_PRINT >= 2) {
      fprintf(stderr, "found 3rd value at partial vec %zu; writeL %zu\n", i,
              writeL);
    }
    // 'Undo' what we did by filling the remainder of what we read with R.
    if (i >= N) {
      for (; writeL <= i - N; writeL += N) {
        StoreU(valueR, d, keys + writeL);
      }
    }
    StoreN(valueR, d, keys + writeL, i - writeL);
    return false;
  }
  StoreN(valueL, d, keys + writeL, remaining);
  writeL += CountTrue(d, eqL);

  // Fill right side
  i = writeL;
  if (num >= N) {
    for (; i <= num - N; i += N) {
      StoreU(valueR, d, keys + i);
    }
  }
  StoreN(valueR, d, keys + i, num - i);

  if constexpr (VQSORT_PRINT >= 2) {
    fprintf(stderr, "Successful MaybePartitionTwoValue\n");
  }
  return true;
}

// Same as above, except that the pivot equals valueR, so scan right to left.
template <class D, class Traits, typename T>
HWY_INLINE bool MaybePartitionTwoValueR(D d, Traits st, T* HWY_RESTRICT keys,
                                        size_t num, const Vec<D> valueL,
                                        const Vec<D> valueR, Vec<D>& third,
                                        T* HWY_RESTRICT buf) {
  const size_t N = Lanes(d);

  HWY_DASSERT(num >= N);
  size_t pos = num - N;  // current read/write position
  size_t countR = 0;     // number of valueR found

  // For whole vectors, in descending address order: as long as all lanes are
  // equal to L or R, overwrite with valueR. This is faster than counting, then
  // filling both L and R. Loop terminates after unsigned wraparound.
  for (; pos < num; pos -= N) {
    const Vec<D> v = LoadU(d, keys + pos);
    // It is not clear how to apply OrXor here - that can check if *both*
    // comparisons are true, but here we want *either*. Comparing the unsigned
    // min of differences to zero works, but is expensive for u64 prior to AVX3.
    const Mask<D> eqL = EqualForPartitionFill(d, st, v, valueL);
    const Mask<D> eqR = EqualForPartitionFill(d, st, v, valueR);
    // If there is a third value, stop and undo what we've done. On AVX-512,
    // Or + AllTrue are folded into a single kortest, but only if we are
    // careful with the FindKnownFirstTrue argument - see prior comment on that.
    if (HWY_UNLIKELY(!AllTrue(d, Or(eqL, eqR)))) {
      const size_t lane = FindKnownFirstTrue(d, ExclusiveNeither(eqL, eqR));
      third = st.SetKey(d, keys + pos + lane);
      if constexpr (VQSORT_PRINT >= 2) {
        fprintf(stderr, "found 3rd value at vec %zu; countR %zu\n", pos,
                countR);
        MaybePrintVector(d, "third", third, 0, st.LanesPerKey());
      }
      pos += N;  // rewind: we haven't yet committed changes in this iteration.
      // We have filled [pos, num) with R, but only countR of them should have
      // been written. Rewrite [pos, num - countR) to L.
      HWY_DASSERT(countR <= num - pos);
      const size_t endL = num - countR;
      if (endL >= N) {
        for (; pos <= endL - N; pos += N) {
          StoreU(valueL, d, keys + pos);
        }
      }
      StoreN(valueL, d, keys + pos, endL - pos);
      return false;
    }
    StoreU(valueR, d, keys + pos);
    countR += CountTrue(d, eqR);
  }

  // Final partial (or empty) vector, masked comparison.
  const size_t remaining = pos + N;
  HWY_DASSERT(remaining <= N);
  const Vec<D> v = LoadU(d, keys);  // Safe because num >= N.
  const Mask<D> valid = FirstN(d, remaining);
  const Mask<D> eqL = EqualForPartitionFill(d, st, v, valueL);
  const Mask<D> eqR = And(EqualForPartitionFill(d, st, v, valueR), valid);
  // Invalid lanes are considered equal.
  const Mask<D> eq = Or(Or(eqL, eqR), Not(valid));
  // At least one other value present; will require a regular partition.
  if (HWY_UNLIKELY(!AllTrue(d, eq))) {
    const size_t lane = FindKnownFirstTrue(d, Not(eq));
    third = st.SetKey(d, keys + lane);
    if constexpr (VQSORT_PRINT >= 2) {
      fprintf(stderr, "found 3rd value at partial vec %zu; writeR %zu\n", pos,
              countR);
      MaybePrintVector(d, "third", third, 0, st.LanesPerKey());
    }
    pos += N;  // rewind: we haven't yet committed changes in this iteration.
    // We have filled [pos, num) with R, but only countR of them should have
    // been written. Rewrite [pos, num - countR) to L.
    HWY_DASSERT(countR <= num - pos);
    const size_t endL = num - countR;
    if (endL >= N) {
      for (; pos <= endL - N; pos += N) {
        StoreU(valueL, d, keys + pos);
      }
    }
    StoreN(valueL, d, keys + pos, endL - pos);
    return false;
  }
  const size_t lastR = CountTrue(d, eqR);
  countR += lastR;

  // First finish writing valueR - [0, N) lanes were not yet written.
  StoreU(valueR, d, keys);  // Safe because num >= N.

  // Fill left side (ascending order for clarity)
  const size_t endL = num - countR;
  size_t i = 0;
  if (endL >= N) {
    for (; i <= endL - N; i += N) {
      StoreU(valueL, d, keys + i);
    }
  }
  Store(valueL, d, buf);
  SafeCopyN(endL - i, d, buf, keys + i);  // avoids ASan overrun

  if constexpr (VQSORT_PRINT >= 2) {
    fprintf(stderr,
            "MaybePartitionTwoValueR countR %zu pos %zu i %zu endL %zu\n",
            countR, pos, i, endL);
  }

  return true;
}

// `idx_second` is `first_mismatch` from `AllEqual` and thus the index of the
// second key. This is the first path into `MaybePartitionTwoValue`, called
// when all samples are equal. Returns false and sets `third` if a key cannot
// be replaced by either representative. Otherwise, partitions the array.
template <class D, class Traits, typename T>
HWY_INLINE bool PartitionIfTwoKeys(D d, Traits st, const Vec<D> pivot,
                                   T* HWY_RESTRICT keys, size_t num,
                                   const size_t idx_second, const Vec<D> second,
                                   Vec<D>& third, T* HWY_RESTRICT buf) {
  // True if second comes before pivot.
  const bool is_pivotR = AllFalse(d, st.Compare(d, pivot, second));
  if constexpr (VQSORT_PRINT >= 1) {
    fprintf(stderr, "Samples all equal, diff at %zu, isPivotR %d\n", idx_second,
            is_pivotR);
  }
  HWY_DASSERT(AllFalse(d, st.EqualKeys(d, second, pivot)));

  // If pivot is R, we scan backwards over the entire array. Otherwise,
  // we already scanned up to idx_second and can leave those in place.
  return is_pivotR ? MaybePartitionTwoValueR(d, st, keys, num, second, pivot,
                                             third, buf)
                   : MaybePartitionTwoValue(d, st, keys + idx_second,
                                            num - idx_second, pivot, second,
                                            third, buf);
}

// Second path into `MaybePartitionTwoValue`, called when not all samples are
// equal. `samples` is sorted.
template <class D, class Traits, typename T>
HWY_INLINE bool PartitionIfTwoSamples(D d, Traits st, T* HWY_RESTRICT keys,
                                      size_t num, T* HWY_RESTRICT samples) {
  constexpr size_t kSampleLanes = Constants::SampleLanes<T>();
  constexpr size_t N1 = st.LanesPerKey();
  const Vec<D> valueL = st.SetKey(d, samples);
  const Vec<D> valueR = st.SetKey(d, samples + kSampleLanes - N1);
  HWY_DASSERT(AllTrue(d, st.Compare(d, valueL, valueR)));
  HWY_DASSERT(AllFalse(d, st.EqualKeys(d, valueL, valueR)));
  const Vec<D> prev = st.PrevValue(d, valueR);
  // If the sample has more than two values, then the keys have at least that
  // many, and thus this special case is inapplicable.
  if (HWY_UNLIKELY(!AllTrue(d, st.EqualKeys(d, valueL, prev)))) {
    return false;
  }

  // Must not overwrite samples because if this returns false, caller wants to
  // read the original samples again.
  T* HWY_RESTRICT buf = samples + kSampleLanes;
  Vec<D> third;  // unused
  return MaybePartitionTwoValue(d, st, keys, num, valueL, valueR, third, buf);
}

// ------------------------------ Pivot sampling

template <class Traits, class V>
HWY_INLINE V MedianOf3(Traits st, V v0, V v1, V v2) {
  const DFromV<V> d;
  // Slightly faster for 128-bit, apparently because not serially dependent.
  if (st.Is128()) {
    // Median = XOR-sum 'minus' the first and last. Calling First twice is
    // slightly faster than Compare + 2 IfThenElse or even IfThenElse + XOR.
    const V sum = Xor(Xor(v0, v1), v2);
    const V first = st.First(d, st.First(d, v0, v1), v2);
    const V last = st.Last(d, st.Last(d, v0, v1), v2);
    return Xor(Xor(sum, first), last);
  }
  return NetworkRunner<SignedNetworkTraits<Traits>::kMode>::RunMedianOf3(
      d, st, v0, v1, v2);
}

// Returns slightly biased random index of a chunk in [0, num_chunks).
// See https://www.pcg-random.org/posts/bounded-rands.html.
HWY_INLINE size_t RandomChunkIndex(const uint32_t num_chunks, uint32_t bits) {
  const uint64_t chunk_index = (static_cast<uint64_t>(bits) * num_chunks) >> 32;
  HWY_DASSERT(chunk_index < num_chunks);
  return static_cast<size_t>(chunk_index);
}

// Writes samples from `keys[0, num)` into `buf`.
template <class D, class Traits, typename T>
HWY_INLINE void DrawSamples(D d, Traits st, T* HWY_RESTRICT keys, size_t num,
                            T* HWY_RESTRICT buf, uint64_t* HWY_RESTRICT state) {
  using V = decltype(Zero(d));
  const size_t N = Lanes(d);

  // Power of two
  constexpr size_t kLanesPerChunk = Constants::LanesPerChunk(sizeof(T));

  // Align start of keys to chunks. We have at least 2 chunks (x 64 bytes)
  // because the base case handles anything up to 8 vectors (x 16 bytes).
  HWY_DASSERT(num >= Constants::SampleLanes<T>());
  const size_t misalign =
      (reinterpret_cast<uintptr_t>(keys) / sizeof(T)) & (kLanesPerChunk - 1);
  if (misalign != 0) {
    const size_t consume = kLanesPerChunk - misalign;
    keys += consume;
    num -= consume;
  }

  // Generate enough random bits for 6 uint32
  uint32_t bits[6];
  for (size_t i = 0; i < 6; i += 2) {
    const uint64_t bits64 = RandomBits(state);
    CopyBytes<8>(&bits64, bits + i);
  }

  const size_t num_chunks64 = num / kLanesPerChunk;
  // Clamp to uint32 for RandomChunkIndex
  const uint32_t num_chunks =
      static_cast<uint32_t>(HWY_MIN(num_chunks64, 0xFFFFFFFFull));

  const size_t offset0 = RandomChunkIndex(num_chunks, bits[0]) * kLanesPerChunk;
  const size_t offset1 = RandomChunkIndex(num_chunks, bits[1]) * kLanesPerChunk;
  const size_t offset2 = RandomChunkIndex(num_chunks, bits[2]) * kLanesPerChunk;
  const size_t offset3 = RandomChunkIndex(num_chunks, bits[3]) * kLanesPerChunk;
  const size_t offset4 = RandomChunkIndex(num_chunks, bits[4]) * kLanesPerChunk;
  const size_t offset5 = RandomChunkIndex(num_chunks, bits[5]) * kLanesPerChunk;
  for (size_t i = 0; i < kLanesPerChunk; i += N) {
    const V v0 = Load(d, keys + offset0 + i);
    const V v1 = Load(d, keys + offset1 + i);
    const V v2 = Load(d, keys + offset2 + i);
    const V medians0 = MedianOf3(st, v0, v1, v2);
    Store(medians0, d, buf + i);

    const V v3 = Load(d, keys + offset3 + i);
    const V v4 = Load(d, keys + offset4 + i);
    const V v5 = Load(d, keys + offset5 + i);
    const V medians1 = MedianOf3(st, v3, v4, v5);
    Store(medians1, d, buf + i + kLanesPerChunk);
  }
}

template <class V>
V OrXor(const V o, const V x1, const V x2) {
  return Or(o, Xor(x1, x2));  // TERNLOG on AVX3
}

// For detecting inputs where (almost) all keys are equal.
template <class D, class Traits>
HWY_INLINE bool UnsortedSampleEqual(D d, Traits st,
                                    const TFromD<D>* HWY_RESTRICT samples) {
  constexpr size_t kSampleLanes = Constants::SampleLanes<TFromD<D>>();
  const size_t N = Lanes(d);
  // Both are powers of two, so there will be no remainders.
  HWY_DASSERT(N < kSampleLanes);
  using V = Vec<D>;

  const V first = st.SetKey(d, samples);

  if (!hwy::IsFloat<TFromD<D>>()) {
    // OR of XOR-difference may be faster than comparison.
    V diff = Zero(d);
    for (size_t i = 0; i < kSampleLanes; i += N) {
      const V v = Load(d, samples + i);
      diff = OrXor(diff, first, v);
    }
    return st.NoKeyDifference(d, diff);
  } else {
    // Disable the OrXor optimization for floats because OrXor will not treat
    // subnormals the same as actual comparisons, leading to logic errors for
    // 2-value cases.
    for (size_t i = 0; i < kSampleLanes; i += N) {
      const V v = Load(d, samples + i);
      if (!AllTrue(d, st.EqualKeys(d, v, first))) {
        return false;
      }
    }
    return true;
  }
}

template <class D, class Traits, typename T>
HWY_INLINE void SortSamples(D d, Traits st, T* HWY_RESTRICT buf) {
  const size_t N = Lanes(d);
  constexpr size_t kSampleLanes = Constants::SampleLanes<T>();
  // Network must be large enough to sort two chunks.
  HWY_DASSERT(Constants::BaseCaseNumLanes(N) >= kSampleLanes);

  BaseCaseDispatch(d, st, buf, kSampleLanes, buf + kSampleLanes);

  if constexpr (VQSORT_PRINT >= 2) {
    fprintf(stderr, "Samples:\n");
    for (size_t i = 0; i < kSampleLanes; i += N) {
      MaybePrintVector(d, "", Load(d, buf + i), 0, N);
    }
  }
}

// ------------------------------ Pivot selection

enum class PivotResult {
  kDone,     // stop without partitioning (all equal, or two-value partition)
  kNormal,   // partition and recurse left and right
  kIsFirst,  // partition but skip left recursion
  kWasLast,  // partition but skip right recursion
};

HWY_INLINE const char* PivotResultString(PivotResult result) {
  switch (result) {
    case PivotResult::kDone:
      return "done";
    case PivotResult::kNormal:
      return "normal";
    case PivotResult::kIsFirst:
      return "first";
    case PivotResult::kWasLast:
      return "last";
  }
  return "unknown";
}

// (Could vectorize, but only 0.2% of total time)
template <class Traits, typename T>
HWY_INLINE size_t PivotRank(Traits st, const T* HWY_RESTRICT samples) {
  constexpr size_t kSampleLanes = Constants::SampleLanes<T>();
  constexpr size_t N1 = st.LanesPerKey();

  constexpr size_t kRankMid = kSampleLanes / 2;
  static_assert(kRankMid % N1 == 0, "Mid is not an aligned key");

  // Find the previous value not equal to the median.
  size_t rank_prev = kRankMid - N1;
  for (; st.Equal1(samples + rank_prev, samples + kRankMid); rank_prev -= N1) {
    // All previous samples are equal to the median.
    if (rank_prev == 0) return 0;
  }

  size_t rank_next = rank_prev + N1;
  for (; st.Equal1(samples + rank_next, samples + kRankMid); rank_next += N1) {
    // The median is also the largest sample. If it is also the largest key,
    // we'd end up with an empty right partition, so choose the previous key.
    if (rank_next == kSampleLanes - N1) return rank_prev;
  }

  // If we choose the median as pivot, the ratio of keys ending in the left
  // partition will likely be rank_next/kSampleLanes (if the sample is
  // representative). This is because equal-to-pivot values also land in the
  // left - it's infeasible to do an in-place vectorized 3-way partition.
  // Check whether prev would lead to a more balanced partition.
  const size_t excess_if_median = rank_next - kRankMid;
  const size_t excess_if_prev = kRankMid - rank_prev;
  return excess_if_median < excess_if_prev ? kRankMid : rank_prev;
}

// Returns pivot chosen from `samples`. It will never be the largest key
// (thus the right partition will never be empty).
template <class D, class Traits, typename T>
HWY_INLINE Vec<D> ChoosePivotByRank(D d, Traits st,
                                    const T* HWY_RESTRICT samples) {
  const size_t pivot_rank = PivotRank(st, samples);
  const Vec<D> pivot = st.SetKey(d, samples + pivot_rank);
  if constexpr (VQSORT_PRINT >= 2) {
    fprintf(stderr, "  Pivot rank %3zu\n", pivot_rank);
    HWY_ALIGN T pivot_lanes[MaxLanes(d)];
    Store(pivot, d, pivot_lanes);
    using Key = typename Traits::KeyType;
    Key key;
    CopyBytes<sizeof(Key)>(pivot_lanes, &key);
    PrintValue(key);
  }
  // Verify pivot is not equal to the last sample.
  constexpr size_t kSampleLanes = Constants::SampleLanes<T>();
  constexpr size_t N1 = st.LanesPerKey();
  const Vec<D> last = st.SetKey(d, samples + kSampleLanes - N1);
  const bool all_neq = AllTrue(d, st.NotEqualKeys(d, pivot, last));
  (void)all_neq;
  HWY_DASSERT(all_neq);
  return pivot;
}

// Returns true if all keys equal `pivot`, otherwise returns false and sets
// `*first_mismatch' to the index of the first differing key.
template <class D, class Traits, typename T>
HWY_INLINE bool AllEqual(D d, Traits st, const Vec<D> pivot,
                         const T* HWY_RESTRICT keys, size_t num,
                         size_t* HWY_RESTRICT first_mismatch) {
  const size_t N = Lanes(d);
  // Ensures we can use overlapping loads for the tail; see HandleSpecialCases.
  HWY_DASSERT(num >= N);
  const Vec<D> zero = Zero(d);

  // Vector-align keys + i.
  const size_t misalign =
      (reinterpret_cast<uintptr_t>(keys) / sizeof(T)) & (N - 1);
  HWY_DASSERT(misalign % st.LanesPerKey() == 0);
  const size_t consume = N - misalign;
  {
    const Vec<D> v = LoadU(d, keys);
    // Only check masked lanes; consider others to be equal.
    const Mask<D> diff = And(FirstN(d, consume), st.NotEqualKeys(d, v, pivot));
    if (HWY_UNLIKELY(!AllFalse(d, diff))) {
      const size_t lane = FindKnownFirstTrue(d, diff);
      *first_mismatch = lane;
      return false;
    }
  }
  size_t i = consume;
  HWY_DASSERT(((reinterpret_cast<uintptr_t>(keys + i) / sizeof(T)) & (N - 1)) ==
              0);

  // Disable the OrXor optimization for floats because OrXor will not treat
  // subnormals the same as actual comparisons, leading to logic errors for
  // 2-value cases.
  if (!hwy::IsFloat<T>()) {
    // Sticky bits registering any difference between `keys` and the first key.
    // We use vector XOR because it may be cheaper than comparisons, especially
    // for 128-bit. 2x unrolled for more ILP.
    Vec<D> diff0 = zero;
    Vec<D> diff1 = zero;

    // We want to stop once a difference has been found, but without slowing
    // down the loop by comparing during each iteration. The compromise is to
    // compare after a 'group', which consists of kLoops times two vectors.
    constexpr size_t kLoops = 8;
    const size_t lanes_per_group = kLoops * 2 * N;

    if (num >= lanes_per_group) {
      for (; i <= num - lanes_per_group; i += lanes_per_group) {
        HWY_DEFAULT_UNROLL
        for (size_t loop = 0; loop < kLoops; ++loop) {
          const Vec<D> v0 = Load(d, keys + i + loop * 2 * N);
          const Vec<D> v1 = Load(d, keys + i + loop * 2 * N + N);
          diff0 = OrXor(diff0, v0, pivot);
          diff1 = OrXor(diff1, v1, pivot);
        }

        // If there was a difference in the entire group:
        if (HWY_UNLIKELY(!st.NoKeyDifference(d, Or(diff0, diff1)))) {
          // .. then loop until the first one, with termination guarantee.
          for (;; i += N) {
            const Vec<D> v = Load(d, keys + i);
            const Mask<D> diff = st.NotEqualKeys(d, v, pivot);
            if (HWY_UNLIKELY(!AllFalse(d, diff))) {
              const size_t lane = FindKnownFirstTrue(d, diff);
              *first_mismatch = i + lane;
              return false;
            }
          }
        }
      }
    }
  }  // !hwy::IsFloat<T>()

  // Whole vectors, no unrolling, compare directly
  for (; i <= num - N; i += N) {
    const Vec<D> v = Load(d, keys + i);
    const Mask<D> diff = st.NotEqualKeys(d, v, pivot);
    if (HWY_UNLIKELY(!AllFalse(d, diff))) {
      const size_t lane = FindKnownFirstTrue(d, diff);
      *first_mismatch = i + lane;
      return false;
    }
  }
  // Always re-check the last (unaligned) vector to reduce branching.
  i = num - N;
  const Vec<D> v = LoadU(d, keys + i);
  const Mask<D> diff = st.NotEqualKeys(d, v, pivot);
  if (HWY_UNLIKELY(!AllFalse(d, diff))) {
    const size_t lane = FindKnownFirstTrue(d, diff);
    *first_mismatch = i + lane;
    return false;
  }

  if constexpr (VQSORT_PRINT >= 1) {
    fprintf(stderr, "All keys equal\n");
  }
  return true;  // all equal
}

// Called from 'two locations', but only one is active (IsKV is constexpr).
template <class D, class Traits, typename T>
HWY_INLINE bool ExistsAnyBefore(D d, Traits st, const T* HWY_RESTRICT keys,
                                size_t num, const Vec<D> pivot) {
  const size_t N = Lanes(d);
  HWY_DASSERT(num >= N);  // See HandleSpecialCases

  if constexpr (VQSORT_PRINT >= 2) {
    fprintf(stderr, "Scanning for before\n");
  }

  size_t i = 0;

  constexpr size_t kLoops = 16;
  const size_t lanes_per_group = kLoops * N;

  Vec<D> first = pivot;

  // Whole group, unrolled
  if (num >= lanes_per_group) {
    for (; i <= num - lanes_per_group; i += lanes_per_group) {
      HWY_DEFAULT_UNROLL
      for (size_t loop = 0; loop < kLoops; ++loop) {
        const Vec<D> curr = LoadU(d, keys + i + loop * N);
        first = st.First(d, first, curr);
      }

      if (HWY_UNLIKELY(!AllFalse(d, st.Compare(d, first, pivot)))) {
        if constexpr (VQSORT_PRINT >= 2) {
          fprintf(stderr, "Stopped scanning at end of group %zu\n",
                  i + lanes_per_group);
        }
        return true;
      }
    }
  }
  // Whole vectors, no unrolling
  for (; i <= num - N; i += N) {
    const Vec<D> curr = LoadU(d, keys + i);
    if (HWY_UNLIKELY(!AllFalse(d, st.Compare(d, curr, pivot)))) {
      if constexpr (VQSORT_PRINT >= 2) {
        fprintf(stderr, "Stopped scanning at %zu\n", i);
      }
      return true;
    }
  }
  // If there are remainders, re-check the last whole vector.
  if (HWY_LIKELY(i != num)) {
    const Vec<D> curr = LoadU(d, keys + num - N);
    if (HWY_UNLIKELY(!AllFalse(d, st.Compare(d, curr, pivot)))) {
      if constexpr (VQSORT_PRINT >= 2) {
        fprintf(stderr, "Stopped scanning at last %zu\n", num - N);
      }
      return true;
    }
  }

  return false;  // pivot is the first
}

// Called from 'two locations', but only one is active (IsKV is constexpr).
template <class D, class Traits, typename T>
HWY_INLINE bool ExistsAnyAfter(D d, Traits st, const T* HWY_RESTRICT keys,
                               size_t num, const Vec<D> pivot) {
  const size_t N = Lanes(d);
  HWY_DASSERT(num >= N);  // See HandleSpecialCases

  if constexpr (VQSORT_PRINT >= 2) {
    fprintf(stderr, "Scanning for after\n");
  }

  size_t i = 0;

  constexpr size_t kLoops = 16;
  const size_t lanes_per_group = kLoops * N;

  Vec<D> last = pivot;

  // Whole group, unrolled
  if (num >= lanes_per_group) {
    for (; i + lanes_per_group <= num; i += lanes_per_group) {
      HWY_DEFAULT_UNROLL
      for (size_t loop = 0; loop < kLoops; ++loop) {
        const Vec<D> curr = LoadU(d, keys + i + loop * N);
        last = st.Last(d, last, curr);
      }

      if (HWY_UNLIKELY(!AllFalse(d, st.Compare(d, pivot, last)))) {
        if constexpr (VQSORT_PRINT >= 2) {
          fprintf(stderr, "Stopped scanning at end of group %zu\n",
                  i + lanes_per_group);
        }
        return true;
      }
    }
  }
  // Whole vectors, no unrolling
  for (; i <= num - N; i += N) {
    const Vec<D> curr = LoadU(d, keys + i);
    if (HWY_UNLIKELY(!AllFalse(d, st.Compare(d, pivot, curr)))) {
      if constexpr (VQSORT_PRINT >= 2) {
        fprintf(stderr, "Stopped scanning at %zu\n", i);
      }
      return true;
    }
  }
  // If there are remainders, re-check the last whole vector.
  if (HWY_LIKELY(i != num)) {
    const Vec<D> curr = LoadU(d, keys + num - N);
    if (HWY_UNLIKELY(!AllFalse(d, st.Compare(d, pivot, curr)))) {
      if constexpr (VQSORT_PRINT >= 2) {
        fprintf(stderr, "Stopped scanning at last %zu\n", num - N);
      }
      return true;
    }
  }

  return false;  // pivot is the last
}

// Returns pivot chosen from `keys[0, num)`. It will never be the largest key
// (thus the right partition will never be empty).
template <class D, class Traits, typename T>
HWY_INLINE Vec<D> ChoosePivotForEqualSamples(D d, Traits st,
                                             T* HWY_RESTRICT keys, size_t num,
                                             T* HWY_RESTRICT samples,
                                             Vec<D> second, Vec<D> third,
                                             PivotResult& result) {
  const Vec<D> pivot = st.SetKey(d, samples);  // the single unique sample

  // Early out for mostly-0 arrays, where pivot is often FirstValue.
  if (HWY_UNLIKELY(AllTrue(d, st.EqualKeys(d, pivot, st.FirstValue(d))))) {
    result = PivotResult::kIsFirst;
    if constexpr (VQSORT_PRINT >= 2) {
      fprintf(stderr, "Pivot equals first possible value\n");
    }
    return pivot;
  }
  if (HWY_UNLIKELY(AllTrue(d, st.EqualKeys(d, pivot, st.LastValue(d))))) {
    if constexpr (VQSORT_PRINT >= 2) {
      fprintf(stderr, "Pivot equals last possible value\n");
    }
    result = PivotResult::kWasLast;
    return st.PrevValue(d, pivot);
  }

  // If key-value, we didn't run PartitionIfTwo* and thus `third` is unknown and
  // cannot be used.
  if (st.IsKV()) {
    // If true, pivot is either middle or last.
    const bool before = !AllFalse(d, st.Compare(d, second, pivot));
    if (HWY_UNLIKELY(before)) {
      // Not last, so middle.
      if (HWY_UNLIKELY(ExistsAnyAfter(d, st, keys, num, pivot))) {
        result = PivotResult::kNormal;
        return pivot;
      }

      // We didn't find anything after pivot, so it is the last. Because keys
      // equal to the pivot go to the left partition, the right partition would
      // be empty and Partition will not have changed anything. Instead use the
      // previous value in sort order, which is not necessarily an actual key.
      result = PivotResult::kWasLast;
      return st.PrevValue(d, pivot);
    }

    // Otherwise, pivot is first or middle. Rule out it being first:
    if (HWY_UNLIKELY(ExistsAnyBefore(d, st, keys, num, pivot))) {
      result = PivotResult::kNormal;
      return pivot;
    }
    // It is first: fall through to shared code below.
  } else {
    // Check if pivot is between two known values. If so, it is not the first
    // nor the last and we can avoid scanning.
    st.Sort2(d, second, third);
    // A third bit pattern can be the opposite sign of a zero second key.
    HWY_DASSERT(AllTrue(d, st.Compare(d, second, third)) ||
                (IsFloat<T>() && AllTrue(d, Eq(second, Zero(d))) &&
                 AllTrue(d, Eq(third, Zero(d)))));
    const bool before = !AllFalse(d, st.Compare(d, second, pivot));
    const bool after = !AllFalse(d, st.Compare(d, pivot, third));
    // AllEqual found a second key that compares unequal to the pivot.
    HWY_DASSERT(before || after);
    if (HWY_UNLIKELY(before)) {
      // Neither first nor last.
      if (HWY_UNLIKELY(after || ExistsAnyAfter(d, st, keys, num, pivot))) {
        result = PivotResult::kNormal;
        return pivot;
      }

      // We didn't find anything after pivot, so it is the last. Because keys
      // equal to the pivot go to the left partition, the right partition would
      // be empty and Partition will not have changed anything. Instead use the
      // previous value in sort order, which is not necessarily an actual key.
      result = PivotResult::kWasLast;
      return st.PrevValue(d, pivot);
    }

    // Has after, and we found one before: in the middle.
    if (HWY_UNLIKELY(ExistsAnyBefore(d, st, keys, num, pivot))) {
      result = PivotResult::kNormal;
      return pivot;
    }
  }

  // Pivot is first. We could consider a special partition mode that only
  // reads from and writes to the right side, and later fills in the left
  // side, which we know is equal to the pivot. However, that leads to more
  // cache misses if the array is large, and doesn't save much, hence is a
  // net loss.
  result = PivotResult::kIsFirst;
  return pivot;
}

// ------------------------------ Quicksort recursion

enum class RecurseMode {
  kSort,    // Sort mode.
  kSelect,  // Select mode.
            // The element pointed at by nth is changed to whatever element
            // would occur in that position if [first, last) were sorted. All of
            // the elements before this new nth element are less than or equal
            // to the elements after the new nth element.
  kLooseSelect,  // Loose select mode.
                 // The first n elements will contain the n smallest elements in
                 // unspecified order
};

template <class D, class Traits, typename T>
HWY_NOINLINE void PrintMinMax(D d, Traits st, const T* HWY_RESTRICT keys,
                              size_t num, T* HWY_RESTRICT buf) {
  if constexpr (VQSORT_PRINT >= 2) {
    const size_t N = Lanes(d);
    if (num < N) return;

    Vec<D> first = st.LastValue(d);
    Vec<D> last = st.FirstValue(d);

    size_t i = 0;
    for (; i <= num - N; i += N) {
      const Vec<D> v = LoadU(d, keys + i);
      first = st.First(d, v, first);
      last = st.Last(d, v, last);
    }
    if (HWY_LIKELY(i != num)) {
      HWY_DASSERT(num >= N);  // See HandleSpecialCases
      const Vec<D> v = LoadU(d, keys + num - N);
      first = st.First(d, v, first);
      last = st.Last(d, v, last);
    }

    first = st.FirstOfLanes(d, first, buf);
    last = st.LastOfLanes(d, last, buf);
    MaybePrintVector(d, "first", first, 0, st.LanesPerKey());
    MaybePrintVector(d, "last", last, 0, st.LanesPerKey());
  }
}

// Returns true if the concentrated samples in `buf` have at most 1 inversion,
// indicating ordered or sorted-block input.
template <class Traits, typename T>
HWY_INLINE bool SampleIsPresorted(Traits st, const T* HWY_RESTRICT buf) {
  constexpr size_t kSampleLanes = Constants::SampleLanes<T>();
  constexpr size_t N1 = st.LanesPerKey();
  size_t inversions = 0;
  HWY_UNROLL(1)
  for (size_t i = 0; i + N1 < kSampleLanes; i += N1) {
    inversions += st.Compare1(buf + i + N1, buf + i);
  }
  return inversions <= 1;
}

// Returns true if `keys[0, num)` is already sorted according to `st.Compare`.
template <class D, class Traits, typename T>
HWY_INLINE bool IsAlreadySorted(D d, Traits st, const T* HWY_RESTRICT keys,
                                size_t num) {
  constexpr size_t N1 = st.LanesPerKey();
  const size_t N = Lanes(d);
  HWY_DASSERT(num >= N + N1);

  size_t i = 0;
  for (; i <= num - N - N1; i += N) {
    const auto bad =
        st.Compare(d, LoadU(d, keys + i + N1), LoadU(d, keys + i));
    if (HWY_UNLIKELY(!AllFalse(d, bad))) return false;
  }
  if (HWY_LIKELY(i != num - N1)) {
    const auto bad = st.Compare(d, LoadU(d, keys + num - N),
                                LoadU(d, keys + num - N - N1));
    if (HWY_UNLIKELY(!AllFalse(d, bad))) return false;
  }
  return true;
}

// Returns true if `keys` is already partitioned at rank `k`.
template <class Traits, typename T>
HWY_INLINE bool IsAlreadyPartitioned(Traits st, const T* HWY_RESTRICT keys,
                                     size_t num, size_t k) {
  constexpr size_t N1 = st.LanesPerKey();
  if (num <= N1 || k >= num) return true;
  const T* const pivot = keys + k;

  for (size_t i = 0; i < k; i += N1) {
    if (st.Compare1(pivot, keys + i)) {
      return false;
    }
  }
  for (size_t i = k + N1; i < num; i += N1) {
    if (st.Compare1(keys + i, pivot)) {
      return false;
    }
  }
  return true;
}

template <class Traits, typename T>
HWY_NOINLINE void MedianOf3InPlace(Traits st, T* HWY_RESTRICT a,
                                   T* HWY_RESTRICT b, T* HWY_RESTRICT c) {
  if (st.Compare1(b, a)) st.Swap(a, b);
  if (st.Compare1(c, b)) {
    st.Swap(b, c);
    if (st.Compare1(b, a)) st.Swap(a, b);
  }
}

// Scalar introsort/introselect fallback for near-sorted inputs on narrow vector targets.
// If k == ~size_t{0}, sorts the entire range; otherwise selects the k-th element.
template <class D, class Traits, typename T>
HWY_NOINLINE void ScalarSortOrSelect(D d, Traits st, T* HWY_RESTRICT keys,
                                     size_t num, T* HWY_RESTRICT buf,
                                     size_t max_depth,
                                     size_t k = ~size_t{0}) {
  constexpr size_t N1 = st.LanesPerKey();
  const size_t base_case_num = Constants::BaseCaseNumLanes(Lanes(d));
  while (num > base_case_num) {
    if (max_depth == 0) {
      if (k == ~size_t{0}) {
        HeapSort(st, keys, num);
      } else {
        HeapSelect(st, keys, num, k);
      }
      return;
    }
    --max_depth;

    const size_t mid = (num / (2 * N1)) * N1;
    MedianOf3InPlace(st, keys, keys + mid, keys + num - N1);

    HWY_ALIGN T pivot[2];
    for (size_t p = 0; p < N1; ++p) pivot[p] = keys[mid + p];

    size_t i = 0;
    size_t j = num - N1;
    while (true) {
      while (i < num - N1 && st.Compare1(keys + i, pivot)) i += N1;
      while (j > 0 && st.Compare1(pivot, keys + j)) j -= N1;
      if (i >= j) break;
      st.Swap(keys + i, keys + j);
      i += N1;
      if (j < N1) break;
      j -= N1;
    }

    size_t split = (i == j) ? i + N1 : i;
    if (split == 0) split = N1;
    if (split >= num) split = num - N1;

    if (k == ~size_t{0}) {
      if (split < num - split) {
        ScalarSortOrSelect(d, st, keys, split, buf, max_depth, k);
        keys += split;
        num -= split;
      } else {
        ScalarSortOrSelect(d, st, keys + split, num - split, buf, max_depth, k);
        num = split;
      }
    } else {
      if (k < split) {
        num = split;
      } else {
        keys += split;
        num -= split;
        k -= split;
      }
    }
  }
  BaseCase(d, st, keys, num, buf);
}

#if HWY_MIN_BYTES <= 16
template <class D, class Traits, typename T>
HWY_NOINLINE bool TryPresortedSlow(D d, Traits st, T* HWY_RESTRICT keys,
                                   size_t num, T* HWY_RESTRICT buf,
                                   size_t remaining_levels, size_t k) {
  if (HWY_UNLIKELY(SampleIsPresorted(st, buf))) {
    if (IsAlreadySorted(d, st, keys, num)) {
      return true;
    }
    if (k != ~size_t{0} && IsAlreadyPartitioned(st, keys, num, k)) {
      return true;
    }
    ScalarSortOrSelect(d, st, keys, num, buf, remaining_levels, k);
    return true;
  }
  return false;
}
#endif  // HWY_MIN_BYTES <= 16

// Returns true if presortedness was detected and the input was handled
// (either already sorted/partitioned, or finished via scalar fallback).
template <class D, class Traits, typename T>
HWY_INLINE bool TryPresorted(D d, Traits st, T* HWY_RESTRICT keys, size_t num,
                             T* HWY_RESTRICT buf, size_t remaining_levels,
                             size_t k = ~size_t{0}) {
#if HWY_MIN_BYTES <= 16
  constexpr bool kNarrowVector =
      (sizeof(T) >= 4) && (MaxLanes(d) / st.LanesPerKey() <= 4);
  HWY_IF_CONSTEXPR(kNarrowVector) {
    if (HWY_UNLIKELY(remaining_levels >= 49)) {
      return TryPresortedSlow(d, st, keys, num, buf, remaining_levels, k);
    }
  }
#endif  // HWY_MIN_BYTES <= 16
  (void)d;
  (void)st;
  (void)keys;
  (void)num;
  (void)buf;
  (void)remaining_levels;
  (void)k;
  return false;
}

// Cheap pivot for small subarrays: the median of three medians of three keys
// spread evenly across `keys`. Returns false if all three medians are equal, so
// the caller samples as usual; else sets min <= pivot < max of the medians.
template <class D, class Traits, typename T>
HWY_NOINLINE bool TrySmallPivot(D d, Traits st, const T* HWY_RESTRICT keys,
                                size_t num, T* HWY_RESTRICT buf,
                                Vec<D>& pivot) {
  constexpr size_t kLanesPerKey = st.LanesPerKey();
  const CappedTag<T, kLanesPerKey> d1;
  // Distance between samples, rounded down to a whole key.
  const size_t stride = ((num - kLanesPerKey) >> 3) & ~(kLanesPerKey - 1);
  auto v0 = MedianOf3(st, LoadU(d1, keys), LoadU(d1, keys + 3 * stride),
                      LoadU(d1, keys + 6 * stride));
  auto v1 =
      MedianOf3(st, LoadU(d1, keys + stride), LoadU(d1, keys + 4 * stride),
                LoadU(d1, keys + 7 * stride));
  auto v2 =
      MedianOf3(st, LoadU(d1, keys + 2 * stride), LoadU(d1, keys + 5 * stride),
                LoadU(d1, keys + num - kLanesPerKey));
  st.Sort2(d1, v0, v2);
  st.Sort2(d1, v0, v1);
  st.Sort2(d1, v1, v2);
  if (HWY_UNLIKELY(!AllTrue(d1, st.Compare(d1, v0, v2)))) return false;
  Store(IfThenElse(st.Compare(d1, v1, v2), v1, v0), d1, buf);
  pivot = st.SetKey(d, buf);
  return true;
}

template <RecurseMode mode, class D, class Traits, typename T>
HWY_NOINLINE void Recurse(D d, Traits st, T* HWY_RESTRICT keys,
                          const size_t num, T* HWY_RESTRICT buf,
                          uint64_t* HWY_RESTRICT state,
                          const size_t remaining_levels, const size_t k = 0) {
  HWY_DASSERT(num != 0);

  const size_t N = Lanes(d);
  const size_t base_case_num = Constants::BaseCaseNumLanes(N);
  if (HWY_UNLIKELY(num <= base_case_num)) {
    BaseCase(d, st, keys, num, buf);
    return;
  }

  // Move after BaseCase so we skip printing for small subarrays.
  if constexpr (VQSORT_PRINT >= 1) {
    fprintf(stderr, "\n\n=== Recurse depth=%zu len=%zu k=%zu\n",
            remaining_levels, num, k);
    PrintMinMax(d, st, keys, num, buf);
  }

  Vec<D> pivot;
  PivotResult result = PivotResult::kNormal;
  if (num > 8 * base_case_num || !TrySmallPivot(d, st, keys, num, buf, pivot)) {
    DrawSamples(d, st, keys, num, buf, state);

    if (HWY_UNLIKELY(UnsortedSampleEqual(d, st, buf))) {
      pivot = st.SetKey(d, buf);
      size_t idx_second = 0;
      if (HWY_UNLIKELY(AllEqual(d, st, pivot, keys, num, &idx_second))) {
        return;
      }
      HWY_DASSERT(idx_second % st.LanesPerKey() == 0);
      // Must capture the value before PartitionIfTwoKeys may overwrite it.
      const Vec<D> second = st.SetKey(d, keys + idx_second);
      MaybePrintVector(d, "pivot", pivot, 0, st.LanesPerKey());
      MaybePrintVector(d, "second", second, 0, st.LanesPerKey());

      Vec<D> third = Zero(d);
      // Not supported for key-value types because two 'keys' may be equivalent
      // but not interchangeable (their values may differ).
      if (HWY_UNLIKELY(!st.IsKV() &&
                       PartitionIfTwoKeys(d, st, pivot, keys, num, idx_second,
                                          second, third, buf))) {
        return;  // Done, skip recursion because each side has all-equal keys.
      }

      // We can no longer start scanning from idx_second because
      // PartitionIfTwoKeys may have reordered keys.
      pivot = ChoosePivotForEqualSamples(d, st, keys, num, buf, second, third,
                                         result);
      // If kNormal, `pivot` is very common but not the first/last. It is
      // tempting to do a 3-way partition (to avoid moving the =pivot keys a
      // second time), but that is a net loss due to the extra comparisons.
    } else {
      if (TryPresorted(d, st, keys, num, buf, remaining_levels,
                       mode == RecurseMode::kSort ? ~size_t{0} : k)) {
        return;
      }

      SortSamples(d, st, buf);

      // Not supported for key-value types because two 'keys' may be equivalent
      // but not interchangeable (their values may differ).
      if (HWY_UNLIKELY(!st.IsKV() &&
                       PartitionIfTwoSamples(d, st, keys, num, buf))) {
        return;
      }

      pivot = ChoosePivotByRank(d, st, buf);
    }
  }

  // Too many recursions. This is unlikely to happen because we select pivots
  // from large (though still O(1)) samples.
  if (HWY_UNLIKELY(remaining_levels == 0)) {
    if constexpr (VQSORT_PRINT >= 1) {
      fprintf(stderr, "HeapSort reached, size=%zu\n", num);
    }
    HeapSort(st, keys, num);  // Slow but N*logN.
    return;
  }

  const size_t bound = Partition(d, st, keys, num, pivot, buf);
  if constexpr (VQSORT_PRINT >= 2) {
    fprintf(stderr, "bound %zu num %zu result %s\n", bound, num,
            PivotResultString(result));
  }
  // The left partition is not empty because the pivot is usually one of the
  // keys. Exception: if kWasLast, we set pivot to PrevValue(pivot), but we
  // still have at least one value <= pivot because AllEqual ruled out the case
  // of only one unique value. Note that for floating-point, PrevValue can
  // return the same value (for -inf inputs), but that would just mean the
  // pivot is again one of the keys.
  using Order = typename Traits::Order;
  (void)Order::IsAscending();
  HWY_DASSERT_M(bound != 0,
                (Order::IsAscending() ? "Ascending" : "Descending"));
  // ChoosePivot* ensure pivot != last, so the right partition is never empty
  // except in the rare case of the pivot matching the last-in-sort-order value,
  // which implies we anyway skip the right partition due to kWasLast.
  HWY_DASSERT(bound != num || result == PivotResult::kWasLast);

  HWY_IF_CONSTEXPR(mode == RecurseMode::kSelect) {
    if (HWY_LIKELY(result != PivotResult::kIsFirst) && k < bound) {
      Recurse<RecurseMode::kSelect>(d, st, keys, bound, buf, state,
                                    remaining_levels - 1, k);
    } else if (HWY_LIKELY(result != PivotResult::kWasLast) && k >= bound) {
      Recurse<RecurseMode::kSelect>(d, st, keys + bound, num - bound, buf,
                                    state, remaining_levels - 1, k - bound);
    }
  }
  HWY_IF_CONSTEXPR(mode == RecurseMode::kSort) {
    if (HWY_LIKELY(result != PivotResult::kIsFirst)) {
      Recurse<RecurseMode::kSort>(d, st, keys, bound, buf, state,
                                  remaining_levels - 1);
    }
    if (HWY_LIKELY(result != PivotResult::kWasLast)) {
      Recurse<RecurseMode::kSort>(d, st, keys + bound, num - bound, buf, state,
                                  remaining_levels - 1);
    }
  }
}

// Returns true if sorting is finished.
template <class D, class Traits, typename T>
HWY_INLINE bool HandleSpecialCases(D d, Traits st, T* HWY_RESTRICT keys,
                                   size_t num, T* HWY_RESTRICT buf) {
  const size_t N = Lanes(d);
  const size_t base_case_num = Constants::BaseCaseNumLanes(N);

  // Recurse will also check this, but doing so here first avoids setting up
  // the random generator state.
  if (HWY_UNLIKELY(num <= base_case_num)) {
    if constexpr (VQSORT_PRINT >= 1) {
      fprintf(stderr, "Special-casing small, %zu lanes\n", num);
    }
    BaseCase(d, st, keys, num, buf);
    return true;
  }

  // 128-bit keys require vectors with at least two u64 lanes, which is always
  // the case unless `d` requests partial vectors (e.g. fraction = 1/2) AND the
  // hardware vector width is less than 128bit / fraction.
  const bool partial_128 = !IsFull(d) && N < 2 && st.Is128();
  // Partition assumes its input is at least two vectors. If vectors are huge,
  // base_case_num may actually be smaller. If so, which is only possible on
  // RVV, pass a capped or partial d (LMUL < 1). Use HWY_MAX_BYTES instead of
  // HWY_LANES to account for the largest possible LMUL.
  constexpr bool kPotentiallyHuge =
      HWY_MAX_BYTES / sizeof(T) > Constants::kMaxRows * Constants::kMaxCols;
  const bool huge_vec = kPotentiallyHuge && (2 * N > base_case_num);
  if (partial_128 || huge_vec) {
    if constexpr (VQSORT_PRINT >= 1) {
      HWY_WARN("using slow HeapSort: partial %d huge %d\n", partial_128,
               huge_vec);
    }
    HeapSort(st, keys, num);
    return true;
  }

  // We could also check for already sorted/reverse/equal, but that's probably
  // counterproductive if vqsort is used as a base case.

  return false;  // not finished sorting
}

#endif  // VQSORT_ENABLED

template <class D, class Traits, typename T, HWY_IF_FLOAT(T)>
HWY_INLINE size_t CountAndReplaceNaN(D d, Traits st, T* HWY_RESTRICT keys,
                                     size_t num) {
  const size_t N = Lanes(d);
  // Will be sorted to the back of the array.
  const Vec<D> sentinel = st.LastValue(d);
  size_t num_nan = 0;
  size_t i = 0;
  if (num >= N) {
    for (; i <= num - N; i += N) {
      const Mask<D> is_nan = IsNaN(LoadU(d, keys + i));
      BlendedStore(sentinel, is_nan, d, keys + i);
      num_nan += CountTrue(d, is_nan);
    }
  }

  const size_t remaining = num - i;
  HWY_DASSERT(remaining < N);
  const Vec<D> v = LoadN(d, keys + i, remaining);
  const Mask<D> is_nan = IsNaN(v);
  StoreN(IfThenElse(is_nan, sentinel, v), d, keys + i, remaining);
  num_nan += CountTrue(d, is_nan);
  return num_nan;
}

// IsNaN is not implemented for non-float, so skip it.
template <class D, class Traits, typename T, HWY_IF_NOT_FLOAT(T)>
HWY_INLINE size_t CountAndReplaceNaN(D, Traits, T* HWY_RESTRICT, size_t) {
  return 0;
}

// Compacts non-NaN keys to the front, fills the tail with canonical NaN, and
// returns the NaN count; Select/PartialSort then operate on keys[0, num-num_nan).
// Detecting NaN by IsNaN avoids the CountAndReplaceNaN sentinel, whose value
// (+inf when ascending) is indistinguishable from real +inf after a partial op.
// In-place CompressStore is safe (the write cursor never overtakes the reader,
// as in StoreLeftRight); slots past it are cleared by the Fill.
template <class D, class Traits, typename T, HWY_IF_FLOAT(T)>
HWY_INLINE size_t PartitionNaNToBack(D d, Traits, T* HWY_RESTRICT keys,
                                     size_t num) {
  const size_t N = Lanes(d);
  size_t w = 0, i = 0;
  if (num >= 2 * N) {
    // Skip stores until the first vector containing a NaN.
    for (; i <= num - 2 * N; i += 2 * N) {
      const Vec<D> v0 = LoadU(d, keys + i);
      const Vec<D> v1 = LoadU(d, keys + i + N);
      if (HWY_UNLIKELY(!AllFalse(d, IsEitherNaN(v0, v1)))) break;
    }
  }
  if (num >= N) {
    for (; i <= num - N; i += N) {
      if (HWY_UNLIKELY(!AllFalse(d, IsNaN(LoadU(d, keys + i))))) break;
    }
    w = i;

    for (; i <= num - N; i += N) {
      const Vec<D> v = LoadU(d, keys + i);
      w += CompressStore(v, Not(IsNaN(v)), d, keys + w);
    }
  }
  const size_t remaining = num - i;
  if (remaining != 0) {
    const Vec<D> v = LoadN(d, keys + i, remaining);  // pads with non-NaN zero
    const Mask<D> is_nan = IsNaN(v);
    if (w == i && AllFalse(d, is_nan)) return 0;
    const Mask<D> keep = AndNot(is_nan, FirstN(d, remaining));
    const size_t count = CountTrue(d, keep);
    StoreN(Compress(v, keep), d, keys + w, count);
    w += count;
  }
  Fill(d, ScalarNaN<T>(), num - w, keys + w);
  return num - w;
}

// IsNaN is not implemented for non-float, so this is a no-op there.
template <class D, class Traits, typename T, HWY_IF_NOT_FLOAT(T)>
HWY_INLINE size_t PartitionNaNToBack(D, Traits, T* HWY_RESTRICT, size_t) {
  return 0;
}

}  // namespace detail

// Old interface with user-specified buffer, retained for compatibility. Called
// by the newer overload below. `buf` must be vector-aligned and hold at least
// SortConstants::BufBytes(HWY_MAX_BYTES, st.LanesPerKey()).
template <class D, class Traits, typename T>
void Sort(D d, Traits st, T* HWY_RESTRICT keys, const size_t num,
          T* HWY_RESTRICT buf) {
  if constexpr (VQSORT_PRINT >= 1) {
    fprintf(stderr, "=============== Sort %s num=%zu, vec bytes=%zu\n",
            st.KeyString(), num, sizeof(T) * Lanes(d));
  }

#if HWY_MAX_BYTES > 64
  // sorting_networks-inl and traits assume no more than 512 bit vectors.
  if (HWY_UNLIKELY(Lanes(d) > 64 / sizeof(T))) {
    return Sort(CappedTag<T, 64 / sizeof(T)>(), st, keys, num, buf);
  }
#endif  // HWY_MAX_BYTES > 64

  const size_t num_nan = detail::CountAndReplaceNaN(d, st, keys, num);

#if VQSORT_ENABLED || HWY_IDE
  if (!detail::HandleSpecialCases(d, st, keys, num, buf)) {
    uint64_t* HWY_RESTRICT state = hwy::detail::GetGeneratorStateStatic();
    // Introspection: switch to worst-case N*logN heapsort after this many.
    // Should never be reached, so computing log2 exactly does not help.
    const size_t max_levels = 50;
    detail::Recurse<detail::RecurseMode::kSort>(d, st, keys, num, buf, state,
                                                max_levels);
  }
#else   // !VQSORT_ENABLED
  (void)d;
  (void)buf;
  if constexpr (VQSORT_PRINT >= 1) {
    HWY_WARN("using slow HeapSort because vqsort disabled\n");
  }
  detail::HeapSort(st, keys, num);
#endif  // VQSORT_ENABLED

  if constexpr (IsFloat<T>()) {
    if (num_nan != 0) {
      Fill(d, ScalarNaN<T>(), num_nan, keys + num - num_nan);
    }
  }
}

template <class D, class Traits, typename T>
void PartialSort(D d, Traits st, T* HWY_RESTRICT keys, size_t num, size_t k,
                 T* HWY_RESTRICT buf) {
  if constexpr (VQSORT_PRINT >= 1) {
    fprintf(stderr,
            "=============== PartialSort %s num=%zu, k=%zu vec bytes=%zu\n",
            st.KeyString(), num, k, sizeof(T) * Lanes(d));
  }
  HWY_DASSERT(k <= num);

#if HWY_MAX_BYTES > 64
  // sorting_networks-inl and traits assume no more than 512 bit vectors.
  if (HWY_UNLIKELY(Lanes(d) > 64 / sizeof(T))) {
    return PartialSort(CappedTag<T, 64 / sizeof(T)>(), st, keys, num, k, buf);
  }
#endif  // HWY_MAX_BYTES > 64

  // Move NaNs to the back and operate on the non-NaN prefix; k past num_valid
  // lands in the (already-ordered) NaN region, so clamp the range to num_valid.
  const size_t num_valid = num - detail::PartitionNaNToBack(d, st, keys, num);
  const size_t k_valid = (k < num_valid) ? k : num_valid;
  if (k_valid == 0) return;

#if VQSORT_ENABLED || HWY_IDE
  if (!detail::HandleSpecialCases(d, st, keys, num_valid, buf)) {  // TODO
    uint64_t* HWY_RESTRICT state = hwy::detail::GetGeneratorStateStatic();
    // Introspection: switch to worst-case N*logN heapsort after this many.
    // Should never be reached, so computing log2 exactly does not help.
    const size_t max_levels = 50;
    // k_valid == num_valid selects all elements (a no-op); skip, as Select
    // requires k < num.
    if (k_valid < num_valid) {
      detail::Recurse<detail::RecurseMode::kSelect>(d, st, keys, num_valid, buf,
                                                    state, max_levels, k_valid);
    }
    detail::Recurse<detail::RecurseMode::kSort>(d, st, keys, k_valid, buf, state,
                                                max_levels);
  }
#else   // !VQSORT_ENABLED
  (void)d;
  (void)buf;
  if constexpr (VQSORT_PRINT >= 1) {
    HWY_WARN("using slow HeapSort because vqsort disabled\n");
  }
  detail::HeapPartialSort(st, keys, num_valid, k_valid);
#endif  // VQSORT_ENABLED
}

template <class D, class Traits, typename T>
void Select(D d, Traits st, T* HWY_RESTRICT keys, const size_t num,
            const size_t k, T* HWY_RESTRICT buf) {
  if constexpr (VQSORT_PRINT >= 1) {
    fprintf(stderr, "=============== Select %s num=%zu, k=%zu vec bytes=%zu\n",
            st.KeyString(), num, k, sizeof(T) * Lanes(d));
  }
  HWY_DASSERT(k < num);

#if HWY_MAX_BYTES > 64
  // sorting_networks-inl and traits assume no more than 512 bit vectors.
  if (HWY_UNLIKELY(Lanes(d) > 64 / sizeof(T))) {
    return Select(CappedTag<T, 64 / sizeof(T)>(), st, keys, num, k, buf);
  }
#endif  // HWY_MAX_BYTES > 64

  // Move NaNs to the back and select over the non-NaN prefix; if k is in the
  // NaN region the postcondition already holds (non-NaN all precede NaN).
  const size_t num_valid = num - detail::PartitionNaNToBack(d, st, keys, num);
  if (k >= num_valid) return;

#if VQSORT_ENABLED || HWY_IDE
  if (!detail::HandleSpecialCases(d, st, keys, num_valid, buf)) {  // TODO
    uint64_t* HWY_RESTRICT state = hwy::detail::GetGeneratorStateStatic();
    // Introspection: switch to worst-case N*logN heapsort after this many.
    // Should never be reached, so computing log2 exactly does not help.
    const size_t max_levels = 50;
    detail::Recurse<detail::RecurseMode::kSelect>(d, st, keys, num_valid, buf,
                                                  state, max_levels, k);
  }
#else   // !VQSORT_ENABLED
  (void)d;
  (void)buf;
  if constexpr (VQSORT_PRINT >= 1) {
    HWY_WARN("using slow HeapSort because vqsort disabled\n");
  }
  detail::HeapSelect(st, keys, num_valid, k);
#endif  // VQSORT_ENABLED
}

// Sorts `keys[0..num-1]` according to the order defined by `st.Compare`.
// In-place i.e. O(1) additional storage. Worst-case N*logN comparisons.
// Non-stable (order of equal keys may change), except for the common case where
// the upper bits of T are the key, and the lower bits are a sequential or at
// least unique ID. Any NaN will be moved to the back of the array and replaced
// with the canonical NaN(d).
// There is no upper limit on `num`, but note that pivots may be chosen by
// sampling only from the first 256 GiB.
//
// `d` is typically SortTag<T> (chooses between full and partial vectors).
// `st` is SharedTraits<Traits*<Order*>>. This abstraction layer bridges
//   differences in sort order and single-lane vs 128-bit keys.
// `num` is in units of `T`, not keys!
template <class D, class Traits, typename T>
HWY_API void Sort(D d, Traits st, T* HWY_RESTRICT keys, const size_t num) {
  HWY_ALIGN T buf[SortConstants::BufBytes<T>(HWY_MAX_BYTES) / sizeof(T)];
  Sort(d, st, keys, num, buf);
}

// Rearranges elements such that the range [0, k) contains the sorted first `k`
// elements in the range [0, n) ordered by `st.Compare`. See also the comment
// for `Sort()`; note that `num` and `k` are in units of `T`, not keys!
template <class D, class Traits, typename T>
HWY_API void PartialSort(D d, Traits st, T* HWY_RESTRICT keys, const size_t num,
                         const size_t k) {
  HWY_ALIGN T buf[SortConstants::BufBytes<T>(HWY_MAX_BYTES) / sizeof(T)];
  PartialSort(d, st, keys, num, k, buf);
}

// Reorders `keys[0..num-1]` such that `keys+k` is the k-th element if keys was
// sorted by `st.Compare`, and all of the elements before it are ordered
// by `st.Compare` relative to `keys[k]`. See also the comment for `Sort()`;
// note that `num` and `k` are in units of `T`, not keys!
template <class D, class Traits, typename T>
HWY_API void Select(D d, Traits st, T* HWY_RESTRICT keys, const size_t num,
                    const size_t k) {
  HWY_ALIGN T buf[SortConstants::BufBytes<T>(HWY_MAX_BYTES) / sizeof(T)];
  Select(d, st, keys, num, k, buf);
}

// Translates Key and Order (SortAscending or SortDescending) to SharedTraits.
namespace detail {

// Primary template for built-in key types = lane type.
template <typename Key>
struct KeyAdapter {
  template <class Order>
  using Traits = TraitsLane<
      hwy::If<Order::IsAscending(), OrderAscending<Key>, OrderDescending<Key>>>;
};

template <>
struct KeyAdapter<hwy::K32V32> {
  template <class Order>
  using Traits = TraitsLane<
      hwy::If<Order::IsAscending(), OrderAscendingKV64, OrderDescendingKV64>>;
};

// 128-bit keys require 128-bit SIMD.
#if HWY_TARGET != HWY_SCALAR

template <>
struct KeyAdapter<hwy::K64V64> {
  template <class Order>
  using Traits = Traits128<
      hwy::If<Order::IsAscending(), OrderAscendingKV128, OrderDescendingKV128>>;
};

template <>
struct KeyAdapter<hwy::uint128_t> {
  template <class Order>
  using Traits = Traits128<
      hwy::If<Order::IsAscending(), OrderAscending128, OrderDescending128>>;
};

#endif  // HWY_TARGET != HWY_SCALAR

template <typename Key, class Order>
using MakeTraits =
    SharedTraits<typename KeyAdapter<Key>::template Traits<Order>>;

}  // namespace detail

// Simpler interface matching VQSort(), but without dynamic dispatch. Uses the
// instructions available in the current target (HWY_NAMESPACE). Supported key
// types: 16-64 bit unsigned/signed/floating-point (but float16/64 only #if
// HWY_HAVE_FLOAT16/64), uint128_t, K64V64, K32V32. Note that `num`, and for
// VQPartialSortStatic/VQSelectStatic also `k`, are in units of *keys*, whereas
// for all functions above this point, they are in units of `T`. Order is either
// SortAscending or SortDescending.
template <typename Key, class Order>
void VQSortStatic(Key* HWY_RESTRICT keys, const size_t num_keys, Order) {
  const detail::MakeTraits<Key, Order> st;
  using LaneType = typename decltype(st)::LaneType;
  const SortTag<LaneType> d;
  Sort(d, st, reinterpret_cast<LaneType*>(keys), num_keys * st.LanesPerKey());
}

template <typename Key, class Order>
void VQPartialSortStatic(Key* HWY_RESTRICT keys, const size_t num_keys,
                         const size_t k_keys, Order) {
  const detail::MakeTraits<Key, Order> st;
  using LaneType = typename decltype(st)::LaneType;
  const SortTag<LaneType> d;
  PartialSort(d, st, reinterpret_cast<LaneType*>(keys),
              num_keys * st.LanesPerKey(), k_keys * st.LanesPerKey());
}

template <typename Key, class Order>
void VQSelectStatic(Key* HWY_RESTRICT keys, const size_t num_keys,
                    const size_t k_keys, Order) {
  const detail::MakeTraits<Key, Order> st;
  using LaneType = typename decltype(st)::LaneType;
  const SortTag<LaneType> d;
  Select(d, st, reinterpret_cast<LaneType*>(keys), num_keys * st.LanesPerKey(),
         k_keys * st.LanesPerKey());
}

// NOLINTNEXTLINE(google-readability-namespace-comments)
}  // namespace HWY_NAMESPACE
}  // namespace hwy
HWY_AFTER_NAMESPACE();

#endif  // HIGHWAY_HWY_CONTRIB_SORT_VQSORT_TOGGLE
