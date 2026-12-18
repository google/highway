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

// Per-target
#if defined(HIGHWAY_HWY_CONTRIB_SORT_SORTING_NETWORKS_TOGGLE) == \
    defined(HWY_TARGET_TOGGLE)
#ifdef HIGHWAY_HWY_CONTRIB_SORT_SORTING_NETWORKS_TOGGLE
#undef HIGHWAY_HWY_CONTRIB_SORT_SORTING_NETWORKS_TOGGLE
#else
#define HIGHWAY_HWY_CONTRIB_SORT_SORTING_NETWORKS_TOGGLE
#endif

#include <stddef.h>

#include "hwy/contrib/sort/shared-inl.h"  // SortConstants
#include "hwy/highway.h"

HWY_BEFORE_NAMESPACE();
namespace hwy {
namespace HWY_NAMESPACE {
namespace detail {

#if VQSORT_ENABLED

using Constants = hwy::SortConstants;

// ------------------------------ SharedTraits

// Code shared between all traits. It's unclear whether these can profitably be
// specialized for Lane vs Block, or optimized like SortPairsDistance1 using
// Compare/DupOdd.
template <class Base>
struct SharedTraits : public Base {
  using SharedTraitsForSortingNetwork =
      SharedTraits<typename Base::TraitsForSortingNetwork>;

  // Conditionally swaps lane 0 with 2, 1 with 3 etc.
  template <class D>
  HWY_INLINE Vec<D> SortPairsDistance2(D d, Vec<D> v) const {
    const Base* base = static_cast<const Base*>(this);
    Vec<D> swapped = base->SwapAdjacentPairs(d, v);
    base->template Sort2<PairLayout::kMirrored>(d, v, swapped);
    return base->OddEvenPairs(d, swapped, v);
  }

  // Swaps with the vector formed by reversing contiguous groups of 8 keys.
  template <class D>
  HWY_INLINE Vec<D> SortPairsReverse8(D d, Vec<D> v) const {
    const Base* base = static_cast<const Base*>(this);
    Vec<D> swapped = base->ReverseKeys8(d, v);
    base->template Sort2<PairLayout::kMirrored>(d, v, swapped);
    return base->OddEvenQuads(d, swapped, v);
  }

  // Swaps with the vector formed by reversing contiguous groups of 8 keys.
  template <class D>
  HWY_INLINE Vec<D> SortPairsReverse16(D d, Vec<D> v) const {
    const Base* base = static_cast<const Base*>(this);
    static_assert(Constants::kMaxCols <= 16, "Need actual Reverse16");
    Vec<D> swapped = base->ReverseKeys(d, v);
    base->template Sort2<PairLayout::kMirrored>(d, v, swapped);
    return ConcatUpperLower(d, swapped, v);  // 8 = half of the vector
  }
};

// ------------------------------ Sorting network

// Sorting networks for independent columns in 2, 4 and 8 vectors from
// https://bertdobbelaere.github.io/sorting_networks.html.

template <class D, class Traits, class V = Vec<D>>
HWY_INLINE void Sort2(D d, Traits st, V& v0, V& v1) {
  st.Sort2(d, v0, v1);
}

template <class D, class Traits, class V = Vec<D>>
HWY_INLINE void Sort4(D d, Traits st, V& v0, V& v1, V& v2, V& v3) {
  st.Sort2(d, v0, v2);
  st.Sort2(d, v1, v3);
  st.Sort2(d, v0, v1);
  st.Sort2(d, v2, v3);
  st.Sort2(d, v1, v2);
}

template <class D, class Traits, class V = Vec<D>>
HWY_INLINE void Sort8(D d, Traits st, V& v0, V& v1, V& v2, V& v3, V& v4, V& v5,
                      V& v6, V& v7) {
  st.Sort2(d, v0, v2);
  st.Sort2(d, v1, v3);
  st.Sort2(d, v4, v6);
  st.Sort2(d, v5, v7);

  st.Sort2(d, v0, v4);
  st.Sort2(d, v1, v5);
  st.Sort2(d, v2, v6);
  st.Sort2(d, v3, v7);

  st.Sort2(d, v0, v1);
  st.Sort2(d, v2, v3);
  st.Sort2(d, v4, v5);
  st.Sort2(d, v6, v7);

  st.Sort2(d, v2, v4);
  st.Sort2(d, v3, v5);

  st.Sort2(d, v1, v4);
  st.Sort2(d, v3, v6);

  st.Sort2(d, v1, v2);
  st.Sort2(d, v3, v4);
  st.Sort2(d, v5, v6);
}

// (Green's irregular) sorting network for independent columns in 16 vectors.
template <class D, class Traits, class V = Vec<D>>
HWY_INLINE void Sort16(D d, Traits st, V& v0, V& v1, V& v2, V& v3, V& v4, V& v5,
                       V& v6, V& v7, V& v8, V& v9, V& va, V& vb, V& vc, V& vd,
                       V& ve, V& vf) {
  st.Sort2(d, v0, v1);
  st.Sort2(d, v2, v3);
  st.Sort2(d, v4, v5);
  st.Sort2(d, v6, v7);
  st.Sort2(d, v8, v9);
  st.Sort2(d, va, vb);
  st.Sort2(d, vc, vd);
  st.Sort2(d, ve, vf);
  st.Sort2(d, v0, v2);
  st.Sort2(d, v1, v3);
  st.Sort2(d, v4, v6);
  st.Sort2(d, v5, v7);
  st.Sort2(d, v8, va);
  st.Sort2(d, v9, vb);
  st.Sort2(d, vc, ve);
  st.Sort2(d, vd, vf);
  st.Sort2(d, v0, v4);
  st.Sort2(d, v1, v5);
  st.Sort2(d, v2, v6);
  st.Sort2(d, v3, v7);
  st.Sort2(d, v8, vc);
  st.Sort2(d, v9, vd);
  st.Sort2(d, va, ve);
  st.Sort2(d, vb, vf);
  st.Sort2(d, v0, v8);
  st.Sort2(d, v1, v9);
  st.Sort2(d, v2, va);
  st.Sort2(d, v3, vb);
  st.Sort2(d, v4, vc);
  st.Sort2(d, v5, vd);
  st.Sort2(d, v6, ve);
  st.Sort2(d, v7, vf);
  st.Sort2(d, v5, va);
  st.Sort2(d, v6, v9);
  st.Sort2(d, v3, vc);
  st.Sort2(d, v7, vb);
  st.Sort2(d, vd, ve);
  st.Sort2(d, v4, v8);
  st.Sort2(d, v1, v2);
  st.Sort2(d, v1, v4);
  st.Sort2(d, v7, vd);
  st.Sort2(d, v2, v8);
  st.Sort2(d, vb, ve);
  st.Sort2(d, v2, v4);
  st.Sort2(d, v5, v6);
  st.Sort2(d, v9, va);
  st.Sort2(d, vb, vd);
  st.Sort2(d, v3, v8);
  st.Sort2(d, v7, vc);
  st.Sort2(d, v3, v5);
  st.Sort2(d, v6, v8);
  st.Sort2(d, v7, v9);
  st.Sort2(d, va, vc);
  st.Sort2(d, v3, v4);
  st.Sort2(d, v5, v6);
  st.Sort2(d, v7, v8);
  st.Sort2(d, v9, va);
  st.Sort2(d, vb, vc);
  st.Sort2(d, v6, v7);
  st.Sort2(d, v8, v9);
}

// ------------------------------ Merging networks

// Blacher's hybrid bitonic/odd-even networks, generated by print_network.cc.
// For acceptable performance, these must be inlined, otherwise vectors are
// loaded from the stack. The kKeysPerVector allows calling from generic code
// but skipping the functions when vectors have too few lanes for
// st.SortPairsDistance1 to compile. `if constexpr` in the caller would also
// work, but is not available in C++11. We write out the (unused) argument types
// rather than `...` because GCC 9 (but not 10) fails to compile with `...`.
// TODO: use C++17.

template <size_t kKeysPerVector, class D, class Traits, class V,
          HWY_IF_LANES_LE(kKeysPerVector, 1)>
HWY_INLINE void Merge8x2(D, Traits, V, V, V, V, V, V, V, V) {}
template <size_t kKeysPerVector, class D, class Traits, class V,
          HWY_IF_LANES_LE(kKeysPerVector, 2)>
HWY_INLINE void Merge8x4(D, Traits, V, V, V, V, V, V, V, V) {}

template <size_t kKeysPerVector, class D, class Traits, class V,
          HWY_IF_LANES_LE(kKeysPerVector, 1)>
HWY_INLINE void Merge16x2(D, Traits, V, V, V, V, V, V, V, V, V, V, V, V, V, V,
                          V, V) {}
template <size_t kKeysPerVector, class D, class Traits, class V,
          HWY_IF_LANES_LE(kKeysPerVector, 2)>
HWY_INLINE void Merge16x4(D, Traits, V, V, V, V, V, V, V, V, V, V, V, V, V, V,
                          V, V) {}
template <size_t kKeysPerVector, class D, class Traits, class V,
          HWY_IF_LANES_LE(kKeysPerVector, 4)>
HWY_INLINE void Merge16x8(D, Traits, V, V, V, V, V, V, V, V, V, V, V, V, V, V,
                          V, V) {}
template <size_t kKeysPerVector, class D, class Traits, class V,
          HWY_IF_LANES_LE(kKeysPerVector, 8)>
HWY_INLINE void Merge16x16(D, Traits, V, V, V, V, V, V, V, V, V, V, V, V, V, V,
                           V, V) {}

template <size_t kKeysPerVector, class D, class Traits, class V = Vec<D>,
          HWY_IF_LANES_GT(kKeysPerVector, 1)>
HWY_INLINE void Merge8x2(D d, Traits st, V& v0, V& v1, V& v2, V& v3, V& v4,
                         V& v5, V& v6, V& v7) {
  v7 = st.ReverseKeys2(d, v7);
  v6 = st.ReverseKeys2(d, v6);
  v5 = st.ReverseKeys2(d, v5);
  v4 = st.ReverseKeys2(d, v4);
  st.Sort2(d, v0, v7);
  st.Sort2(d, v1, v6);
  st.Sort2(d, v2, v5);
  st.Sort2(d, v3, v4);

  v3 = st.ReverseKeys2(d, v3);
  v2 = st.ReverseKeys2(d, v2);
  v7 = st.ReverseKeys2(d, v7);
  v6 = st.ReverseKeys2(d, v6);
  st.Sort2(d, v0, v3);
  st.Sort2(d, v1, v2);
  st.Sort2(d, v4, v7);
  st.Sort2(d, v5, v6);

  v1 = st.ReverseKeys2(d, v1);
  v3 = st.ReverseKeys2(d, v3);
  v5 = st.ReverseKeys2(d, v5);
  v7 = st.ReverseKeys2(d, v7);
  st.Sort2(d, v0, v1);
  st.Sort2(d, v2, v3);
  st.Sort2(d, v4, v5);
  st.Sort2(d, v6, v7);

  v0 = st.SortPairsDistance1(d, v0);
  v1 = st.SortPairsDistance1(d, v1);
  v2 = st.SortPairsDistance1(d, v2);
  v3 = st.SortPairsDistance1(d, v3);
  v4 = st.SortPairsDistance1(d, v4);
  v5 = st.SortPairsDistance1(d, v5);
  v6 = st.SortPairsDistance1(d, v6);
  v7 = st.SortPairsDistance1(d, v7);
}

template <size_t kKeysPerVector, class D, class Traits, class V = Vec<D>,
          HWY_IF_LANES_GT(kKeysPerVector, 2)>
HWY_INLINE void Merge8x4(D d, Traits st, V& v0, V& v1, V& v2, V& v3, V& v4,
                         V& v5, V& v6, V& v7) {
  v7 = st.ReverseKeys4(d, v7);
  v6 = st.ReverseKeys4(d, v6);
  v5 = st.ReverseKeys4(d, v5);
  v4 = st.ReverseKeys4(d, v4);
  st.Sort2(d, v0, v7);
  st.Sort2(d, v1, v6);
  st.Sort2(d, v2, v5);
  st.Sort2(d, v3, v4);

  v3 = st.ReverseKeys4(d, v3);
  v2 = st.ReverseKeys4(d, v2);
  v7 = st.ReverseKeys4(d, v7);
  v6 = st.ReverseKeys4(d, v6);
  st.Sort2(d, v0, v3);
  st.Sort2(d, v1, v2);
  st.Sort2(d, v4, v7);
  st.Sort2(d, v5, v6);

  v1 = st.ReverseKeys4(d, v1);
  v3 = st.ReverseKeys4(d, v3);
  v5 = st.ReverseKeys4(d, v5);
  v7 = st.ReverseKeys4(d, v7);
  st.Sort2(d, v0, v1);
  st.Sort2(d, v2, v3);
  st.Sort2(d, v4, v5);
  st.Sort2(d, v6, v7);

  v0 = st.SortPairsReverse4(d, v0);
  v1 = st.SortPairsReverse4(d, v1);
  v2 = st.SortPairsReverse4(d, v2);
  v3 = st.SortPairsReverse4(d, v3);
  v4 = st.SortPairsReverse4(d, v4);
  v5 = st.SortPairsReverse4(d, v5);
  v6 = st.SortPairsReverse4(d, v6);
  v7 = st.SortPairsReverse4(d, v7);

  v0 = st.SortPairsDistance1(d, v0);
  v1 = st.SortPairsDistance1(d, v1);
  v2 = st.SortPairsDistance1(d, v2);
  v3 = st.SortPairsDistance1(d, v3);
  v4 = st.SortPairsDistance1(d, v4);
  v5 = st.SortPairsDistance1(d, v5);
  v6 = st.SortPairsDistance1(d, v6);
  v7 = st.SortPairsDistance1(d, v7);
}

// Only used by the now-deprecated SortingNetwork().
template <size_t kKeysPerVector, class D, class Traits, class V = Vec<D>,
          HWY_IF_LANES_GT(kKeysPerVector, 1)>
HWY_INLINE void Merge16x2(D d, Traits st, V& v0, V& v1, V& v2, V& v3, V& v4,
                          V& v5, V& v6, V& v7, V& v8, V& v9, V& va, V& vb,
                          V& vc, V& vd, V& ve, V& vf) {
  vf = st.ReverseKeys2(d, vf);
  ve = st.ReverseKeys2(d, ve);
  vd = st.ReverseKeys2(d, vd);
  vc = st.ReverseKeys2(d, vc);
  vb = st.ReverseKeys2(d, vb);
  va = st.ReverseKeys2(d, va);
  v9 = st.ReverseKeys2(d, v9);
  v8 = st.ReverseKeys2(d, v8);
  st.Sort2(d, v0, vf);
  st.Sort2(d, v1, ve);
  st.Sort2(d, v2, vd);
  st.Sort2(d, v3, vc);
  st.Sort2(d, v4, vb);
  st.Sort2(d, v5, va);
  st.Sort2(d, v6, v9);
  st.Sort2(d, v7, v8);

  v7 = st.ReverseKeys2(d, v7);
  v6 = st.ReverseKeys2(d, v6);
  v5 = st.ReverseKeys2(d, v5);
  v4 = st.ReverseKeys2(d, v4);
  vf = st.ReverseKeys2(d, vf);
  ve = st.ReverseKeys2(d, ve);
  vd = st.ReverseKeys2(d, vd);
  vc = st.ReverseKeys2(d, vc);
  st.Sort2(d, v0, v7);
  st.Sort2(d, v1, v6);
  st.Sort2(d, v2, v5);
  st.Sort2(d, v3, v4);
  st.Sort2(d, v8, vf);
  st.Sort2(d, v9, ve);
  st.Sort2(d, va, vd);
  st.Sort2(d, vb, vc);

  v3 = st.ReverseKeys2(d, v3);
  v2 = st.ReverseKeys2(d, v2);
  v7 = st.ReverseKeys2(d, v7);
  v6 = st.ReverseKeys2(d, v6);
  vb = st.ReverseKeys2(d, vb);
  va = st.ReverseKeys2(d, va);
  vf = st.ReverseKeys2(d, vf);
  ve = st.ReverseKeys2(d, ve);
  st.Sort2(d, v0, v3);
  st.Sort2(d, v1, v2);
  st.Sort2(d, v4, v7);
  st.Sort2(d, v5, v6);
  st.Sort2(d, v8, vb);
  st.Sort2(d, v9, va);
  st.Sort2(d, vc, vf);
  st.Sort2(d, vd, ve);

  v1 = st.ReverseKeys2(d, v1);
  v3 = st.ReverseKeys2(d, v3);
  v5 = st.ReverseKeys2(d, v5);
  v7 = st.ReverseKeys2(d, v7);
  v9 = st.ReverseKeys2(d, v9);
  vb = st.ReverseKeys2(d, vb);
  vd = st.ReverseKeys2(d, vd);
  vf = st.ReverseKeys2(d, vf);
  st.Sort2(d, v0, v1);
  st.Sort2(d, v2, v3);
  st.Sort2(d, v4, v5);
  st.Sort2(d, v6, v7);
  st.Sort2(d, v8, v9);
  st.Sort2(d, va, vb);
  st.Sort2(d, vc, vd);
  st.Sort2(d, ve, vf);

  v0 = st.SortPairsDistance1(d, v0);
  v1 = st.SortPairsDistance1(d, v1);
  v2 = st.SortPairsDistance1(d, v2);
  v3 = st.SortPairsDistance1(d, v3);
  v4 = st.SortPairsDistance1(d, v4);
  v5 = st.SortPairsDistance1(d, v5);
  v6 = st.SortPairsDistance1(d, v6);
  v7 = st.SortPairsDistance1(d, v7);
  v8 = st.SortPairsDistance1(d, v8);
  v9 = st.SortPairsDistance1(d, v9);
  va = st.SortPairsDistance1(d, va);
  vb = st.SortPairsDistance1(d, vb);
  vc = st.SortPairsDistance1(d, vc);
  vd = st.SortPairsDistance1(d, vd);
  ve = st.SortPairsDistance1(d, ve);
  vf = st.SortPairsDistance1(d, vf);
}

template <size_t kKeysPerVector, class D, class Traits, class V = Vec<D>,
          HWY_IF_LANES_GT(kKeysPerVector, 2)>
HWY_INLINE void Merge16x4(D d, Traits st, V& v0, V& v1, V& v2, V& v3, V& v4,
                          V& v5, V& v6, V& v7, V& v8, V& v9, V& va, V& vb,
                          V& vc, V& vd, V& ve, V& vf) {
  vf = st.ReverseKeys4(d, vf);
  ve = st.ReverseKeys4(d, ve);
  vd = st.ReverseKeys4(d, vd);
  vc = st.ReverseKeys4(d, vc);
  vb = st.ReverseKeys4(d, vb);
  va = st.ReverseKeys4(d, va);
  v9 = st.ReverseKeys4(d, v9);
  v8 = st.ReverseKeys4(d, v8);
  st.Sort2(d, v0, vf);
  st.Sort2(d, v1, ve);
  st.Sort2(d, v2, vd);
  st.Sort2(d, v3, vc);
  st.Sort2(d, v4, vb);
  st.Sort2(d, v5, va);
  st.Sort2(d, v6, v9);
  st.Sort2(d, v7, v8);

  v7 = st.ReverseKeys4(d, v7);
  v6 = st.ReverseKeys4(d, v6);
  v5 = st.ReverseKeys4(d, v5);
  v4 = st.ReverseKeys4(d, v4);
  vf = st.ReverseKeys4(d, vf);
  ve = st.ReverseKeys4(d, ve);
  vd = st.ReverseKeys4(d, vd);
  vc = st.ReverseKeys4(d, vc);
  st.Sort2(d, v0, v7);
  st.Sort2(d, v1, v6);
  st.Sort2(d, v2, v5);
  st.Sort2(d, v3, v4);
  st.Sort2(d, v8, vf);
  st.Sort2(d, v9, ve);
  st.Sort2(d, va, vd);
  st.Sort2(d, vb, vc);

  v3 = st.ReverseKeys4(d, v3);
  v2 = st.ReverseKeys4(d, v2);
  v7 = st.ReverseKeys4(d, v7);
  v6 = st.ReverseKeys4(d, v6);
  vb = st.ReverseKeys4(d, vb);
  va = st.ReverseKeys4(d, va);
  vf = st.ReverseKeys4(d, vf);
  ve = st.ReverseKeys4(d, ve);
  st.Sort2(d, v0, v3);
  st.Sort2(d, v1, v2);
  st.Sort2(d, v4, v7);
  st.Sort2(d, v5, v6);
  st.Sort2(d, v8, vb);
  st.Sort2(d, v9, va);
  st.Sort2(d, vc, vf);
  st.Sort2(d, vd, ve);

  v1 = st.ReverseKeys4(d, v1);
  v3 = st.ReverseKeys4(d, v3);
  v5 = st.ReverseKeys4(d, v5);
  v7 = st.ReverseKeys4(d, v7);
  v9 = st.ReverseKeys4(d, v9);
  vb = st.ReverseKeys4(d, vb);
  vd = st.ReverseKeys4(d, vd);
  vf = st.ReverseKeys4(d, vf);
  st.Sort2(d, v0, v1);
  st.Sort2(d, v2, v3);
  st.Sort2(d, v4, v5);
  st.Sort2(d, v6, v7);
  st.Sort2(d, v8, v9);
  st.Sort2(d, va, vb);
  st.Sort2(d, vc, vd);
  st.Sort2(d, ve, vf);

  v0 = st.SortPairsReverse4(d, v0);
  v1 = st.SortPairsReverse4(d, v1);
  v2 = st.SortPairsReverse4(d, v2);
  v3 = st.SortPairsReverse4(d, v3);
  v4 = st.SortPairsReverse4(d, v4);
  v5 = st.SortPairsReverse4(d, v5);
  v6 = st.SortPairsReverse4(d, v6);
  v7 = st.SortPairsReverse4(d, v7);
  v8 = st.SortPairsReverse4(d, v8);
  v9 = st.SortPairsReverse4(d, v9);
  va = st.SortPairsReverse4(d, va);
  vb = st.SortPairsReverse4(d, vb);
  vc = st.SortPairsReverse4(d, vc);
  vd = st.SortPairsReverse4(d, vd);
  ve = st.SortPairsReverse4(d, ve);
  vf = st.SortPairsReverse4(d, vf);

  v0 = st.SortPairsDistance1(d, v0);
  v1 = st.SortPairsDistance1(d, v1);
  v2 = st.SortPairsDistance1(d, v2);
  v3 = st.SortPairsDistance1(d, v3);
  v4 = st.SortPairsDistance1(d, v4);
  v5 = st.SortPairsDistance1(d, v5);
  v6 = st.SortPairsDistance1(d, v6);
  v7 = st.SortPairsDistance1(d, v7);
  v8 = st.SortPairsDistance1(d, v8);
  v9 = st.SortPairsDistance1(d, v9);
  va = st.SortPairsDistance1(d, va);
  vb = st.SortPairsDistance1(d, vb);
  vc = st.SortPairsDistance1(d, vc);
  vd = st.SortPairsDistance1(d, vd);
  ve = st.SortPairsDistance1(d, ve);
  vf = st.SortPairsDistance1(d, vf);
}

template <size_t kKeysPerVector, class D, class Traits, class V = Vec<D>,
          HWY_IF_LANES_GT(kKeysPerVector, 4)>
HWY_INLINE void Merge16x8(D d, Traits st, V& v0, V& v1, V& v2, V& v3, V& v4,
                          V& v5, V& v6, V& v7, V& v8, V& v9, V& va, V& vb,
                          V& vc, V& vd, V& ve, V& vf) {
  vf = st.ReverseKeys8(d, vf);
  ve = st.ReverseKeys8(d, ve);
  vd = st.ReverseKeys8(d, vd);
  vc = st.ReverseKeys8(d, vc);
  vb = st.ReverseKeys8(d, vb);
  va = st.ReverseKeys8(d, va);
  v9 = st.ReverseKeys8(d, v9);
  v8 = st.ReverseKeys8(d, v8);
  st.Sort2(d, v0, vf);
  st.Sort2(d, v1, ve);
  st.Sort2(d, v2, vd);
  st.Sort2(d, v3, vc);
  st.Sort2(d, v4, vb);
  st.Sort2(d, v5, va);
  st.Sort2(d, v6, v9);
  st.Sort2(d, v7, v8);

  v7 = st.ReverseKeys8(d, v7);
  v6 = st.ReverseKeys8(d, v6);
  v5 = st.ReverseKeys8(d, v5);
  v4 = st.ReverseKeys8(d, v4);
  vf = st.ReverseKeys8(d, vf);
  ve = st.ReverseKeys8(d, ve);
  vd = st.ReverseKeys8(d, vd);
  vc = st.ReverseKeys8(d, vc);
  st.Sort2(d, v0, v7);
  st.Sort2(d, v1, v6);
  st.Sort2(d, v2, v5);
  st.Sort2(d, v3, v4);
  st.Sort2(d, v8, vf);
  st.Sort2(d, v9, ve);
  st.Sort2(d, va, vd);
  st.Sort2(d, vb, vc);

  v3 = st.ReverseKeys8(d, v3);
  v2 = st.ReverseKeys8(d, v2);
  v7 = st.ReverseKeys8(d, v7);
  v6 = st.ReverseKeys8(d, v6);
  vb = st.ReverseKeys8(d, vb);
  va = st.ReverseKeys8(d, va);
  vf = st.ReverseKeys8(d, vf);
  ve = st.ReverseKeys8(d, ve);
  st.Sort2(d, v0, v3);
  st.Sort2(d, v1, v2);
  st.Sort2(d, v4, v7);
  st.Sort2(d, v5, v6);
  st.Sort2(d, v8, vb);
  st.Sort2(d, v9, va);
  st.Sort2(d, vc, vf);
  st.Sort2(d, vd, ve);

  v1 = st.ReverseKeys8(d, v1);
  v3 = st.ReverseKeys8(d, v3);
  v5 = st.ReverseKeys8(d, v5);
  v7 = st.ReverseKeys8(d, v7);
  v9 = st.ReverseKeys8(d, v9);
  vb = st.ReverseKeys8(d, vb);
  vd = st.ReverseKeys8(d, vd);
  vf = st.ReverseKeys8(d, vf);
  st.Sort2(d, v0, v1);
  st.Sort2(d, v2, v3);
  st.Sort2(d, v4, v5);
  st.Sort2(d, v6, v7);
  st.Sort2(d, v8, v9);
  st.Sort2(d, va, vb);
  st.Sort2(d, vc, vd);
  st.Sort2(d, ve, vf);

  v0 = st.SortPairsReverse8(d, v0);
  v1 = st.SortPairsReverse8(d, v1);
  v2 = st.SortPairsReverse8(d, v2);
  v3 = st.SortPairsReverse8(d, v3);
  v4 = st.SortPairsReverse8(d, v4);
  v5 = st.SortPairsReverse8(d, v5);
  v6 = st.SortPairsReverse8(d, v6);
  v7 = st.SortPairsReverse8(d, v7);
  v8 = st.SortPairsReverse8(d, v8);
  v9 = st.SortPairsReverse8(d, v9);
  va = st.SortPairsReverse8(d, va);
  vb = st.SortPairsReverse8(d, vb);
  vc = st.SortPairsReverse8(d, vc);
  vd = st.SortPairsReverse8(d, vd);
  ve = st.SortPairsReverse8(d, ve);
  vf = st.SortPairsReverse8(d, vf);

  v0 = st.SortPairsDistance2(d, v0);
  v1 = st.SortPairsDistance2(d, v1);
  v2 = st.SortPairsDistance2(d, v2);
  v3 = st.SortPairsDistance2(d, v3);
  v4 = st.SortPairsDistance2(d, v4);
  v5 = st.SortPairsDistance2(d, v5);
  v6 = st.SortPairsDistance2(d, v6);
  v7 = st.SortPairsDistance2(d, v7);
  v8 = st.SortPairsDistance2(d, v8);
  v9 = st.SortPairsDistance2(d, v9);
  va = st.SortPairsDistance2(d, va);
  vb = st.SortPairsDistance2(d, vb);
  vc = st.SortPairsDistance2(d, vc);
  vd = st.SortPairsDistance2(d, vd);
  ve = st.SortPairsDistance2(d, ve);
  vf = st.SortPairsDistance2(d, vf);

  v0 = st.SortPairsDistance1(d, v0);
  v1 = st.SortPairsDistance1(d, v1);
  v2 = st.SortPairsDistance1(d, v2);
  v3 = st.SortPairsDistance1(d, v3);
  v4 = st.SortPairsDistance1(d, v4);
  v5 = st.SortPairsDistance1(d, v5);
  v6 = st.SortPairsDistance1(d, v6);
  v7 = st.SortPairsDistance1(d, v7);
  v8 = st.SortPairsDistance1(d, v8);
  v9 = st.SortPairsDistance1(d, v9);
  va = st.SortPairsDistance1(d, va);
  vb = st.SortPairsDistance1(d, vb);
  vc = st.SortPairsDistance1(d, vc);
  vd = st.SortPairsDistance1(d, vd);
  ve = st.SortPairsDistance1(d, ve);
  vf = st.SortPairsDistance1(d, vf);
}

// Unused on MSVC, see below
#if !HWY_COMPILER_MSVC && !HWY_IS_DEBUG_BUILD

template <size_t kKeysPerVector, class D, class Traits, class V = Vec<D>,
          HWY_IF_LANES_GT(kKeysPerVector, 8)>
HWY_INLINE void Merge16x16(D d, Traits st, V& v0, V& v1, V& v2, V& v3, V& v4,
                           V& v5, V& v6, V& v7, V& v8, V& v9, V& va, V& vb,
                           V& vc, V& vd, V& ve, V& vf) {
  vf = st.ReverseKeys16(d, vf);
  ve = st.ReverseKeys16(d, ve);
  vd = st.ReverseKeys16(d, vd);
  vc = st.ReverseKeys16(d, vc);
  vb = st.ReverseKeys16(d, vb);
  va = st.ReverseKeys16(d, va);
  v9 = st.ReverseKeys16(d, v9);
  v8 = st.ReverseKeys16(d, v8);
  st.Sort2(d, v0, vf);
  st.Sort2(d, v1, ve);
  st.Sort2(d, v2, vd);
  st.Sort2(d, v3, vc);
  st.Sort2(d, v4, vb);
  st.Sort2(d, v5, va);
  st.Sort2(d, v6, v9);
  st.Sort2(d, v7, v8);

  v7 = st.ReverseKeys16(d, v7);
  v6 = st.ReverseKeys16(d, v6);
  v5 = st.ReverseKeys16(d, v5);
  v4 = st.ReverseKeys16(d, v4);
  vf = st.ReverseKeys16(d, vf);
  ve = st.ReverseKeys16(d, ve);
  vd = st.ReverseKeys16(d, vd);
  vc = st.ReverseKeys16(d, vc);
  st.Sort2(d, v0, v7);
  st.Sort2(d, v1, v6);
  st.Sort2(d, v2, v5);
  st.Sort2(d, v3, v4);
  st.Sort2(d, v8, vf);
  st.Sort2(d, v9, ve);
  st.Sort2(d, va, vd);
  st.Sort2(d, vb, vc);

  v3 = st.ReverseKeys16(d, v3);
  v2 = st.ReverseKeys16(d, v2);
  v7 = st.ReverseKeys16(d, v7);
  v6 = st.ReverseKeys16(d, v6);
  vb = st.ReverseKeys16(d, vb);
  va = st.ReverseKeys16(d, va);
  vf = st.ReverseKeys16(d, vf);
  ve = st.ReverseKeys16(d, ve);
  st.Sort2(d, v0, v3);
  st.Sort2(d, v1, v2);
  st.Sort2(d, v4, v7);
  st.Sort2(d, v5, v6);
  st.Sort2(d, v8, vb);
  st.Sort2(d, v9, va);
  st.Sort2(d, vc, vf);
  st.Sort2(d, vd, ve);

  v1 = st.ReverseKeys16(d, v1);
  v3 = st.ReverseKeys16(d, v3);
  v5 = st.ReverseKeys16(d, v5);
  v7 = st.ReverseKeys16(d, v7);
  v9 = st.ReverseKeys16(d, v9);
  vb = st.ReverseKeys16(d, vb);
  vd = st.ReverseKeys16(d, vd);
  vf = st.ReverseKeys16(d, vf);
  st.Sort2(d, v0, v1);
  st.Sort2(d, v2, v3);
  st.Sort2(d, v4, v5);
  st.Sort2(d, v6, v7);
  st.Sort2(d, v8, v9);
  st.Sort2(d, va, vb);
  st.Sort2(d, vc, vd);
  st.Sort2(d, ve, vf);

  v0 = st.SortPairsReverse16(d, v0);
  v1 = st.SortPairsReverse16(d, v1);
  v2 = st.SortPairsReverse16(d, v2);
  v3 = st.SortPairsReverse16(d, v3);
  v4 = st.SortPairsReverse16(d, v4);
  v5 = st.SortPairsReverse16(d, v5);
  v6 = st.SortPairsReverse16(d, v6);
  v7 = st.SortPairsReverse16(d, v7);
  v8 = st.SortPairsReverse16(d, v8);
  v9 = st.SortPairsReverse16(d, v9);
  va = st.SortPairsReverse16(d, va);
  vb = st.SortPairsReverse16(d, vb);
  vc = st.SortPairsReverse16(d, vc);
  vd = st.SortPairsReverse16(d, vd);
  ve = st.SortPairsReverse16(d, ve);
  vf = st.SortPairsReverse16(d, vf);

  v0 = st.SortPairsDistance4(d, v0);
  v1 = st.SortPairsDistance4(d, v1);
  v2 = st.SortPairsDistance4(d, v2);
  v3 = st.SortPairsDistance4(d, v3);
  v4 = st.SortPairsDistance4(d, v4);
  v5 = st.SortPairsDistance4(d, v5);
  v6 = st.SortPairsDistance4(d, v6);
  v7 = st.SortPairsDistance4(d, v7);
  v8 = st.SortPairsDistance4(d, v8);
  v9 = st.SortPairsDistance4(d, v9);
  va = st.SortPairsDistance4(d, va);
  vb = st.SortPairsDistance4(d, vb);
  vc = st.SortPairsDistance4(d, vc);
  vd = st.SortPairsDistance4(d, vd);
  ve = st.SortPairsDistance4(d, ve);
  vf = st.SortPairsDistance4(d, vf);

  v0 = st.SortPairsDistance2(d, v0);
  v1 = st.SortPairsDistance2(d, v1);
  v2 = st.SortPairsDistance2(d, v2);
  v3 = st.SortPairsDistance2(d, v3);
  v4 = st.SortPairsDistance2(d, v4);
  v5 = st.SortPairsDistance2(d, v5);
  v6 = st.SortPairsDistance2(d, v6);
  v7 = st.SortPairsDistance2(d, v7);
  v8 = st.SortPairsDistance2(d, v8);
  v9 = st.SortPairsDistance2(d, v9);
  va = st.SortPairsDistance2(d, va);
  vb = st.SortPairsDistance2(d, vb);
  vc = st.SortPairsDistance2(d, vc);
  vd = st.SortPairsDistance2(d, vd);
  ve = st.SortPairsDistance2(d, ve);
  vf = st.SortPairsDistance2(d, vf);

  v0 = st.SortPairsDistance1(d, v0);
  v1 = st.SortPairsDistance1(d, v1);
  v2 = st.SortPairsDistance1(d, v2);
  v3 = st.SortPairsDistance1(d, v3);
  v4 = st.SortPairsDistance1(d, v4);
  v5 = st.SortPairsDistance1(d, v5);
  v6 = st.SortPairsDistance1(d, v6);
  v7 = st.SortPairsDistance1(d, v7);
  v8 = st.SortPairsDistance1(d, v8);
  v9 = st.SortPairsDistance1(d, v9);
  va = st.SortPairsDistance1(d, va);
  vb = st.SortPairsDistance1(d, vb);
  vc = st.SortPairsDistance1(d, vc);
  vd = st.SortPairsDistance1(d, vd);
  ve = st.SortPairsDistance1(d, ve);
  vf = st.SortPairsDistance1(d, vf);
}

#endif  // !HWY_COMPILER_MSVC && !HWY_IS_DEBUG_BUILD

// Reshapes `buf` into a matrix, sorts columns independently, and then merges
// into a sorted 1D array without transposing.
//
// DEPRECATED, use BaseCase() instead.
template <class Traits, class V>
HWY_INLINE void SortingNetwork(Traits st, size_t cols, V& v0, V& v1, V& v2,
                               V& v3, V& v4, V& v5, V& v6, V& v7, V& v8, V& v9,
                               V& va, V& vb, V& vc, V& vd, V& ve, V& vf) {
  // traits*-inl assume 'full' vectors (but still capped to kMaxCols).
  const CappedTag<typename Traits::LaneType, Constants::kMaxCols> d;

  HWY_DASSERT(cols <= Constants::kMaxCols);

  // The network width depends on the number of keys, not lanes.
  constexpr size_t kLanesPerKey = st.LanesPerKey();
  const size_t keys = cols / kLanesPerKey;
  constexpr size_t kMaxKeys = MaxLanes(d) / kLanesPerKey;

  Sort16(d, st, v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, va, vb, vc, vd, ve, vf);

  // Checking MaxLanes avoids generating HWY_ASSERT code for the unreachable
  // code paths: if MaxLanes < 2, then keys <= cols < 2.
  if (HWY_LIKELY(keys >= 2 && kMaxKeys >= 2)) {
    Merge16x2<kMaxKeys>(d, st, v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, va, vb,
                        vc, vd, ve, vf);

    if (HWY_LIKELY(keys >= 4 && kMaxKeys >= 4)) {
      Merge16x4<kMaxKeys>(d, st, v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, va, vb,
                          vc, vd, ve, vf);

      if (HWY_LIKELY(keys >= 8 && kMaxKeys >= 8)) {
        Merge16x8<kMaxKeys>(d, st, v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, va,
                            vb, vc, vd, ve, vf);

        // Avoids build timeout. Must match #if condition in kMaxCols.
#if !HWY_COMPILER_MSVC && !HWY_IS_DEBUG_BUILD
        if (HWY_LIKELY(keys >= 16 && kMaxKeys >= 16)) {
          Merge16x16<kMaxKeys>(d, st, v0, v1, v2, v3, v4, v5, v6, v7, v8, v9,
                               va, vb, vc, vd, ve, vf);

          static_assert(Constants::kMaxCols <= 16, "Add more branches");
        }
#endif
      }
    }
  }
}

// As above, but loads from/stores to `buf`. This ensures full vectors are
// aligned, and enables loads/stores without bounds checks.
//
// DEPRECATED, use BaseCase() instead.
template <class Traits, typename T>
HWY_NOINLINE void SortingNetwork(Traits st, T* HWY_RESTRICT buf, size_t cols) {
  // traits*-inl assume 'full' vectors (but still capped to kMaxCols).
  // However, for smaller arrays and sub-maximal `cols` we have overlapping
  // loads where only the lowest `cols` are valid, and we skip Merge16 etc.
  const CappedTag<T, Constants::kMaxCols> d;
  using V = decltype(Zero(d));

  HWY_DASSERT(cols <= Constants::kMaxCols);

  // These are aligned iff cols == Lanes(d). We prefer unaligned/non-constexpr
  // offsets to duplicating this code for every value of cols.
  static_assert(Constants::kMaxRows == 16, "Update loads/stores/args");
  V v0 = LoadU(d, buf + 0x0 * cols);
  V v1 = LoadU(d, buf + 0x1 * cols);
  V v2 = LoadU(d, buf + 0x2 * cols);
  V v3 = LoadU(d, buf + 0x3 * cols);
  V v4 = LoadU(d, buf + 0x4 * cols);
  V v5 = LoadU(d, buf + 0x5 * cols);
  V v6 = LoadU(d, buf + 0x6 * cols);
  V v7 = LoadU(d, buf + 0x7 * cols);
  V v8 = LoadU(d, buf + 0x8 * cols);
  V v9 = LoadU(d, buf + 0x9 * cols);
  V va = LoadU(d, buf + 0xa * cols);
  V vb = LoadU(d, buf + 0xb * cols);
  V vc = LoadU(d, buf + 0xc * cols);
  V vd = LoadU(d, buf + 0xd * cols);
  V ve = LoadU(d, buf + 0xe * cols);
  V vf = LoadU(d, buf + 0xf * cols);

  SortingNetwork(st, cols, v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, va, vb, vc,
                 vd, ve, vf);

  StoreU(v0, d, buf + 0x0 * cols);
  StoreU(v1, d, buf + 0x1 * cols);
  StoreU(v2, d, buf + 0x2 * cols);
  StoreU(v3, d, buf + 0x3 * cols);
  StoreU(v4, d, buf + 0x4 * cols);
  StoreU(v5, d, buf + 0x5 * cols);
  StoreU(v6, d, buf + 0x6 * cols);
  StoreU(v7, d, buf + 0x7 * cols);
  StoreU(v8, d, buf + 0x8 * cols);
  StoreU(v9, d, buf + 0x9 * cols);
  StoreU(va, d, buf + 0xa * cols);
  StoreU(vb, d, buf + 0xb * cols);
  StoreU(vc, d, buf + 0xc * cols);
  StoreU(vd, d, buf + 0xd * cols);
  StoreU(ve, d, buf + 0xe * cols);
  StoreU(vf, d, buf + 0xf * cols);
}

#if VQSORT_USE_FIXED128

// Full-width 4-lane 128-bit SIMD sorting networks for 32-bit non-KV keys
// (int32_t, uint32_t, float; both ascending and descending via st.Sort2).
// All four networks are zero-constant (no table loads) and formally proven via
// exhaustive 0-1 verification (N=8, 16) and SAT UNSAT over 2^32 / 2^64 inputs
// (N=32, 64).
namespace net32x4 {

template <class D, class Traits, class V = Vec<D>>
HWY_INLINE void Cas(D d, Traits st, V& a, V& b) {
  st.template Sort2<PairLayout::kIndependent>(d, a, b);
}

template <class D, class V = Vec<D>>
HWY_INLINE void Trn32(D d, V& a, V& b) {
  const V t0 = InterleaveEven(d, a, b);
  const V t1 = InterleaveOdd(d, a, b);
  a = t0;
  b = t1;
}

// Same as Trn32(d, a, b) followed by b = Reverse2(d, b), folding the
// pair-reversal into the odd interleave operand order.
template <class D, class V = Vec<D>>
HWY_INLINE void Trn32Rev(D d, V& a, V& b) {
  const V t0 = InterleaveEven(d, a, b);
  const V t1 = InterleaveOdd(d, b, a);
  a = t0;
  b = t1;
}

template <class D, class V = Vec<D>>
HWY_INLINE void Zip32(D d, V& a, V& b) {
  const V t0 = InterleaveLower(d, a, b);
  const V t1 = InterleaveUpper(d, a, b);
  a = t0;
  b = t1;
}

template <class D, class V = Vec<D>>
HWY_INLINE void Trn64(D d, V& a, V& b) {
  const V t0 = ConcatLowerLower(d, b, a);
  const V t1 = ConcatUpperUpper(d, b, a);
  a = t0;
  b = t1;
}

template <size_t kLanes, class D, class V = Vec<D>>
HWY_INLINE void Ext(D d, V& a) {
  a = CombineShiftRightBytes<4 * kLanes>(d, a, a);
}

// 8 elements in 2 x 128-bit vectors (22 compute ops, 0 constants).
template <class D, class Traits, class V = Vec<D>>
HWY_INLINE void Sort8_32x4(D d, Traits st, V& v0, V& v1) {
  Cas(d, st, v0, v1);
  Ext<3>(d, v0);
  Cas(d, st, v1, v0);
  Trn64(d, v1, v0);
  Cas(d, st, v0, v1);
  Trn32(d, v0, v1);
  Cas(d, st, v0, v1);
  Ext<1>(d, v0);
  Cas(d, st, v1, v0);
  // v1[3] is now the global min (or max if descending) and v0[3] the opposite
  // extremum; only Cas(v1[1], v0[0]) and Cas(v1[2], v0[1]) remain.
  Ext<1>(d, v1);
  Cas(d, st, v1, v0);
  const V mid = InterleaveLower(d, v1, v0);
  const V lo = ConcatLowerUpper(d, mid, v1);
  const V hi = ConcatUpperUpper(d, v0, mid);
  v0 = lo;
  v1 = hi;
}

// 16 elements in 4 x 128-bit vectors (54 compute ops, 0 constants).
template <class D, class Traits, class V = Vec<D>>
HWY_INLINE void Sort16_32x4(D d, Traits st, V& v0, V& v1, V& v2, V& v3) {
  Cas(d, st, v2, v1);
  Cas(d, st, v3, v0);
  Cas(d, st, v0, v1);
  Cas(d, st, v3, v2);
  Cas(d, st, v2, v0);
  Ext<2>(d, v0);
  Ext<2>(d, v3);
  Cas(d, st, v2, v3);
  Cas(d, st, v1, v0);
  Zip32(d, v0, v2);
  Cas(d, st, v1, v3);
  Cas(d, st, v0, v2);
  Zip32(d, v3, v1);
  Cas(d, st, v3, v1);
  Ext<2>(d, v1);
  Cas(d, st, v0, v1);
  Ext<2>(d, v2);
  Ext<3>(d, v0);
  Cas(d, st, v3, v2);
  Ext<3>(d, v3);
  Cas(d, st, v0, v2);
  Cas(d, st, v1, v3);
  Cas(d, st, v0, v1);
  Cas(d, st, v3, v2);
  Zip32(d, v3, v2);
  Zip32(d, v0, v1);
  Cas(d, st, v3, v2);
  Zip32(d, v3, v2);
  Cas(d, st, v0, v1);
  Zip32(d, v0, v1);
}

// 32 elements in 8 x 128-bit vectors (204 scalar comparators, 0 constants;
// SAT-proven UNSAT over all 2^32 binary inputs).
template <class D, class Traits, class V = Vec<D>>
HWY_INLINE void Sort32_32x4(D d, Traits st, V& v0, V& v1, V& v2, V& v3,
                            V& v4, V& v5, V& v6, V& v7) {
  Cas(d, st, v0, v3); Cas(d, st, v5, v6); Cas(d, st, v7, v4); Cas(d, st, v2, v1);
  Cas(d, st, v3, v4); Cas(d, st, v1, v6); Cas(d, st, v0, v2); Cas(d, st, v3, v1);
  Cas(d, st, v4, v6); Cas(d, st, v7, v5); Cas(d, st, v2, v5); Cas(d, st, v1, v5);
  Cas(d, st, v0, v7); Cas(d, st, v3, v7); Cas(d, st, v1, v4); Cas(d, st, v2, v7);
  v6 = Reverse2(d, v6);
  Cas(d, st, v2, v3); Cas(d, st, v1, v7);
  v1 = Reverse2(d, v1);
  Cas(d, st, v5, v4);
  v2 = Reverse2(d, v2);
  Cas(d, st, v6, v7); Cas(d, st, v0, v1); Cas(d, st, v3, v2);
  v5 = Reverse2(d, v5);
  Cas(d, st, v5, v4); Cas(d, st, v0, v3); Cas(d, st, v1, v6); Cas(d, st, v2, v5);
  Trn32(d, v0, v3);
  Cas(d, st, v6, v5); Cas(d, st, v0, v3); Cas(d, st, v1, v2);
  Ext<2>(d, v3);
  Cas(d, st, v4, v7);
  Trn32(d, v4, v7); Trn32(d, v1, v2); Trn32(d, v6, v5);
  Cas(d, st, v6, v5); Cas(d, st, v7, v4);
  v3 = Reverse2(d, v3);
  Ext<2>(d, v5);
  Cas(d, st, v1, v2); Cas(d, st, v1, v3);
  v2 = Reverse2(d, v2); v5 = Reverse2(d, v5);
  Ext<2>(d, v4); Ext<2>(d, v2);
  v4 = Reverse2(d, v4);
  Cas(d, st, v0, v2); Cas(d, st, v5, v7); Cas(d, st, v4, v6); Cas(d, st, v0, v1);
  Cas(d, st, v6, v7);
  Trn32(d, v6, v7);
  Cas(d, st, v3, v5); Cas(d, st, v2, v4); Cas(d, st, v4, v5); Cas(d, st, v2, v3);
  Cas(d, st, v6, v7);
  Trn32(d, v0, v1); Trn32(d, v2, v3); Trn32(d, v4, v5);
  Cas(d, st, v4, v5); Cas(d, st, v2, v3);
  Trn64(d, v6, v7); Trn64(d, v2, v3);
  Cas(d, st, v0, v1);
  Trn64(d, v4, v5); Trn64(d, v0, v1);
  Cas(d, st, v2, v3); Cas(d, st, v0, v1);
  Trn32(d, v2, v3); Trn32(d, v0, v1);
  Cas(d, st, v6, v7); Cas(d, st, v4, v5);
  Trn32(d, v4, v5); Trn32(d, v6, v7);
}

// 64 elements in 16 x 128-bit vectors (Double Odd-Even layout: 540 scalar
// comparators, 0 constants; SAT-proven UNSAT over all 2^64 binary inputs).
template <class D, class Traits, class V = Vec<D>>
HWY_INLINE void Sort64_32x4(D d, Traits st, V& v0, V& v1, V& v2, V& v3,
                            V& v4, V& v5, V& v6, V& v7, V& v8, V& v9,
                            V& va, V& vb, V& vc, V& vd, V& ve, V& vf) {
  // Phase 1: Depth-9 61-comparator vertical Sort16 across 4 columns.
  Cas(d, st, v0, v4); Cas(d, st, v8, vc); Cas(d, st, v1, v5); Cas(d, st, v9, vd);
  Cas(d, st, v2, v6); Cas(d, st, va, ve); Cas(d, st, v3, v7); Cas(d, st, vb, vf);
  Cas(d, st, v0, v8); Cas(d, st, v4, vc); Cas(d, st, v1, v9); Cas(d, st, v5, vd);
  Cas(d, st, v2, va); Cas(d, st, v6, ve); Cas(d, st, v3, vb); Cas(d, st, v7, vf);
  Cas(d, st, v0, v1); Cas(d, st, v4, v5); Cas(d, st, v8, v9); Cas(d, st, vc, vd);
  Cas(d, st, v2, v3); Cas(d, st, v6, v7); Cas(d, st, va, vb); Cas(d, st, ve, vf);
  Cas(d, st, v0, v2); Cas(d, st, v4, v6); Cas(d, st, v8, va); Cas(d, st, vc, ve);
  Cas(d, st, v1, v3); Cas(d, st, v5, v7); Cas(d, st, v9, vb); Cas(d, st, vd, vf);
  Cas(d, st, vc, v3); Cas(d, st, ve, v7); Cas(d, st, v5, va); Cas(d, st, vd, vb);
  Cas(d, st, v8, v1); Cas(d, st, v9, v6); Cas(d, st, v4, v2); Cas(d, st, v4, v8);
  Cas(d, st, v1, v2); Cas(d, st, v7, vb); Cas(d, st, v5, v6); Cas(d, st, v9, v3);
  Cas(d, st, vc, va); Cas(d, st, vd, ve); Cas(d, st, vc, v2); Cas(d, st, vd, v3);
  Cas(d, st, v6, va); Cas(d, st, v5, v9); Cas(d, st, ve, v7); Cas(d, st, vd, v6);
  Cas(d, st, va, v3); Cas(d, st, vc, v5); Cas(d, st, v9, v2); Cas(d, st, v8, v1);
  Cas(d, st, v5, v9); Cas(d, st, ve, v3); Cas(d, st, v6, va); Cas(d, st, vd, v2);
  Cas(d, st, vc, v1);

  // Phase 2: 25-CAS Odd-Even Merge16x2 with parity-aligned lane fusion.
  Trn32Rev(d, v0, v4); Trn32Rev(d, v8, vc); Trn32Rev(d, v1, v5); Trn32Rev(d, v9, vd);
  Trn32Rev(d, v2, v6); Trn32Rev(d, va, ve); Trn32Rev(d, v3, v7); Trn32Rev(d, vb, vf);
  Cas(d, st, v0, v4); Cas(d, st, v8, vc); Cas(d, st, v1, v5); Cas(d, st, v9, vd);
  Cas(d, st, v2, v6); Cas(d, st, va, ve); Cas(d, st, v3, v7); Cas(d, st, vb, vf);
  Cas(d, st, v2, v4); Cas(d, st, va, vc); Cas(d, st, v3, v5); Cas(d, st, vb, vd);
  Cas(d, st, v1, v2); Cas(d, st, v9, va); Cas(d, st, v3, v4); Cas(d, st, vb, vc);
  Cas(d, st, v5, v6); Cas(d, st, vd, ve);
  Cas(d, st, v8, v1); Cas(d, st, v9, v2); Cas(d, st, va, v3); Cas(d, st, vb, v4);
  Cas(d, st, vc, v5); Cas(d, st, vd, v6); Cas(d, st, ve, v7);
  Trn32(d, v0, v8); Trn32(d, v1, v9); Trn32(d, v2, va); Trn32(d, v3, vb);
  Trn32(d, v4, vc); Trn32(d, v5, vd); Trn32(d, v6, ve); Trn32(d, v7, vf);
  Cas(d, st, v0, v8); Cas(d, st, v1, v9); Cas(d, st, v2, va); Cas(d, st, v3, vb);
  Cas(d, st, v4, vc); Cas(d, st, v5, vd); Cas(d, st, v6, ve); Cas(d, st, v7, vf);

  // Phase 3: 25-CAS Odd-Even Merge16x4 (parallel zero-const rev4 split).
  v0 = Reverse2(d, v0); v1 = Reverse2(d, v1); v2 = Reverse2(d, v2); v3 = Reverse2(d, v3);
  v4 = Reverse2(d, v4); v5 = Reverse2(d, v5); v6 = Reverse2(d, v6); v7 = Reverse2(d, v7);
  Ext<2>(d, v8); Ext<2>(d, v9); Ext<2>(d, va); Ext<2>(d, vb);
  Ext<2>(d, vc); Ext<2>(d, vd); Ext<2>(d, ve); Ext<2>(d, vf);
  Cas(d, st, v0, v8); Cas(d, st, v1, v9); Cas(d, st, v2, va); Cas(d, st, v3, vb);
  Cas(d, st, v4, vc); Cas(d, st, v5, vd); Cas(d, st, v6, ve); Cas(d, st, v7, vf);
  Cas(d, st, v4, v8); Cas(d, st, v5, v9); Cas(d, st, v6, va); Cas(d, st, v7, vb);
  Cas(d, st, v2, v4); Cas(d, st, v3, v5); Cas(d, st, v6, v8); Cas(d, st, v7, v9);
  Cas(d, st, va, vc); Cas(d, st, vb, vd);
  Cas(d, st, v1, v2); Cas(d, st, v3, v4); Cas(d, st, v5, v6); Cas(d, st, v7, v8);
  Cas(d, st, v9, va); Cas(d, st, vb, vc); Cas(d, st, vd, ve);

  // Final intra-pair 8-element bitonic finish across all 8 pairs.
  Trn32(d, v0, v1); Trn32(d, v2, v3); Trn32(d, v4, v5); Trn32(d, v6, v7);
  Trn32(d, v8, v9); Trn32(d, va, vb); Trn32(d, vc, vd); Trn32(d, ve, vf);
  Cas(d, st, v0, v1); Cas(d, st, v2, v3); Cas(d, st, v4, v5); Cas(d, st, v6, v7);
  Cas(d, st, v8, v9); Cas(d, st, va, vb); Cas(d, st, vc, vd); Cas(d, st, ve, vf);
  Trn64(d, v0, v1); Trn64(d, v2, v3); Trn64(d, v4, v5); Trn64(d, v6, v7);
  Trn64(d, v8, v9); Trn64(d, va, vb); Trn64(d, vc, vd); Trn64(d, ve, vf);
  Cas(d, st, v0, v1); Cas(d, st, v2, v3); Cas(d, st, v4, v5); Cas(d, st, v6, v7);
  Cas(d, st, v8, v9); Cas(d, st, va, vb); Cas(d, st, vc, vd); Cas(d, st, ve, vf);
  Trn32(d, v0, v1); Trn32(d, v2, v3); Trn32(d, v4, v5); Trn32(d, v6, v7);
  Trn32(d, v8, v9); Trn32(d, va, vb); Trn32(d, vc, vd); Trn32(d, ve, vf);
}

}  // namespace net32x4

// Full-width 2-lane 128-bit SIMD sorting networks for 64-bit keys (int64_t,
// uint64_t, double, K32V32, and 32-bit VQArgSort; ascending and descending via
// st.Sort2). Each network sorts two independent columns vertically using
// Sort4/Sort8/Sort16, transposes columns into separate registers, runs a
// vertical Batcher Odd-Even merge, and finishes with a full-width streaming
// Odd-Even cleanup (0 constants, 0 half-utilized comparators). Formally proven
// via exhaustive 0-1 / 8! permutation checks (N=8, 16) and CaDiCaL SAT UNSAT
// over 2^32 binary inputs (N=32).
namespace net64x2 {

template <class D, class Traits, class V = Vec<D>>
HWY_INLINE void Cas(D d, Traits st, V& a, V& b) {
  st.template Sort2<PairLayout::kIndependent>(d, a, b);
}

template <class D, class V = Vec<D>>
HWY_INLINE void Trn64(D d, V& a, V& b) {
  const V t0 = ConcatLowerLower(d, b, a);
  const V t1 = ConcatUpperUpper(d, b, a);
  a = t0;
  b = t1;
}

// Streaming Odd-Even cleanup step comparing (d_{2k}, e_{2k+1}) and
// (d_{2k+1}, e_{2k+2}) in full 2-lane width while keeping only `prev_e` live
// across consecutive pairs.
template <class D, class Traits, class V = Vec<D>>
HWY_INLINE void OddEvenFinishStep(D d, Traits st, V ua, V ub, V uc, V& prev_e,
                                  V& out0, V& out1) {
  V dk = ConcatUpperUpper(d, ub, ua);
  V ek = ConcatLowerLower(d, uc, ub);
  Cas(d, st, dk, ek);
  out0 = ConcatLowerUpper(d, dk, prev_e);
  out1 = ConcatUpperLower(d, dk, ek);
  prev_e = ek;
}

// 8 elements in 4 x 128-bit vectors (10 vector Cas = 20 scalar comparators,
// 10 single-op shuffles, 0 constants).
template <class D, class Traits, class V = Vec<D>>
HWY_INLINE void Sort8_64x2(D d, Traits st, V& v0, V& v1, V& v2, V& v3) {
  detail::Sort4(d, st, v0, v1, v2, v3);
  Trn64(d, v0, v1);
  Trn64(d, v2, v3);
  // Vertical Batcher Odd-Even merge on [v0, v2, v1, v3].
  Cas(d, st, v0, v1);
  Cas(d, st, v2, v3);
  Cas(d, st, v2, v1);

  const V u0 = v0, u1 = v2, u2 = v1;
  V u3 = v3;
  V d0 = ConcatUpperUpper(d, u1, u0);
  V e0 = ConcatLowerLower(d, u2, u1);
  Cas(d, st, d0, e0);
  v0 = ConcatLowerLower(d, d0, u0);
  v1 = ConcatUpperLower(d, d0, e0);

  V d1 = ConcatUpperUpper(d, u3, u2);
  Cas(d, st, d1, u3);
  v2 = ConcatLowerUpper(d, d1, e0);
  v3 = u3;
}

// 16 elements in 8 x 128-bit vectors (32 vector Cas = 64 scalar comparators,
// 22 single-op shuffles, 0 constants).
template <class D, class Traits, class V = Vec<D>>
HWY_INLINE void Sort16_64x2(D d, Traits st, V& v0, V& v1, V& v2, V& v3,
                            V& v4, V& v5, V& v6, V& v7) {
  detail::Sort8(d, st, v0, v1, v2, v3, v4, v5, v6, v7);
  Trn64(d, v0, v1);
  Trn64(d, v2, v3);
  Trn64(d, v4, v5);
  Trn64(d, v6, v7);
  // Vertical Batcher Odd-Even merge on [v0, v2, v4, v6, v1, v3, v5, v7].
  Cas(d, st, v0, v1); Cas(d, st, v2, v3); Cas(d, st, v4, v5); Cas(d, st, v6, v7);
  Cas(d, st, v4, v1); Cas(d, st, v6, v3);
  Cas(d, st, v2, v4); Cas(d, st, v6, v1); Cas(d, st, v3, v5);

  const V u0 = v0, u1 = v2, u2 = v4, u3 = v6;
  const V u4 = v1, u5 = v3, u6 = v5;
  V u7 = v7;
  V d0 = ConcatUpperUpper(d, u1, u0);
  V prev_e = ConcatLowerLower(d, u2, u1);
  Cas(d, st, d0, prev_e);
  v0 = ConcatLowerLower(d, d0, u0);
  v1 = ConcatUpperLower(d, d0, prev_e);
  OddEvenFinishStep(d, st, u2, u3, u4, prev_e, v2, v3);
  OddEvenFinishStep(d, st, u4, u5, u6, prev_e, v4, v5);
  V d3 = ConcatUpperUpper(d, u7, u6);
  Cas(d, st, d3, u7);
  v6 = ConcatLowerUpper(d, d3, prev_e);
  v7 = u7;
}

// 32 elements in 16 x 128-bit vectors (93 vector Cas = 186 scalar comparators,
// 46 single-op shuffles, 0 constants; SAT-proven UNSAT over 2^32 inputs).
template <class D, class Traits, class V = Vec<D>>
HWY_INLINE void Sort32_64x2(D d, Traits st, V& v0, V& v1, V& v2, V& v3,
                            V& v4, V& v5, V& v6, V& v7, V& v8, V& v9,
                            V& va, V& vb, V& vc, V& vd, V& ve, V& vf) {
  detail::Sort16(d, st, v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, va, vb, vc, vd,
                 ve, vf);
  Trn64(d, v0, v1); Trn64(d, v2, v3); Trn64(d, v4, v5); Trn64(d, v6, v7);
  Trn64(d, v8, v9); Trn64(d, va, vb); Trn64(d, vc, vd); Trn64(d, ve, vf);
  // Vertical Batcher Odd-Even merge on
  // [v0, v2, v4, v6, v8, va, vc, ve, v1, v3, v5, v7, v9, vb, vd, vf].
  Cas(d, st, v0, v1); Cas(d, st, v2, v3); Cas(d, st, v4, v5); Cas(d, st, v6, v7);
  Cas(d, st, v8, v9); Cas(d, st, va, vb); Cas(d, st, vc, vd); Cas(d, st, ve, vf);
  Cas(d, st, v8, v1); Cas(d, st, va, v3); Cas(d, st, vc, v5); Cas(d, st, ve, v7);
  Cas(d, st, v4, v8); Cas(d, st, v6, va); Cas(d, st, vc, v1); Cas(d, st, ve, v3);
  Cas(d, st, v5, v9); Cas(d, st, v7, vb);
  Cas(d, st, v2, v4); Cas(d, st, v6, v8); Cas(d, st, va, vc); Cas(d, st, ve, v1);
  Cas(d, st, v3, v5); Cas(d, st, v7, v9); Cas(d, st, vb, vd);

  const V u0 = v0, u1 = v2, u2 = v4, u3 = v6, u4 = v8, u5 = va, u6 = vc, u7 = ve;
  const V u8 = v1, u9 = v3, ua = v5, ub = v7, uc = v9, ud = vb, ue = vd;
  V uf = vf;
  V d0 = ConcatUpperUpper(d, u1, u0);
  V prev_e = ConcatLowerLower(d, u2, u1);
  Cas(d, st, d0, prev_e);
  v0 = ConcatLowerLower(d, d0, u0);
  v1 = ConcatUpperLower(d, d0, prev_e);
  OddEvenFinishStep(d, st, u2, u3, u4, prev_e, v2, v3);
  OddEvenFinishStep(d, st, u4, u5, u6, prev_e, v4, v5);
  OddEvenFinishStep(d, st, u6, u7, u8, prev_e, v6, v7);
  OddEvenFinishStep(d, st, u8, u9, ua, prev_e, v8, v9);
  OddEvenFinishStep(d, st, ua, ub, uc, prev_e, va, vb);
  OddEvenFinishStep(d, st, uc, ud, ue, prev_e, vc, vd);
  V d7 = ConcatUpperUpper(d, uf, ue);
  Cas(d, st, d7, uf);
  ve = ConcatLowerUpper(d, d7, prev_e);
  vf = uf;
}

}  // namespace net64x2

#endif  // VQSORT_USE_FIXED128

#else
template <class Base>
struct SharedTraits : public Base {};

// Empty function to avoid a possible `-Wpragma-clang-attribute` warning if
// compiling with Clang
static HWY_INLINE HWY_MAYBE_UNUSED void HWY_CONCAT(UnusedSortingNetworksFunc,
                                                   __LINE__)() {}

#endif  // VQSORT_ENABLED

}  // namespace detail
// NOLINTNEXTLINE(google-readability-namespace-comments)
}  // namespace HWY_NAMESPACE
}  // namespace hwy
HWY_AFTER_NAMESPACE();

#endif  // HIGHWAY_HWY_CONTRIB_SORT_SORTING_NETWORKS_TOGGLE
