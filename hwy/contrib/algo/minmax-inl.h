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
#if defined(HIGHWAY_HWY_CONTRIB_ALGO_MINMAX_INL_H_) == \
    defined(HWY_TARGET_TOGGLE)  // NOLINT
#ifdef HIGHWAY_HWY_CONTRIB_ALGO_MINMAX_INL_H_
#undef HIGHWAY_HWY_CONTRIB_ALGO_MINMAX_INL_H_
#else
#define HIGHWAY_HWY_CONTRIB_ALGO_MINMAX_INL_H_
#endif

#include <utility>

#include "hwy/highway.h"

HWY_BEFORE_NAMESPACE();
namespace hwy {
namespace HWY_NAMESPACE {

// Returns the minimum value in `in[0, count)` or PositiveInfOrHighestValue<T>() if count == 0.
template <class D, typename T = TFromD<D>>
T MinValue(D d, const T* HWY_RESTRICT in, size_t count) {
  const size_t N = Lanes(d);
  const T identity = hwy::PositiveInfOrHighestValue<T>();
  const Vec<D> identity_vec = Set(d, identity);

  Vec<D> acc0 = identity_vec;
  Vec<D> acc1 = identity_vec;
  Vec<D> acc2 = identity_vec;
  Vec<D> acc3 = identity_vec;

  size_t i = 0;
  if (count >= 4 * N) {
    for (; i <= count - 4 * N; i += 4 * N) {
      acc0 = Min(acc0, LoadU(d, in + i));
      acc1 = Min(acc1, LoadU(d, in + i + N));
      acc2 = Min(acc2, LoadU(d, in + i + 2 * N));
      acc3 = Min(acc3, LoadU(d, in + i + 3 * N));
    }
  }

  acc0 = Min(Min(acc0, acc1), Min(acc2, acc3));

  for (; i < count; i += N) {
    const size_t remaining = count - i;
    const size_t n = HWY_MIN(remaining, N);
    acc0 = Min(acc0, LoadNOr(identity_vec, d, in + i, n));
  }

  return ReduceMin(d, acc0);
}

// Returns the maximum value in `in[0, count)` or NegativeInfOrLowestValue<T>() if count == 0.
template <class D, typename T = TFromD<D>>
T MaxValue(D d, const T* HWY_RESTRICT in, size_t count) {
  const size_t N = Lanes(d);
  const T identity = hwy::NegativeInfOrLowestValue<T>();
  const Vec<D> identity_vec = Set(d, identity);

  Vec<D> acc0 = identity_vec;
  Vec<D> acc1 = identity_vec;
  Vec<D> acc2 = identity_vec;
  Vec<D> acc3 = identity_vec;

  size_t i = 0;
  if (count >= 4 * N) {
    for (; i <= count - 4 * N; i += 4 * N) {
      acc0 = Max(acc0, LoadU(d, in + i));
      acc1 = Max(acc1, LoadU(d, in + i + N));
      acc2 = Max(acc2, LoadU(d, in + i + 2 * N));
      acc3 = Max(acc3, LoadU(d, in + i + 3 * N));
    }
  }

  acc0 = Max(Max(acc0, acc1), Max(acc2, acc3));

  for (; i < count; i += N) {
    const size_t remaining = count - i;
    const size_t n = HWY_MIN(remaining, N);
    acc0 = Max(acc0, LoadNOr(identity_vec, d, in + i, n));
  }

  return ReduceMax(d, acc0);
}

namespace detail {

// Returns per-lane minimum across `in[0, count)` using 4 accumulators.
template <class D, typename T = TFromD<D>>
HWY_INLINE Vec<D> ChunkMinVec(D d, const T* HWY_RESTRICT in, size_t count,
                              Vec<D> identity_vec) {
  const size_t N = Lanes(d);
  Vec<D> acc0 = identity_vec;
  Vec<D> acc1 = identity_vec;
  Vec<D> acc2 = identity_vec;
  Vec<D> acc3 = identity_vec;

  size_t i = 0;
  if (count >= 4 * N) {
    for (; i <= count - 4 * N; i += 4 * N) {
      acc0 = Min(acc0, LoadU(d, in + i));
      acc1 = Min(acc1, LoadU(d, in + i + N));
      acc2 = Min(acc2, LoadU(d, in + i + 2 * N));
      acc3 = Min(acc3, LoadU(d, in + i + 3 * N));
    }
  }
  acc0 = Min(Min(acc0, acc1), Min(acc2, acc3));
  for (; i < count; i += N) {
    const size_t n = HWY_MIN(count - i, N);
    acc0 = Min(acc0, LoadNOr(identity_vec, d, in + i, n));
  }
  return acc0;
}

// Returns per-lane maximum across `in[0, count)` using 4 accumulators.
template <class D, typename T = TFromD<D>>
HWY_INLINE Vec<D> ChunkMaxVec(D d, const T* HWY_RESTRICT in, size_t count,
                              Vec<D> identity_vec) {
  const size_t N = Lanes(d);
  Vec<D> acc0 = identity_vec;
  Vec<D> acc1 = identity_vec;
  Vec<D> acc2 = identity_vec;
  Vec<D> acc3 = identity_vec;

  size_t i = 0;
  if (count >= 4 * N) {
    for (; i <= count - 4 * N; i += 4 * N) {
      acc0 = Max(acc0, LoadU(d, in + i));
      acc1 = Max(acc1, LoadU(d, in + i + N));
      acc2 = Max(acc2, LoadU(d, in + i + 2 * N));
      acc3 = Max(acc3, LoadU(d, in + i + 3 * N));
    }
  }
  acc0 = Max(Max(acc0, acc1), Max(acc2, acc3));
  for (; i < count; i += N) {
    const size_t n = HWY_MIN(count - i, N);
    acc0 = Max(acc0, LoadNOr(identity_vec, d, in + i, n));
  }
  return acc0;
}

// Computes per-lane min and max across `in[0, count)` using 4 accumulators.
template <class D, typename T = TFromD<D>>
HWY_INLINE void ChunkMinMaxVec(D d, const T* HWY_RESTRICT in, size_t count,
                               Vec<D> min_identity_vec, Vec<D> max_identity_vec,
                               Vec<D>& min_out, Vec<D>& max_out) {
  const size_t N = Lanes(d);
  Vec<D> min0 = min_identity_vec;
  Vec<D> min1 = min_identity_vec;
  Vec<D> min2 = min_identity_vec;
  Vec<D> min3 = min_identity_vec;
  Vec<D> max0 = max_identity_vec;
  Vec<D> max1 = max_identity_vec;
  Vec<D> max2 = max_identity_vec;
  Vec<D> max3 = max_identity_vec;

  size_t i = 0;
  if (count >= 4 * N) {
    for (; i <= count - 4 * N; i += 4 * N) {
      const Vec<D> v0 = LoadU(d, in + i);
      const Vec<D> v1 = LoadU(d, in + i + N);
      const Vec<D> v2 = LoadU(d, in + i + 2 * N);
      const Vec<D> v3 = LoadU(d, in + i + 3 * N);
      min0 = Min(min0, v0);
      min1 = Min(min1, v1);
      min2 = Min(min2, v2);
      min3 = Min(min3, v3);
      max0 = Max(max0, v0);
      max1 = Max(max1, v1);
      max2 = Max(max2, v2);
      max3 = Max(max3, v3);
    }
  }
  min0 = Min(Min(min0, min1), Min(min2, min3));
  max0 = Max(Max(max0, max1), Max(max2, max3));

  // At most 3 full vectors remain after the 4*N unrolled loop.
  for (size_t rem = 0; rem < 3 && count - i >= N; ++rem, i += N) {
    const Vec<D> v = LoadU(d, in + i);
    min0 = Min(min0, v);
    max0 = Max(max0, v);
  }
  if (i < count) {
    const size_t n = count - i;
    const Vec<D> v = LoadNOr(min_identity_vec, d, in + i, n);
    min0 = Min(min0, v);
    max0 = Max(max0, IfThenElse(FirstN(d, n), v, max_identity_vec));
  }
  min_out = min0;
  max_out = max0;
}

// Returns the index of the first lane in `p[0, len)` equal to `value`.
template <class D, typename T = TFromD<D>>
HWY_INLINE size_t FindFirstEqual(D d, const T* HWY_RESTRICT p, size_t len,
                                 T value) {
  const size_t N = Lanes(d);
  const Vec<D> target = Set(d, value);
  size_t j = 0;
  for (; len - j >= N; j += N) {
    const Mask<D> eq = Eq(LoadU(d, p + j), target);
    if (HWY_UNLIKELY(!AllFalse(d, eq))) {
      return j + FindKnownFirstTrue(d, eq);
    }
  }
  if (j < len) {
    const size_t rem = len - j;
    const Mask<D> eq =
        And(FirstN(d, rem), Eq(LoadN(d, p + j, rem), target));
    if (!AllFalse(d, eq)) {
      return j + FindKnownFirstTrue(d, eq);
    }
  }
  return 0;
}

}  // namespace detail

// Returns the index of the first occurrence of the minimum value in
// `in[0, count)`, or `count` if `count == 0`. Ties resolve to the lowest index,
// matching `std::min_element`.
template <class D, typename T = TFromD<D>>
size_t IndexOfMin(D d, const T* HWY_RESTRICT in, size_t count) {
  if (HWY_UNLIKELY(count == 0)) return count;

  const size_t N = Lanes(d);
  // Process in L1-resident chunks using the 4-accumulator Min loop; skip
  // horizontal ReduceMin and index search entirely unless a lane improves best.
  constexpr size_t kTargetChunkBytes = 1024;
  const size_t chunk_vecs =
      HWY_MAX(size_t{4}, kTargetChunkBytes / (N * sizeof(T)));
  const size_t chunk_len = chunk_vecs * N;

  const T identity = hwy::PositiveInfOrHighestValue<T>();
  const Vec<D> identity_vec = Set(d, identity);
  Vec<D> best_v = identity_vec;
  size_t best_idx = 0;

  for (size_t seg = 0; seg < count; seg += chunk_len) {
    const size_t seg_len = HWY_MIN(count - seg, chunk_len);
    const Vec<D> cmin_v =
        detail::ChunkMinVec(d, in + seg, seg_len, identity_vec);
    if (HWY_UNLIKELY(!AllFalse(d, Lt(cmin_v, best_v)))) {
      const T seg_min = ReduceMin(d, cmin_v);
      best_v = Set(d, seg_min);
      best_idx = seg + detail::FindFirstEqual(d, in + seg, seg_len, seg_min);
    }
  }

  return best_idx;
}

// Returns the index of the first occurrence of the maximum value in
// `in[0, count)`, or `count` if `count == 0`. Ties resolve to the lowest index,
// matching `std::max_element`.
template <class D, typename T = TFromD<D>>
size_t IndexOfMax(D d, const T* HWY_RESTRICT in, size_t count) {
  if (HWY_UNLIKELY(count == 0)) return count;

  const size_t N = Lanes(d);
  constexpr size_t kTargetChunkBytes = 1024;
  const size_t chunk_vecs =
      HWY_MAX(size_t{4}, kTargetChunkBytes / (N * sizeof(T)));
  const size_t chunk_len = chunk_vecs * N;

  const T identity = hwy::NegativeInfOrLowestValue<T>();
  const Vec<D> identity_vec = Set(d, identity);
  Vec<D> best_v = identity_vec;
  size_t best_idx = 0;

  for (size_t seg = 0; seg < count; seg += chunk_len) {
    const size_t seg_len = HWY_MIN(count - seg, chunk_len);
    const Vec<D> cmax_v =
        detail::ChunkMaxVec(d, in + seg, seg_len, identity_vec);
    if (HWY_UNLIKELY(!AllFalse(d, Gt(cmax_v, best_v)))) {
      const T seg_max = ReduceMax(d, cmax_v);
      best_v = Set(d, seg_max);
      best_idx = seg + detail::FindFirstEqual(d, in + seg, seg_len, seg_max);
    }
  }

  return best_idx;
}

// {MinValue(d, in, count), MaxValue(d, in, count)}
template <class D, typename T = TFromD<D>>
std::pair<T, T> MinMaxValue(D d, const T* HWY_RESTRICT in, size_t count) {
  const size_t N = Lanes(d);
  const T min_identity = hwy::PositiveInfOrHighestValue<T>();
  const T max_identity = hwy::NegativeInfOrLowestValue<T>();
  const Vec<D> min_identity_vec = Set(d, min_identity);
  const Vec<D> max_identity_vec = Set(d, max_identity);

  Vec<D> min0 = min_identity_vec;
  Vec<D> min1 = min_identity_vec;
  Vec<D> min2 = min_identity_vec;
  Vec<D> min3 = min_identity_vec;
  Vec<D> max0 = max_identity_vec;
  Vec<D> max1 = max_identity_vec;
  Vec<D> max2 = max_identity_vec;
  Vec<D> max3 = max_identity_vec;

  size_t i = 0;
  if (count >= 4 * N) {
    for (; i <= count - 4 * N; i += 4 * N) {
      const Vec<D> v0 = LoadU(d, in + i);
      const Vec<D> v1 = LoadU(d, in + i + N);
      const Vec<D> v2 = LoadU(d, in + i + 2 * N);
      const Vec<D> v3 = LoadU(d, in + i + 3 * N);
      min0 = Min(min0, v0);
      min1 = Min(min1, v1);
      min2 = Min(min2, v2);
      min3 = Min(min3, v3);
      max0 = Max(max0, v0);
      max1 = Max(max1, v1);
      max2 = Max(max2, v2);
      max3 = Max(max3, v3);
    }
  }

  min0 = Min(Min(min0, min1), Min(min2, min3));
  max0 = Max(Max(max0, max1), Max(max2, max3));

  // At most 3 full vectors remain after the 4*N unrolled loop.
  for (size_t rem = 0; rem < 3 && count - i >= N; ++rem, i += N) {
    const Vec<D> v = LoadU(d, in + i);
    min0 = Min(min0, v);
    max0 = Max(max0, v);
  }

  if (i < count) {
    const size_t n = count - i;
    const Vec<D> v = LoadNOr(min_identity_vec, d, in + i, n);
    min0 = Min(min0, v);
    max0 = Max(max0, IfThenElse(FirstN(d, n), v, max_identity_vec));
  }

  return {ReduceMin(d, min0), ReduceMax(d, max0)};
}

// {IndexOfMin(d, in, count), IndexOfMax(d, in, count)}, so {count, count} if
// `count == 0`. Both are the first occurrence, unlike `std::minmax_element`,
// which returns the last maximum.
template <class D, typename T = TFromD<D>>
std::pair<size_t, size_t> IndexOfMinMax(D d, const T* HWY_RESTRICT in,
                                        size_t count) {
  if (HWY_UNLIKELY(count == 0)) {
    return {count, count};
  }

  const size_t N = Lanes(d);
  constexpr size_t kTargetChunkBytes = 1024;
  const size_t chunk_vecs =
      HWY_MAX(size_t{4}, kTargetChunkBytes / (N * sizeof(T)));
  const size_t chunk_len = chunk_vecs * N;

  const Vec<D> min_identity_vec = Set(d, hwy::PositiveInfOrHighestValue<T>());
  const Vec<D> max_identity_vec = Set(d, hwy::NegativeInfOrLowestValue<T>());
  Vec<D> best_min_v = min_identity_vec;
  Vec<D> best_max_v = max_identity_vec;
  size_t best_min_idx = 0;
  size_t best_max_idx = 0;

  for (size_t seg = 0; seg < count; seg += chunk_len) {
    const size_t seg_len = HWY_MIN(count - seg, chunk_len);
    Vec<D> cmin_v, cmax_v;
    detail::ChunkMinMaxVec(d, in + seg, seg_len, min_identity_vec,
                           max_identity_vec, cmin_v, cmax_v);
    if (HWY_UNLIKELY(!AllFalse(d, Lt(cmin_v, best_min_v)))) {
      const T seg_min = ReduceMin(d, cmin_v);
      best_min_v = Set(d, seg_min);
      best_min_idx =
          seg + detail::FindFirstEqual(d, in + seg, seg_len, seg_min);
    }
    if (HWY_UNLIKELY(!AllFalse(d, Gt(cmax_v, best_max_v)))) {
      const T seg_max = ReduceMax(d, cmax_v);
      best_max_v = Set(d, seg_max);
      best_max_idx =
          seg + detail::FindFirstEqual(d, in + seg, seg_len, seg_max);
    }
  }

  return {best_min_idx, best_max_idx};
}

// NOLINTNEXTLINE(google-readability-namespace-comments)
}  // namespace HWY_NAMESPACE
}  // namespace hwy
HWY_AFTER_NAMESPACE();

#endif  // HIGHWAY_HWY_CONTRIB_ALGO_MINMAX_INL_H_
