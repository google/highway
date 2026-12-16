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

// Returns the minimum value in `in[0, count)` or PositiveInfOrHighestValue<T>()
// if count == 0.
template <class D, typename T = TFromD<D>>
T MinValue(D d, const T* HWY_RESTRICT in, size_t count) {
  const size_t N = Lanes(d);
  const T identity = hwy::PositiveInfOrHighestValue<T>();
  const Vec<D> identity_vec = Set(d, identity);

  Vec<D> acc0 = identity_vec;

  size_t i = 0;
  if (count >= 4 * N) {
    Vec<D> acc1 = identity_vec;
    Vec<D> acc2 = identity_vec;
    Vec<D> acc3 = identity_vec;
    for (; i <= count - 4 * N; i += 4 * N) {
      acc0 = Min(acc0, LoadU(d, in + i));
      acc1 = Min(acc1, LoadU(d, in + i + N));
      acc2 = Min(acc2, LoadU(d, in + i + 2 * N));
      acc3 = Min(acc3, LoadU(d, in + i + 3 * N));
    }
    acc0 = Min(Min(acc0, acc1), Min(acc2, acc3));
  }

  for (; i + N < count; i += N) {
    acc0 = Min(acc0, LoadU(d, in + i));
  }
  if (i < count) {
    if (HWY_LIKELY(count >= N)) {
      acc0 = Min(acc0, LoadU(d, in + count - N));
    } else {
      acc0 = Min(acc0, LoadNOr(identity_vec, d, in, count));
    }
  }

  return ReduceMin(d, acc0);
}

// Returns the maximum value in `in[0, count)` or NegativeInfOrLowestValue<T>()
// if count == 0.
template <class D, typename T = TFromD<D>>
T MaxValue(D d, const T* HWY_RESTRICT in, size_t count) {
  const size_t N = Lanes(d);
  const T identity = hwy::NegativeInfOrLowestValue<T>();
  const Vec<D> identity_vec = Set(d, identity);

  Vec<D> acc0 = identity_vec;

  size_t i = 0;
  if (count >= 4 * N) {
    Vec<D> acc1 = identity_vec;
    Vec<D> acc2 = identity_vec;
    Vec<D> acc3 = identity_vec;
    for (; i <= count - 4 * N; i += 4 * N) {
      acc0 = Max(acc0, LoadU(d, in + i));
      acc1 = Max(acc1, LoadU(d, in + i + N));
      acc2 = Max(acc2, LoadU(d, in + i + 2 * N));
      acc3 = Max(acc3, LoadU(d, in + i + 3 * N));
    }
    acc0 = Max(Max(acc0, acc1), Max(acc2, acc3));
  }

  for (; i + N < count; i += N) {
    acc0 = Max(acc0, LoadU(d, in + i));
  }
  if (i < count) {
    if (HWY_LIKELY(count >= N)) {
      acc0 = Max(acc0, LoadU(d, in + count - N));
    } else {
      acc0 = Max(acc0, LoadNOr(identity_vec, d, in, count));
    }
  }

  return ReduceMax(d, acc0);
}

// Returns the index of the first occurrence of the minimum value in
// `in[0, count)`, or `count` if `count == 0`. Ties resolve to the lowest index,
// matching `std::min_element`.
template <class D, typename T = TFromD<D>>
size_t IndexOfMin(D d, const T* HWY_RESTRICT in, size_t count) {
  if (HWY_UNLIKELY(count == 0)) return count;

  const RebindToUnsigned<D> du;
  using TU = TFromD<decltype(du)>;
  const size_t N = Lanes(d);

  // Lanes record which block held their best value, so a segment can span at
  // most this many blocks before that counter would wrap. Capped so neither the
  // count nor the multiply below can overflow; for 32-bit and wider lanes this
  // is a single segment in practice.
  const uint64_t block_limit = static_cast<uint64_t>(LimitsMax<TU>());
  const size_t max_blocks = static_cast<size_t>(
      block_limit < (uint64_t{1} << 20) ? block_limit : (uint64_t{1} << 20));

  // Blocks are counted down rather than up, so the earliest block is the
  // largest counter. That lets the resolution below zero out non-candidate
  // lanes, because zero is the identity for ReduceMax and is never a valid
  // counter: block b in [0, max_blocks) is stored as max_blocks - b, which is
  // at least 1. A lane the loop never touched keeps max_blocks, i.e. block 0.
  const TU inv_base = static_cast<TU>(max_blocks);

  const T identity = hwy::PositiveInfOrHighestValue<T>();
  const Vec<D> identity_vec = Set(d, identity);

  T best = identity;
  size_t best_idx = 0;

  for (size_t seg = 0; seg < count; seg += max_blocks * N) {
    const size_t seg_len = HWY_MIN(count - seg, max_blocks * N);

    Vec<D> acc0 = identity_vec;
    VFromD<decltype(du)> blocks0 = Set(du, inv_base);

    size_t i = 0;
    TU inv_block = inv_base;

    if (seg_len >= N) {
      acc0 = LoadU(d, in + seg);
      if constexpr (IsFloat<T>()) {
        acc0 = IfThenElse(IsNaN(acc0), identity_vec, acc0);
      }
      i = N;
      inv_block = static_cast<TU>(inv_base - 1);

      // The running minimum updates O(log n) times on typical inputs.
      // Checking 4 vectors per AllFalse guard lets the fast path run at near
      // MinValue throughput with a single accumulator and no final fold.
      for (; i + 4 * N <= seg_len;
           i += 4 * N, inv_block = static_cast<TU>(inv_block - 4)) {
        const Vec<D> v0 = LoadU(d, in + seg + i);
        const Vec<D> v1 = LoadU(d, in + seg + i + N);
        const Vec<D> v2 = LoadU(d, in + seg + i + 2 * N);
        const Vec<D> v3 = LoadU(d, in + seg + i + 3 * N);
        if constexpr (IsFloat<T>()) {
          const Mask<D> any_lt = Or(Or(Lt(v0, acc0), Lt(v1, acc0)),
                                    Or(Lt(v2, acc0), Lt(v3, acc0)));
          if (HWY_UNLIKELY(!AllFalse(d, any_lt))) {
            const auto update = [&](Vec<D> v, TU blk) HWY_ATTR {
              const Mask<D> lt = Lt(v, acc0);
              acc0 = IfThenElse(lt, v, acc0);
              blocks0 = IfThenElse(RebindMask(du, lt), Set(du, blk), blocks0);
            };
            update(v0, inv_block);
            update(v1, static_cast<TU>(inv_block - 1));
            update(v2, static_cast<TU>(inv_block - 2));
            update(v3, static_cast<TU>(inv_block - 3));
          }
        } else {
          const Vec<D> m01 = Min(v0, v1);
          const Vec<D> m23 = Min(v2, v3);
          const Vec<D> m0123 = Min(m01, m23);
          const Mask<D> any_lt = Lt(m0123, acc0);
          if (HWY_UNLIKELY(!AllFalse(d, any_lt))) {
            const VFromD<decltype(du)> b01 = IfThenElse(
                RebindMask(du, Lt(v1, v0)),
                Set(du, static_cast<TU>(inv_block - 1)), Set(du, inv_block));
            const VFromD<decltype(du)> b23 =
                IfThenElse(RebindMask(du, Lt(v3, v2)),
                           Set(du, static_cast<TU>(inv_block - 3)),
                           Set(du, static_cast<TU>(inv_block - 2)));
            const VFromD<decltype(du)> b0123 =
                IfThenElse(RebindMask(du, Lt(m23, m01)), b23, b01);
            acc0 = IfThenElse(any_lt, m0123, acc0);
            blocks0 = IfThenElse(RebindMask(du, any_lt), b0123, blocks0);
          }
        }
      }
    }

    for (; i + N <= seg_len; i += N, --inv_block) {
      const Vec<D> v = LoadU(d, in + seg + i);
      const Mask<D> lt = Lt(v, acc0);
      acc0 = IfThenElse(lt, v, acc0);
      blocks0 = IfThenElse(RebindMask(du, lt), Set(du, inv_block), blocks0);
    }

    if (i < seg_len) {
      const size_t n = seg_len - i;
      const Vec<D> v = LoadNOr(identity_vec, d, in + seg + i, n);
      const Mask<D> lt = Lt(v, acc0);
      acc0 = IfThenElse(lt, v, acc0);
      blocks0 = IfThenElse(RebindMask(du, lt), Set(du, inv_block), blocks0);
    }

    // Resolve lanes: smallest value, then earliest block, then lowest lane.
    const T seg_min = ReduceMin(d, acc0);
    const Mask<D> is_min = Eq(acc0, Set(d, seg_min));
    const TU best_inv = MaskedReduceMax(du, RebindMask(du, is_min), blocks0);
    const Mask<D> winners = RebindMask(
        d, MaskedEq(RebindMask(du, is_min), blocks0, Set(du, best_inv)));
    const size_t min_block =
        static_cast<size_t>(max_blocks) - static_cast<size_t>(best_inv);
    const size_t idx = seg + min_block * N + FindKnownFirstTrue(d, winners);

    if (seg_min < best) {
      best = seg_min;
      best_idx = idx;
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

  const RebindToUnsigned<D> du;
  using TU = TFromD<decltype(du)>;
  const size_t N = Lanes(d);

  // Lanes record which block held their best value, so a segment can span at
  // most this many blocks before that counter would wrap. Capped so neither the
  // count nor the multiply below can overflow; for 32-bit and wider lanes this
  // is a single segment in practice.
  const uint64_t block_limit = static_cast<uint64_t>(LimitsMax<TU>());
  const size_t max_blocks = static_cast<size_t>(
      block_limit < (uint64_t{1} << 20) ? block_limit : (uint64_t{1} << 20));

  // Counted down so the earliest block is the largest counter; see IndexOfMin.
  const TU inv_base = static_cast<TU>(max_blocks);

  const T identity = hwy::NegativeInfOrLowestValue<T>();
  const Vec<D> identity_vec = Set(d, identity);

  T best = identity;
  size_t best_idx = 0;

  for (size_t seg = 0; seg < count; seg += max_blocks * N) {
    const size_t seg_len = HWY_MIN(count - seg, max_blocks * N);

    Vec<D> acc0 = identity_vec;
    VFromD<decltype(du)> blocks0 = Set(du, inv_base);

    size_t i = 0;
    TU inv_block = inv_base;

    if (seg_len >= N) {
      acc0 = LoadU(d, in + seg);
      if constexpr (IsFloat<T>()) {
        acc0 = IfThenElse(IsNaN(acc0), identity_vec, acc0);
      }
      i = N;
      inv_block = static_cast<TU>(inv_base - 1);

      for (; i + 4 * N <= seg_len;
           i += 4 * N, inv_block = static_cast<TU>(inv_block - 4)) {
        const Vec<D> v0 = LoadU(d, in + seg + i);
        const Vec<D> v1 = LoadU(d, in + seg + i + N);
        const Vec<D> v2 = LoadU(d, in + seg + i + 2 * N);
        const Vec<D> v3 = LoadU(d, in + seg + i + 3 * N);
        if constexpr (IsFloat<T>()) {
          const Mask<D> any_gt = Or(Or(Gt(v0, acc0), Gt(v1, acc0)),
                                    Or(Gt(v2, acc0), Gt(v3, acc0)));
          if (HWY_UNLIKELY(!AllFalse(d, any_gt))) {
            const auto update = [&](Vec<D> v, TU blk) HWY_ATTR {
              const Mask<D> gt = Gt(v, acc0);
              acc0 = IfThenElse(gt, v, acc0);
              blocks0 = IfThenElse(RebindMask(du, gt), Set(du, blk), blocks0);
            };
            update(v0, inv_block);
            update(v1, static_cast<TU>(inv_block - 1));
            update(v2, static_cast<TU>(inv_block - 2));
            update(v3, static_cast<TU>(inv_block - 3));
          }
        } else {
          const Vec<D> m01 = Max(v0, v1);
          const Vec<D> m23 = Max(v2, v3);
          const Vec<D> m0123 = Max(m01, m23);
          const Mask<D> any_gt = Gt(m0123, acc0);
          if (HWY_UNLIKELY(!AllFalse(d, any_gt))) {
            const VFromD<decltype(du)> b01 = IfThenElse(
                RebindMask(du, Gt(v1, v0)),
                Set(du, static_cast<TU>(inv_block - 1)), Set(du, inv_block));
            const VFromD<decltype(du)> b23 =
                IfThenElse(RebindMask(du, Gt(v3, v2)),
                           Set(du, static_cast<TU>(inv_block - 3)),
                           Set(du, static_cast<TU>(inv_block - 2)));
            const VFromD<decltype(du)> b0123 =
                IfThenElse(RebindMask(du, Gt(m23, m01)), b23, b01);
            acc0 = IfThenElse(any_gt, m0123, acc0);
            blocks0 = IfThenElse(RebindMask(du, any_gt), b0123, blocks0);
          }
        }
      }
    }

    for (; i + N <= seg_len; i += N, --inv_block) {
      const Vec<D> v = LoadU(d, in + seg + i);
      const Mask<D> gt = Gt(v, acc0);
      acc0 = IfThenElse(gt, v, acc0);
      blocks0 = IfThenElse(RebindMask(du, gt), Set(du, inv_block), blocks0);
    }

    if (i < seg_len) {
      const size_t n = seg_len - i;
      const Vec<D> v = LoadNOr(identity_vec, d, in + seg + i, n);
      const Mask<D> gt = Gt(v, acc0);
      acc0 = IfThenElse(gt, v, acc0);
      blocks0 = IfThenElse(RebindMask(du, gt), Set(du, inv_block), blocks0);
    }

    const T seg_max = ReduceMax(d, acc0);
    const Mask<D> is_max = Eq(acc0, Set(d, seg_max));
    const TU best_inv = MaskedReduceMax(du, RebindMask(du, is_max), blocks0);
    const Mask<D> winners = RebindMask(
        d, MaskedEq(RebindMask(du, is_max), blocks0, Set(du, best_inv)));
    const size_t min_block =
        static_cast<size_t>(max_blocks) - static_cast<size_t>(best_inv);
    const size_t idx = seg + min_block * N + FindKnownFirstTrue(d, winners);

    if (seg_max > best) {
      best = seg_max;
      best_idx = idx;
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
  Vec<D> max0 = max_identity_vec;

  size_t i = 0;
  if (count >= 4 * N) {
    Vec<D> min1 = min_identity_vec;
    Vec<D> min2 = min_identity_vec;
    Vec<D> min3 = min_identity_vec;
    Vec<D> max1 = max_identity_vec;
    Vec<D> max2 = max_identity_vec;
    Vec<D> max3 = max_identity_vec;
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
    min0 = Min(Min(min0, min1), Min(min2, min3));
    max0 = Max(Max(max0, max1), Max(max2, max3));
  }

  for (; i + N < count; i += N) {
    const Vec<D> v = LoadU(d, in + i);
    min0 = Min(min0, v);
    max0 = Max(max0, v);
  }

  if (i < count) {
    if (HWY_LIKELY(count >= N)) {
      const Vec<D> v = LoadU(d, in + count - N);
      min0 = Min(min0, v);
      max0 = Max(max0, v);
    } else {
      const Vec<D> v = LoadNOr(min_identity_vec, d, in, count);
      min0 = Min(min0, v);
      max0 = MaskedMaxOr(max0, FirstN(d, count), max0, v);
    }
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

  const RebindToUnsigned<D> du;
  using TU = TFromD<decltype(du)>;
  using VU = VFromD<decltype(du)>;
  using MU = Mask<decltype(du)>;
  const size_t N = Lanes(d);

  constexpr uint64_t kBlockLimit = static_cast<uint64_t>(LimitsMax<TU>());
  constexpr uint64_t kBlockCap = uint64_t{1} << 20;
  constexpr uint64_t kCappedLimit = HWY_MIN(kBlockLimit, kBlockCap);
  constexpr size_t kMaxBlocks = static_cast<size_t>(kCappedLimit);
  constexpr TU kInvBase = static_cast<TU>(kMaxBlocks);

  const T min_identity = hwy::PositiveInfOrHighestValue<T>();
  const T max_identity = hwy::NegativeInfOrLowestValue<T>();
  const Vec<D> min_identity_vec = Set(d, min_identity);
  const Vec<D> max_identity_vec = Set(d, max_identity);

  T best_min = min_identity;
  T best_max = max_identity;
  size_t best_min_idx = 0;
  size_t best_max_idx = 0;

  const size_t max_seg_len = kMaxBlocks * N;
  for (size_t seg = 0; seg < count; seg += max_seg_len) {
    const size_t seg_len = HWY_MIN(count - seg, max_seg_len);
    const T* HWY_RESTRICT seg_in = in + seg;

    Vec<D> min0 = min_identity_vec;
    Vec<D> max0 = max_identity_vec;
    VU min_blocks0 = Set(du, kInvBase);
    VU max_blocks0 = Set(du, kInvBase);

    size_t i = 0;
    TU inv_block = kInvBase;

    if (seg_len >= N) {
      const Vec<D> init0 = LoadU(d, seg_in);
      if constexpr (IsFloat<T>()) {
        const Mask<D> nan0 = IsNaN(init0);
        min0 = IfThenElse(nan0, min_identity_vec, init0);
        max0 = IfThenElse(nan0, max_identity_vec, init0);
      } else {
        min0 = max0 = init0;
      }
      i = N;
      inv_block = static_cast<TU>(kInvBase - 1);

      for (; i + 4 * N <= seg_len;
           i += 4 * N, inv_block = static_cast<TU>(inv_block - 4)) {
        const Vec<D> v0 = LoadU(d, seg_in + i);
        const Vec<D> v1 = LoadU(d, seg_in + i + N);
        const Vec<D> v2 = LoadU(d, seg_in + i + 2 * N);
        const Vec<D> v3 = LoadU(d, seg_in + i + 3 * N);

        if constexpr (IsFloat<T>()) {
          const Mask<D> any_lt = Or(Or(Lt(v0, min0), Lt(v1, min0)),
                                    Or(Lt(v2, min0), Lt(v3, min0)));
          const Mask<D> any_gt = Or(Or(Gt(v0, max0), Gt(v1, max0)),
                                    Or(Gt(v2, max0), Gt(v3, max0)));
          if (HWY_UNLIKELY(!AllFalse(d, any_lt))) {
            const auto update_min = [&](Vec<D> v, TU blk) HWY_ATTR {
              const Mask<D> lt = Lt(v, min0);
              min0 = IfThenElse(lt, v, min0);
              min_blocks0 =
                  IfThenElse(RebindMask(du, lt), Set(du, blk), min_blocks0);
            };
            update_min(v0, inv_block);
            update_min(v1, static_cast<TU>(inv_block - 1));
            update_min(v2, static_cast<TU>(inv_block - 2));
            update_min(v3, static_cast<TU>(inv_block - 3));
          }
          if (HWY_UNLIKELY(!AllFalse(d, any_gt))) {
            const auto update_max = [&](Vec<D> v, TU blk) HWY_ATTR {
              const Mask<D> gt = Gt(v, max0);
              max0 = IfThenElse(gt, v, max0);
              max_blocks0 =
                  IfThenElse(RebindMask(du, gt), Set(du, blk), max_blocks0);
            };
            update_max(v0, inv_block);
            update_max(v1, static_cast<TU>(inv_block - 1));
            update_max(v2, static_cast<TU>(inv_block - 2));
            update_max(v3, static_cast<TU>(inv_block - 3));
          }
        } else {
          const Vec<D> min01 = Min(v0, v1);
          const Vec<D> min23 = Min(v2, v3);
          const Vec<D> min0123 = Min(min01, min23);
          const Mask<D> any_lt = Lt(min0123, min0);
          if (HWY_UNLIKELY(!AllFalse(d, any_lt))) {
            const VU b01 = IfThenElse(RebindMask(du, Lt(v1, v0)),
                                      Set(du, static_cast<TU>(inv_block - 1)),
                                      Set(du, inv_block));
            const VU b23 = IfThenElse(RebindMask(du, Lt(v3, v2)),
                                      Set(du, static_cast<TU>(inv_block - 3)),
                                      Set(du, static_cast<TU>(inv_block - 2)));
            const VU b0123 =
                IfThenElse(RebindMask(du, Lt(min23, min01)), b23, b01);
            min0 = IfThenElse(any_lt, min0123, min0);
            min_blocks0 =
                IfThenElse(RebindMask(du, any_lt), b0123, min_blocks0);
          }
          const Vec<D> max01 = Max(v0, v1);
          const Vec<D> max23 = Max(v2, v3);
          const Vec<D> max0123 = Max(max01, max23);
          const Mask<D> any_gt = Gt(max0123, max0);
          if (HWY_UNLIKELY(!AllFalse(d, any_gt))) {
            const VU b01 = IfThenElse(RebindMask(du, Gt(v1, v0)),
                                      Set(du, static_cast<TU>(inv_block - 1)),
                                      Set(du, inv_block));
            const VU b23 = IfThenElse(RebindMask(du, Gt(v3, v2)),
                                      Set(du, static_cast<TU>(inv_block - 3)),
                                      Set(du, static_cast<TU>(inv_block - 2)));
            const VU b0123 =
                IfThenElse(RebindMask(du, Gt(max23, max01)), b23, b01);
            max0 = IfThenElse(any_gt, max0123, max0);
            max_blocks0 =
                IfThenElse(RebindMask(du, any_gt), b0123, max_blocks0);
          }
        }
      }
    }

    for (; i + N <= seg_len; i += N, --inv_block) {
      const Vec<D> v = LoadU(d, seg_in + i);
      const VU block = Set(du, inv_block);
      const Mask<D> lt = Lt(v, min0);
      const Mask<D> gt = Gt(v, max0);
      min0 = IfThenElse(lt, v, min0);
      max0 = IfThenElse(gt, v, max0);
      min_blocks0 = IfThenElse(RebindMask(du, lt), block, min_blocks0);
      max_blocks0 = IfThenElse(RebindMask(du, gt), block, max_blocks0);
    }

    if (i < seg_len) {
      const size_t n = seg_len - i;
      const Vec<D> v = LoadNOr(min_identity_vec, d, seg_in + i, n);
      const VU block = Set(du, inv_block);
      const Mask<D> lt = Lt(v, min0);
      const Mask<D> gt = MaskedGt(FirstN(d, n), v, max0);
      min0 = IfThenElse(lt, v, min0);
      max0 = IfThenElse(gt, v, max0);
      min_blocks0 = IfThenElse(RebindMask(du, lt), block, min_blocks0);
      max_blocks0 = IfThenElse(RebindMask(du, gt), block, max_blocks0);
    }

    const T seg_min = ReduceMin(d, min0);
    const Mask<D> is_min = Eq(min0, Set(d, seg_min));
    const MU is_min_u = RebindMask(du, is_min);
    const TU min_inv = MaskedReduceMax(du, is_min_u, min_blocks0);
    const MU min_winners_u = MaskedEq(is_min_u, min_blocks0, Set(du, min_inv));
    const Mask<D> min_winners = RebindMask(d, min_winners_u);
    const size_t min_block = kMaxBlocks - static_cast<size_t>(min_inv);
    const size_t min_lane = FindKnownFirstTrue(d, min_winners);
    const size_t min_idx = seg + min_block * N + min_lane;

    const T seg_max = ReduceMax(d, max0);
    const Mask<D> is_max = Eq(max0, Set(d, seg_max));
    const MU is_max_u = RebindMask(du, is_max);
    const TU max_inv = MaskedReduceMax(du, is_max_u, max_blocks0);
    const MU max_winners_u = MaskedEq(is_max_u, max_blocks0, Set(du, max_inv));
    const Mask<D> max_winners = RebindMask(d, max_winners_u);
    const size_t max_block = kMaxBlocks - static_cast<size_t>(max_inv);
    const size_t max_lane = FindKnownFirstTrue(d, max_winners);
    const size_t max_idx = seg + max_block * N + max_lane;

    if (seg_min < best_min) {
      best_min = seg_min;
      best_min_idx = min_idx;
    }
    if (seg_max > best_max) {
      best_max = seg_max;
      best_max_idx = max_idx;
    }
  }

  return {best_min_idx, best_max_idx};
}

// NOLINTNEXTLINE(google-readability-namespace-comments)
}  // namespace HWY_NAMESPACE
}  // namespace hwy
HWY_AFTER_NAMESPACE();

#endif  // HIGHWAY_HWY_CONTRIB_ALGO_MINMAX_INL_H_
