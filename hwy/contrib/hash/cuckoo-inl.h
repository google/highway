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

// Static cuckoo hashing for u32 and u64 keys.
//
// Keys are assigned to 16-slot buckets (64 bytes = one cache line) via two
// hash functions (primary and secondary). Build-time placement uses
// Hopcroft-Karp maximum bipartite matching. Queries use SIMD to compare all
// 16 slots in a bucket simultaneously.
//
// Usage:
//   1. Call CuckooBuild() with your keys and desired epsilon.
//   2. The returned CuckooTable supports QueryOne() and QueryBatch().

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include <deque>
#include <utility>
#include <vector>

#include "hwy/aligned_allocator.h"
#include "hwy/base.h"
#include "hwy/cache_control.h"
#include "hwy/timer.h"

#if defined(HIGHWAY_HWY_CONTRIB_HASH_CUCKOO_INL_H_) == \
    defined(HWY_TARGET_TOGGLE)  // NOLINT
#ifdef HIGHWAY_HWY_CONTRIB_HASH_CUCKOO_INL_H_
#undef HIGHWAY_HWY_CONTRIB_HASH_CUCKOO_INL_H_
#else
#define HIGHWAY_HWY_CONTRIB_HASH_CUCKOO_INL_H_
#endif

#include "hwy/contrib/algo/find-inl.h"
#include "hwy/contrib/hash/hash-inl.h"
#include "hwy/contrib/random/random-inl.h"
#include "hwy/highway.h"

#if HWY_TARGET != HWY_SCALAR
HWY_BEFORE_NAMESPACE();
namespace hwy {
namespace HWY_NAMESPACE {

template <typename V>
HWY_INLINE auto GetRaw(V& v HWY_LIFETIME_BOUND, int) -> decltype(v.raw)& {
  return v.raw;
}

template <typename V>
HWY_INLINE auto GetRaw(const V& v HWY_LIFETIME_BOUND,
                       int) -> const decltype(v.raw)& {
  return v.raw;
}

template <typename V>
HWY_INLINE V& GetRaw(V& v HWY_LIFETIME_BOUND, ...) {
  return v;
}

template <typename V>
HWY_INLINE const V& GetRaw(const V& v HWY_LIFETIME_BOUND, ...) {
  return v;
}

// --------------------------------------------------------------------------
// CuckooTraits: policy parameters for cuckoo hashing.
// HashT must provide: LaneType typedef, operator()(LaneType), OneVec, TwoVec.
// KeyT is derived from HashT::LaneType.

template <typename HashT_ = WeakTwoMul, size_t kBucketSize_ = 0,
          size_t kMinBuckets_ = 1, bool kPow2_ = true, int kVerbosity_ = 0>
struct CuckooTraits {
  using HashT = HashT_;
  using KeyT = typename HashT::LaneType;

  static constexpr size_t kBucketSize =
      kBucketSize_ ? kBucketSize_ : 64 / sizeof(KeyT);
  static constexpr size_t kLogBucketSize = CeilLog2(kBucketSize);
  static constexpr bool kPow2 = kPow2_;
  static constexpr size_t kMinBuckets = kMinBuckets_;

  static constexpr int kVerbosity = kVerbosity_;

  static_assert((kBucketSize & (kBucketSize - 1)) == 0 && kBucketSize > 0,
                "kBucketSize must be a power of two");
  static_assert(!kPow2_ || ((kMinBuckets_ & (kMinBuckets_ - 1)) == 0 &&
                            kMinBuckets_ > 0),
                "kMinBuckets_ must be a power of two when kPow2_ is true");
};

// --------------------------------------------------------------------------
// CuckooConfig

template <typename Traits_ = CuckooTraits<>>
class CuckooConfigT {
 public:
  using Traits = Traits_;
  using KeyT = typename Traits::KeyT;

  CuckooConfigT() = default;
  explicit CuckooConfigT(size_t num_keys, double epsilon = 0.25)
      : num_keys_(num_keys), epsilon_(epsilon) {
    constexpr size_t kSlotsPerBucket = Traits::kBucketSize;
    constexpr size_t kMinBuckets = Traits::kMinBuckets;

    // Compute number of slots, rounded up to a multiple of kBucketSize.
    const size_t raw_slots =
        static_cast<size_t>(static_cast<double>(num_keys) * (1.0 + epsilon)) +
        1;
    const size_t min_buckets = DivCeil(raw_slots, kSlotsPerBucket);
    if constexpr (Traits::kPow2) {
      num_buckets_ = RoundUpToPow2(HWY_MAX(kMinBuckets, min_buckets));
      bucket_mask_ = num_buckets_ - 1;
    } else {
      num_buckets_ = HWY_MAX(min_buckets, kMinBuckets);
      // Ensure odd number of buckets for non-power-of-2. This is necessary to
      // gurantee that hash * num_buckets_ mod 2^64 is bijection even when hash
      // is u64 (2^46 and num_buckets_ must be coprime).
      num_buckets_ |= 1;
      bucket_mask_ = 0;
    }
    num_slots_ = num_buckets_ * kSlotsPerBucket;
    bucket_bits_ = hwy::CeilLog2(num_buckets_);
  }

  HWY_INLINE uint32_t BucketFromHash(uint32_t hash) const {
    if constexpr (Traits::kPow2) {
      return hash & bucket_mask_;
    } else {
      return static_cast<uint32_t>(
          (static_cast<uint64_t>(hash) * num_buckets_) >> 32);
    }
  }

  template <class DU32, class VU32 = Vec<DU32>>
  HWY_INLINE VU32 BucketFromHash(DU32 du32, VU32 hash) const {
    if constexpr (Traits::kPow2) {
      return And(hash, Set(du32, bucket_mask_));
    } else {
      return MulHigh(hash, Set(du32, static_cast<uint32_t>(NumBuckets())));
    }
  }

  size_t NumKeys() const { return num_keys_; }
  size_t NumSlots() const { return num_slots_; }
  size_t NumBuckets() const { return num_buckets_; }
  KeyT BucketMask() const { return bucket_mask_; }
  size_t BucketBits() const { return bucket_bits_; }
  double Epsilon() const { return epsilon_; }

 private:
  size_t num_keys_ = 0;
  size_t num_slots_ = 0;
  size_t num_buckets_ = 0;
  size_t bucket_bits_ = 0;
  double epsilon_ = 0.0;
  KeyT bucket_mask_ = 0;
};

// Backward-compatible alias.
using CuckooConfig = CuckooConfigT<>;

// --------------------------------------------------------------------------
// CuckooTable: query-time structure

template <typename Traits_ = CuckooTraits<>>
class CuckooTableT {
  using Traits = Traits_;
  using KeyT = typename Traits::KeyT;
  using HashT = typename Traits::HashT;
  using KeyType = KeyT;
  using HashType = HashT;

  static constexpr bool kPow2 = Traits::kPow2;

  // Internal constants.
  // Sentinel value for empty uint16_t fingerprint slots (tag=00).
  // Valid entries have tag 01 (primary) or 10 (secondary) and can never
  // match this value.
  static constexpr uint16_t kEmptyU16 = 0;

 public:
  // Sentinel value for empty slots. We reserve this value and keys must not
  // equal it.
  static constexpr KeyT kEmpty = ~KeyT{0};

  CuckooTableT() = default;
  CuckooTableT(CuckooConfigT<Traits> config, HashT hash_primary,
               HashT hash_secondary, AlignedVector<KeyT>&& slots,
               uint32_t num_primary)
      : config_(config),
        hash_primary_(hash_primary),
        hash_secondary_(hash_secondary),
        slots_(std::move(slots)),
        num_primary_(num_primary) {}

  CuckooTableT(const CuckooTableT&) = default;
  CuckooTableT& operator=(const CuckooTableT&) = default;
  CuckooTableT(CuckooTableT&&) = default;
  CuckooTableT& operator=(CuckooTableT&&) = default;

  static constexpr size_t kBucketSize = Traits::kBucketSize;
  // Used to multiply/shift bucket indices to get slot indices.
  static constexpr size_t kLogBucketSize = Traits::kLogBucketSize;

  bool IsEmpty() const { return config_.NumKeys() == 0; }
  const CuckooConfigT<Traits>& GetConfig() const HWY_LIFETIME_BOUND {
    return config_;
  }

  size_t AllocatedBytes() const {
    return slots_.size() * sizeof(KeyT) + slots_u16_.size() * sizeof(uint16_t);
  }

  const KeyT* Slots() const HWY_LIFETIME_BOUND { return slots_.data(); }
  KeyT* MutableSlots() HWY_LIFETIME_BOUND { return slots_.data(); }

  // Returns the number of keys placed in their primary bucket.
  uint32_t NumPrimary() const { return num_primary_; }

  // Hash accessors for external use.
  const HashT& HashPrimary() const HWY_LIFETIME_BOUND { return hash_primary_; }
  const HashT& HashSecondary() const HWY_LIFETIME_BOUND {
    return hash_secondary_;
  }

  // Scalar bucket offset: uses hash to determine bucket index.
  HWY_INLINE size_t PrimaryBucketOffset(KeyT key) const {
    const KeyT hash = hash_primary_(key);
    const uint32_t bucket_idx = config_.BucketFromHash(hash);
    return static_cast<size_t>(bucket_idx) * kBucketSize;
  }

  HWY_INLINE size_t SecondaryBucketOffset(KeyT key) const {
    const KeyT hash = hash_secondary_(key);
    const uint32_t bucket_idx = config_.BucketFromHash(hash);
    return static_cast<size_t>(bucket_idx) * kBucketSize;
  }

  // Query a single key. Returns true if found.
  HWY_INLINE bool QueryOne(KeyT key) const {
    if (QueryBucket(key, PrimaryBucketOffset(key))) return true;
    return QueryBucket(key, SecondaryBucketOffset(key));
  }

  // Query a single bucket (kBucketSize slots) for `key`.
  HWY_INLINE bool QueryBucket(KeyT key, uint32_t b) const {
    const CappedTag<KeyT, kBucketSize> d;
    HWY_LANES_CONSTEXPR size_t N = Lanes(d);
    const auto vkey = Set(d, key);
    const KeyT* base = slots_.data() + b;
    auto ne = SetMask(d, true);
    for (size_t i = 0; i < kBucketSize; i += N) {
      ne = MaskedNe(ne, vkey, Load(d, base + i));
    }
    return !AllTrue(d, ne);
  }

  // Scalar version: computes slot indices for a single key and returns hash
  // values for fingerprint computation.
  HWY_INLINE void LookupOneSlot(KeyT key, KeyT& h_pri, KeyT& h_sec,
                                size_t& s_pri, size_t& s_sec) const {
    h_pri = hash_primary_(key);
    h_sec = hash_secondary_(key);
    s_pri = static_cast<size_t>(config_.BucketFromHash(h_pri) * kBucketSize);
    s_sec = static_cast<size_t>(config_.BucketFromHash(h_sec) * kBucketSize);
  }

  template <class D, class V = Vec<D>>
  HWY_INLINE V PrimaryHash(D d, V vkeys) const {
    return hash_primary_.OneVec(d, vkeys);
  }

  template <class D, class V = Vec<D>>
  HWY_INLINE V SecondaryHash(D d, V vkeys) const {
    return hash_secondary_.OneVec(d, vkeys);
  }

  HWY_INLINE KeyT PrimaryHash1(KeyT key) const { return hash_primary_(key); }

  HWY_INLINE KeyT SecondaryHash1(KeyT key) const {
    return hash_secondary_(key);
  }

  template <class D, class V = Vec<D>>
  HWY_INLINE V BucketIdxFromHash(D d, V hash) const {
    if constexpr (kPow2) {
      return And(hash, Set(d, config_.BucketMask()));
    } else {
      return MulHigh(hash,
                     Set(d, static_cast<TFromD<D>>(config_.NumBuckets())));
    }
  }

  // Returns the slot index, i.e. bucket_idx * kBucketSize.
  template <class D, class V = Vec<D>>
  HWY_INLINE V BucketFromHash(D d, V hash) const {
    return ShiftLeft<kLogBucketSize>(BucketIdxFromHash(d, hash));
  }

  // Returns the bucket index alone (unlike BucketFromHash).
  HWY_INLINE size_t BucketIdxFromHash1(KeyT hash) const {
    if constexpr (kPow2) {
      return hash & config_.BucketMask();
    } else {
      if constexpr (sizeof(KeyT) == 4) {
        return MulHigh32(hash, config_.NumBuckets());
      } else {
        static_assert(HWY_HAVE_MULHIGH64);
        return MulHigh64(hash, config_.NumBuckets());
      }
    }
  }

  // Computes the primary and secondary slot indices for a vector of keys.
  // This is useful for when the slots contain custom payloads, which must be
  // compared by callers, because CuckooTable does not know their encoding.
  // Also returns the primary and secondary hash vectors so callers can extract
  // fingerprints without recomputing hashes.
  template <class D, class V = Vec<D>>
  HWY_INLINE void LookupSlotsAndHash(D d, V vkeys, V& b_pri, V& b_sec,
                                     V& h_pri) const {
    h_pri = PrimaryHash(d, vkeys);
    const V h_sec = SecondaryHash(d, vkeys);
    if constexpr (kPow2) {
      const TFromD<D> bucket_mask = config_.BucketMask();
      const V vmask = Set(d, bucket_mask);
      b_pri = ShiftLeft<kLogBucketSize>(And(h_pri, vmask));
      b_sec = ShiftLeft<kLogBucketSize>(And(h_sec, vmask));
    } else {
      const V vparam = Set(d, static_cast<TFromD<D>>(config_.NumBuckets()));
      b_pri = ShiftLeft<kLogBucketSize>(MulHigh(h_pri, vparam));
      b_sec = ShiftLeft<kLogBucketSize>(MulHigh(h_sec, vparam));
    }
  }

  // SIMD set membership for N u32 keys, checking both primary and secondary
  // buckets. Returns "not-found" mask (true = key NOT in set), matching
  // Cuckoo2x2. `keys` must point to N aligned uint32_t values.
  //
  // If kPrecomputeSecondary is true, both primary and secondary bucket offsets
  // are computed upfront via SIMD, which is beneficial for small epsilon where
  // most keys need the secondary check. If false (default), secondary bucket
  // offsets are computed on-the-fly only for lanes that missed in the primary.
  template <bool kPrecomputeSecondary = false, class DU32,
            class MU32 = Mask<DU32>>
  HWY_INLINE MU32 QueryBatch(DU32 du32,
                             const uint32_t* HWY_RESTRICT keys) const {
    using VU32 = Vec<DU32>;
    HWY_LANES_CONSTEXPR size_t N = Lanes(du32);

    const uint32_t* base_slots = slots_.data();

    const VU32 vkeys = Load(du32, keys);

    HWY_ALIGN uint32_t pri_offsets[MaxLanes(du32)];

    // Compute primary bucket offsets for all N lanes.
    VU32 h_pri = hash_primary_.OneVec(du32, vkeys);
    const VU32 bkt_pri = config_.BucketFromHash(du32, h_pri);
    const VU32 first_slot_pri = ShiftLeft<kLogBucketSize>(bkt_pri);
    Store(first_slot_pri, du32, pri_offsets);

    // Optionally precompute secondary bucket offsets for all N lanes.
    HWY_ALIGN uint32_t sec_offsets[MaxLanes(du32)];
    if constexpr (kPrecomputeSecondary) {
      VU32 h_sec = hash_secondary_.OneVec(du32, vkeys);
      const VU32 bkt_sec = config_.BucketFromHash(du32, h_sec);
      const VU32 first_slot_sec = ShiftLeft<kLogBucketSize>(bkt_sec);
      Store(first_slot_sec, du32, sec_offsets);
    }

    if constexpr (kPrefetchMode == PrefetchMode::kGather) {
      const RebindToSigned<decltype(du32)> di32;
      VU32 g0 = GatherIndex(du32, base_slots, BitCast(di32, first_slot_pri));
#if defined(HWY_X86_GCC_INLINE_ASM_VEC_CONSTRAINT)
      asm volatile(
          ""
          : "+" HWY_X86_GCC_INLINE_ASM_VEC_CONSTRAINT(GetRaw(g0, 0))::"memory");
#elif HWY_COMPILER_GCC || HWY_COMPILER_CLANG
      asm volatile("" : : "g"(GetRaw(g0, 0)) : "memory");
#endif
    }
    if constexpr (kPrefetchMode == PrefetchMode::kPrefetch) {
      for (size_t lane = 0; lane < N; ++lane) {
        hwy::Prefetch(base_slots + pri_offsets[lane]);
      }
    }

    // Pass 1: check all primary buckets.
    HWY_ALIGN uint32_t found_arr[MaxLanes(du32)];
    HWY_ALIGN uint32_t miss_idx[MaxLanes(du32)];
    size_t num_miss = 0;
    for (size_t lane = 0; lane < N; ++lane) {
      found_arr[lane] = QueryBucket(keys[lane], pri_offsets[lane]) ? 1u : 0u;
      miss_idx[num_miss] = lane;
      num_miss += found_arr[lane] == 0;
    }

    // Pass 2: check secondary buckets only for lanes that missed.
    for (size_t j = 0; j < num_miss; ++j) {
      const uint32_t lane = miss_idx[j];
      if constexpr (kPrecomputeSecondary) {
        found_arr[lane] = QueryBucket(keys[lane], sec_offsets[lane]) ? 1u : 0u;
      } else {
        const uint32_t key = keys[lane];
        const uint32_t b2 = SecondaryBucketOffset(key);
        found_arr[lane] = QueryBucket(key, b2) ? 1u : 0u;
      }
    }

    // Return not-found mask: true = key NOT in set.
    const VU32 result = Load(du32, found_arr);
    return Eq(result, Zero(du32));
  }

  // Returns true if the U16 fingerprint table has been built.
  bool HasU16Slots() const { return !slots_u16_.empty(); }

  // --------------------------------------------------------------------------
  // U16 fingerprint support: approximate set membership using 14-bit
  // fingerprints plus 2-bit tags, following the `Cuckoo2x2` approach.
  //
  // Each uint16_t slot stores:
  //   bits 0-13: 14-bit fingerprint (bits 18-31 of the hash / product)
  //   bits 14-15: 2-bit tag (01=primary, 10=secondary, 00=empty)
  //
  // Empty entries (tag=00) can never match, since valid entries always have
  // tag 01 or 10. This eliminates sentinel collisions.
  //
  // Requires num_buckets >= 2^18 so that bits 0-17 fully govern bucket
  // selection and bits 18-31 are independent fingerprint bits.

  // Tag constants for primary and secondary hash functions.
  static constexpr uint16_t kTagPrimary = 0x4000;    // bit 14 = tag 01
  static constexpr uint16_t kTagSecondary = 0x8000;  // bit 15 = tag 10

  // Minimum number of buckets required for the U16 fingerprint scheme.
  // With 18 bits for bucket selection, bits 18-31 are free for fingerprinting.
  static constexpr uint32_t kMinBucketsU16 = 1u << 18;  // 262144

  // Computes a 14-bit fingerprint (bits 18-31 of hash / product) plus the
  // given 2-bit tag. The result is a uint16_t with bits 0-13 = fingerprint and
  // bits 14-15 = tag.
  HWY_INLINE uint16_t FingerprintU16(uint32_t hash, uint16_t tag) const {
    if constexpr (kPow2) {
      return static_cast<uint16_t>((hash >> 18) | tag);
    } else {
      const uint64_t product =
          static_cast<uint64_t>(hash) * config_.NumBuckets();
      const uint16_t fp14 = static_cast<uint16_t>((product >> 18) & 0x3FFF);
      return static_cast<uint16_t>(fp14 | tag);
    }
  }

  // TODO: maybe this is no longer necessary, because callers can define their
  // own slot layout and do comparisons themselves.

  // Builds the U16 fingerprint table from the existing key slots. For each
  // occupied slot, determines which hash function placed the key there
  // (primary or secondary) and stores the 14-bit fingerprint + 2-bit tag.
  // Must be called after CuckooBuild.
  template <typename K = KeyT, HWY_IF_T_SIZE(K, 4)>
  void BuildU16Slots() {
    HWY_ASSERT_M(config_.NumBuckets() >= kMinBucketsU16,
                 "U16 fingerprints require >= 2^18 buckets");
    const uint32_t num_slots = config_.NumSlots();
    slots_u16_.resize(num_slots, kEmptyU16);
    for (uint32_t s = 0; s < num_slots; ++s) {
      if (slots_[s] == kEmpty) continue;
      const uint32_t key = slots_[s];
      const uint32_t bucket = s / kBucketSize;
      const uint32_t h1 = hash_primary_(key);
      if (config_.BucketFromHash(h1) == bucket) {
        slots_u16_[s] = FingerprintU16(h1, kTagPrimary);
      } else {
        const uint32_t h2 = hash_secondary_(key);
        HWY_DASSERT(config_.BucketFromHash(h2) == bucket);
        slots_u16_[s] = FingerprintU16(h2, kTagSecondary);
      }
    }
    slots_.clear();
    slots_.shrink_to_fit();
  }

  // Query a single bucket (16 slots) of uint16_t fingerprints.
  HWY_INLINE bool QueryBucketU16(uint16_t fp, uint32_t slot) const {
    const CappedTag<uint16_t, kBucketSize> d;
    HWY_LANES_CONSTEXPR size_t N = Lanes(d);
    const auto vfp = Set(d, fp);
    const uint16_t* base = slots_u16_.data() + slot;
    auto ne = SetMask(d, true);
    for (size_t i = 0; i < kBucketSize; i += N) {
      ne = MaskedNe(ne, vfp, Load(d, base + i));
    }
    return !AllTrue(d, ne);
  }

  // Query a single key using U16 fingerprints. Returns true if found
  // (may return false positives).
  HWY_INLINE bool QueryOneU16(uint32_t key) const {
    const uint32_t h1 = hash_primary_(key);
    const uint16_t fp1 = FingerprintU16(h1, kTagPrimary);
    const uint32_t b1 = config_.BucketFromHash(h1) * kBucketSize;
    if (QueryBucketU16(fp1, b1)) return true;
    const uint32_t h2 = hash_secondary_(key);
    const uint16_t fp2 = FingerprintU16(h2, kTagSecondary);
    const uint32_t b2 = config_.BucketFromHash(h2) * kBucketSize;
    return QueryBucketU16(fp2, b2);
  }

  // SIMD set membership for N u32 keys using U16 fingerprints. Returns
  // "not-found" mask (true = key NOT in set). This is an approximate query:
  // it will find all true members but may have false positives.
  //
  // If kPrecomputeSecondary is true, both primary and secondary hashes are
  // computed upfront. If false (default), secondary hashes are computed
  // on-the-fly only for lanes that missed in the primary.

  // Details on U16 and non-power-of-2 option:
  // Computes bucket and 16-bit tag from hash and NumBuckets:
  //   Note that product is bijection from [0, 2^32) to [0, 2^64) due to
  //   requirement that NumBuckets must be odd.
  //   product = (uint64_t)h * (uint64_t)NumBuckets
  //   bucket  = (uint32_t)(product >> 32) // Upper 32 bits
  //   tag = 2-bit tag padded to 16b bits (2 bits are MSB)
  //   fp  = (uint16_t)(((product >> 18) & 0xFFFF) | tag) // Bits [18:31] + tag
  //
  // For NumBuckets >= 2^18, this mapping is exact. Thus, no two distinct hashes
  // can match on both bucket and fp (fingerprint):
  // If two keys k1 and k2 match
  // on both bucket and fp, then their 64-bit products agree on bits [18:63], so
  // |h1 * bucket_size - h2 * bucket_size| < 2^18 and since
  // NumBuckets >= 2^18, that forces |h1 - h2| < 1, so h1 = h2. The power-of-2
  // case is just the special case where the multiply is a shift.
  //
  // Uses MulEven/MulOdd to compute both outputs from a single pair of
  // widening multiplies (2 pmuludq on x86), rather than MulHigh + Mul
  // which costs 3 multiplies on x86 (MulHigh is emulated via MulEven +
  // MulOdd + InterleaveOdd, then Mul adds another pmulld).
  template <bool kPrecomputeSecondary = false, class DU32,
            class MU32 = Mask<DU32>, typename K = KeyT, HWY_IF_T_SIZE(K, 4)>
  HWY_INLINE MU32 QueryBatchU16(DU32 du32,
                                const uint32_t* HWY_RESTRICT keys) const {
    using VU32 = Vec<DU32>;
    const RepartitionToNarrow<DU32> du16;
    using VU16 = Vec<decltype(du16)>;
    HWY_LANES_CONSTEXPR size_t N = Lanes(du32);
    const VU32 vparam =
        Set(du32, kPow2 ? config_.BucketMask()
                        : static_cast<uint32_t>(config_.NumBuckets()));

    const VU32 vkeys = Load(du32, keys);

    // Compute primary hashes for all lanes.
    const VU32 h_pri = hash_primary_.OneVec(du32, vkeys);

    // Extract primary bucket offsets (bucket_idx * 16).
    HWY_ALIGN uint32_t pri_offsets[MaxLanes(du32)];
    HWY_ALIGN uint16_t pri_fps[MaxLanes(du16)];

    if constexpr (kPow2) {
      const VU32 bkt_pri = And(h_pri, vparam);
      const VU32 first_slot_pri = ShiftLeft<kLogBucketSize>(bkt_pri);
      Store(first_slot_pri, du32, pri_offsets);

      const VU16 fp_pri =
          Or(ShiftRight<2>(BitCast(du16, h_pri)), Set(du16, kTagPrimary));
      Store(fp_pri, du16, pri_fps);
    } else {
      // Widening multiply: compute both bucket and fingerprint from
      // a single pair of MulEven/MulOdd, avoiding redundant multiplies.
      const auto prod_even_pri = BitCast(du32, MulEven(h_pri, vparam));
      const auto prod_odd_pri = BitCast(du32, MulOdd(h_pri, vparam));

      // Bucket: upper 32 bits of each product.
      const VU32 bkt_pri = InterleaveOdd(du32, prod_even_pri, prod_odd_pri);
      const VU32 first_slot_pri = ShiftLeft<kLogBucketSize>(bkt_pri);
      Store(first_slot_pri, du32, pri_offsets);

      // Fingerprint: lower 32 bits → BitCast to u16 → odd u16 lanes have
      // bits [16:31]. ShiftRight<2> yields the 14-bit fingerprint.
      const VU32 lo_pri = InterleaveEven(du32, prod_even_pri, prod_odd_pri);
      const VU16 fp_pri =
          Or(ShiftRight<2>(BitCast(du16, lo_pri)), Set(du16, kTagPrimary));
      Store(fp_pri, du16, pri_fps);
    }

    // Optionally precompute secondary hashes with tag 10.
    HWY_ALIGN uint32_t sec_offsets[MaxLanes(du32)];
    HWY_ALIGN uint16_t sec_fps[MaxLanes(du16)];
    if constexpr (kPrecomputeSecondary) {
      const VU32 h_sec = hash_secondary_.OneVec(du32, vkeys);
      if constexpr (kPow2) {
        const VU32 bkt_sec = And(h_sec, vparam);
        const VU32 first_slot_sec = ShiftLeft<kLogBucketSize>(bkt_sec);
        Store(first_slot_sec, du32, sec_offsets);

        const VU16 fp_sec =
            Or(ShiftRight<2>(BitCast(du16, h_sec)), Set(du16, kTagSecondary));
        Store(fp_sec, du16, sec_fps);
      } else {
        // Same widening-multiply optimization as above.
        const auto prod_even_sec = BitCast(du32, MulEven(h_sec, vparam));
        const auto prod_odd_sec = BitCast(du32, MulOdd(h_sec, vparam));

        const VU32 bkt_sec = InterleaveOdd(du32, prod_even_sec, prod_odd_sec);
        const VU32 first_slot_sec = ShiftLeft<kLogBucketSize>(bkt_sec);
        Store(first_slot_sec, du32, sec_offsets);

        const VU32 lo_sec = InterleaveEven(du32, prod_even_sec, prod_odd_sec);
        const VU16 fp_sec =
            Or(ShiftRight<2>(BitCast(du16, lo_sec)), Set(du16, kTagSecondary));
        Store(fp_sec, du16, sec_fps);
      }
    }

    if constexpr (kPrefetchMode == PrefetchMode::kPrefetch) {
      const uint16_t* base_u16 = slots_u16_.data();
      for (size_t lane = 0; lane < N; ++lane) {
        hwy::Prefetch(base_u16 + pri_offsets[lane]);
      }
    }

    // Pass 1: check all primary buckets.
    // Odd u16 indices hold the top-16-bit fingerprints, so use lane*2+1.
    HWY_ALIGN uint32_t found_arr[MaxLanes(du32)];
    size_t num_miss = 0;
    HWY_ALIGN uint32_t miss_idx[MaxLanes(du32)];
    for (size_t lane = 0; lane < N; ++lane) {
      found_arr[lane] =
          QueryBucketU16(pri_fps[lane * 2 + 1], pri_offsets[lane]) ? 1u : 0u;
      miss_idx[num_miss] = lane;
      num_miss += found_arr[lane] == 0;
    }

    // Pass 2: check secondary buckets only for lanes that missed.
    for (size_t j = 0; j < num_miss; ++j) {
      const uint32_t lane = miss_idx[j];
      if constexpr (kPrecomputeSecondary) {
        found_arr[lane] =
            QueryBucketU16(sec_fps[lane * 2 + 1], sec_offsets[lane]) ? 1u : 0u;
      } else {
        const uint32_t key = keys[lane];
        const uint32_t h2 = hash_secondary_(key);
        const uint16_t fp2 = FingerprintU16(h2, kTagSecondary);
        const uint32_t slot2 = config_.BucketFromHash(h2) * kBucketSize;
        found_arr[lane] = QueryBucketU16(fp2, slot2) ? 1u : 0u;
      }
    }

    // Return not-found mask: true = key NOT in set.
    const VU32 result = Load(du32, found_arr);
    return Eq(result, Zero(du32));
  }

 private:
  enum class PrefetchMode { kGather, kPrefetch };
  static constexpr PrefetchMode kPrefetchMode = PrefetchMode::kPrefetch;

  CuckooConfigT<Traits> config_;
  HashT hash_primary_;
  HashT hash_secondary_;
  AlignedVector<KeyT> slots_;
  AlignedVector<uint16_t> slots_u16_;
  uint32_t num_primary_ = 0;
};

// Backward-compatible alias.
using CuckooTable = CuckooTableT<>;

// --------------------------------------------------------------------------
// Build algorithms, statistics, and metrics

enum class CuckooBuildAlgo {
  // Basic Hopcroft-Karp BFS+DFS bipartite matching. Runs in O(num_slots *
  // log(num_slots)) (see paper Bast et al. "Matching algorithms are fast in
  // sparse random graphs"). Produces decent primiary placement but not
  // Min-cost augmenting paths (Dietzfelbinger et al. "Cuckoo Hashing with
  // maximized. For maximized primary placement, use kMinCost, but kHopcroftKarp
  // is faster.
  kHopcroftKarp,
  // Min-cost augmenting paths (Dietzfelbinger et al. "Cuckoo Hashing with
  // Pages"). Finds placement of keys maximizing number of keys in primary
  // buckets. Reduces number of cache misses for positive queries.
  kMinCost,
  // Local Search Allocation (Khosla and Anand). Runs in O(num_slots) times.
  // Use for fast placement of keys when primary placement maximization is not
  // needed.
  kLocalSearch,
};

struct CuckooBuildStats {
  bool success = false;
  uint32_t num_primary = 0;                 // keys in primary bucket
  uint32_t global_seed = 0;                 // seed that succeeded
  uint32_t attempts = 0;                    // number of attempts tried
  uint32_t num_unmatched_after_greedy = 0;  // keys with both buckets full

  // If collect_path_cost_stats is true, populates paths_per_path_cost where
  // paths_per_path_cost[g] is the number of augmenting paths found at cost g.
  bool collect_path_cost_stats = false;
  std::vector<uint32_t> paths_per_path_cost;
};

// --------------------------------------------------------------------------
// CuckooBuilder: Hopcroft-Karp bipartite matching

template <typename Traits_ = CuckooTraits<>>
class CuckooBuilderT {
  using Traits = Traits_;
  using KeyT = typename Traits::KeyT;
  using HashT = typename Traits::HashT;
  static constexpr uint32_t kUnmatched = ~uint32_t{0};
  static constexpr size_t kBucketSize = Traits::kBucketSize;
  static constexpr int kVerbosity = Traits::kVerbosity;

 public:
  explicit CuckooBuilderT(CuckooConfigT<Traits> config)
      : config_(config),
        num_keys_(config.NumKeys()),
        num_slots_(config.NumSlots()),
        num_buckets_(config.NumBuckets()) {}

  // Attempts to build with a given pair of hash functions.
  // Returns true on success (all keys matched).
  bool Build(const KeyT* keys, HashT hash_primary, HashT hash_secondary,
             CuckooBuildAlgo algo = CuckooBuildAlgo::kHopcroftKarp,
             CuckooBuildStats* stats = nullptr) {
    if (kVerbosity >= 2 && num_keys_ >= kMinKeysThresholdLog) {
      fprintf(stderr, "  CuckooBuilder::Build starting (algo=%d)...\n",
              static_cast<int>(algo));
    }
    auto t_build_start = platform::Now();
    hash_primary_ = hash_primary;
    hash_secondary_ = hash_secondary;

    // Compute bucket assignments for each key.
    primary_bucket_.resize(num_keys_);
    secondary_bucket_.resize(num_keys_);
    for (uint32_t i = 0; i < num_keys_; ++i) {
      primary_bucket_[i] = config_.BucketFromHash(hash_primary_(keys[i]));
      secondary_bucket_[i] = config_.BucketFromHash(hash_secondary_(keys[i]));
    }

    // Initialize matching arrays.
    match_key_to_slot_.assign(num_keys_, kUnmatched);
    match_slot_to_key_.assign(num_slots_, kUnmatched);

    // Track the next free slot in each bucket for O(1) greedy assignment.
    bucket_fill_.assign(num_buckets_, 0);

    // --- Greedy phase 1: assign keys to primary buckets ---
    uint32_t matching_size = 0;
    for (uint32_t k = 0; k < num_keys_; ++k) {
      const uint32_t b = primary_bucket_[k];
      if (bucket_fill_[b] < kBucketSize) {
        const uint32_t slot = b * kBucketSize + bucket_fill_[b];
        match_key_to_slot_[k] = slot;
        match_slot_to_key_[slot] = k;
        ++bucket_fill_[b];
        ++matching_size;
      }
    }
    const uint32_t phase1_matches = matching_size;

    // --- Greedy phase 2: assign remaining keys to secondary buckets ---
    uint32_t phase2_matches = 0;
    for (uint32_t k = 0; k < num_keys_; ++k) {
      if (match_key_to_slot_[k] != kUnmatched) continue;  // already placed
      const uint32_t b = secondary_bucket_[k];
      if (bucket_fill_[b] < kBucketSize) {
        const uint32_t slot = b * kBucketSize + bucket_fill_[b];
        match_key_to_slot_[k] = slot;
        match_slot_to_key_[slot] = k;
        ++bucket_fill_[b];
        ++matching_size;
        ++phase2_matches;
      }
    }

    if (matching_size == num_keys_) {
      if (stats) stats->num_unmatched_after_greedy = 0;
      if (kVerbosity >= 2 && num_keys_ >= kMinKeysThresholdLog) {
        auto t_greedy_end = platform::Now();
        double greedy_ms = (t_greedy_end - t_build_start) * 1000;
        fprintf(stderr,
                "  Greedy phase finished in %.2f ms: Phase 1 matched=%u, "
                "Phase 2 matched=%u, Total matched=%u/%zu, unmatched=0\n",
                greedy_ms, phase1_matches, phase2_matches, matching_size,
                num_keys_);
      }
      return true;
    }

    std::vector<uint32_t> unmatched_keys;
    unmatched_keys.reserve(num_keys_ - matching_size);
    for (uint32_t k = 0; k < num_keys_; ++k) {
      if (match_key_to_slot_[k] == kUnmatched) {
        unmatched_keys.push_back(k);
      }
    }
    if (stats) {
      stats->num_unmatched_after_greedy =
          static_cast<uint32_t>(unmatched_keys.size());
    }

    if (kVerbosity >= 2 && num_keys_ >= kMinKeysThresholdLog) {
      auto t_greedy_end = platform::Now();
      double greedy_ms = (t_greedy_end - t_build_start) * 1000;
      fprintf(stderr,
              "  Greedy phase finished in %.2f ms: Phase 1 matched=%u, "
              "Phase 2 matched=%u, Total matched=%u/%zu, unmatched=%zu\n",
              greedy_ms, phase1_matches, phase2_matches, matching_size,
              num_keys_, unmatched_keys.size());
    }

    dist_.resize(num_keys_);
    min_cost_dist_.resize(num_keys_);

    if (algo == CuckooBuildAlgo::kMinCost) {
      // Phase 3: (Min-Cost): Algorithm 1 from Section 3.1 of
      // Dietzfelbinger et al. "Cuckoo Hashing with Pages". This algorithm
      // gradually finds augmenting paths of increasing cost (variable
      // cur_path_cost).
      BuildCuckooGraphRepresentation();

      const int32_t kInfCost = 1000000;
      layer_L_.assign(num_keys_, -1);
      layer_R_.assign(num_slots_, -1);
      cost_L_.assign(num_keys_, kInfCost);
      cost_R_.assign(num_slots_, kInfCost);
      visited_R_.assign(num_slots_, 0);

      dirty_L_.clear();
      dirty_R_.clear();
      dirty_vis_R_.clear();

      // Cost of augmenting paths, starting with cost 1 since after phase 1 and
      // 2, paths of cost 0 do not exist. Note that although cost of path always
      // non-negative, we use int32_t for consistency when comparing it with
      // partial path cost that can be negative.
      int32_t cur_path_cost = 1;
      uint32_t phase3_matches = 0;
      if (stats && stats->collect_path_cost_stats) {
        stats->paths_per_path_cost.clear();
      }
      auto t_phase3_start = platform::Now();

      while (matching_size < num_keys_ &&
             cur_path_cost <= static_cast<int32_t>(num_keys_)) {
        std::vector<uint32_t> unmatched_L;
        unmatched_L.reserve(num_keys_ - matching_size);
        for (uint32_t i = 0; i < num_keys_; ++i) {
          if (match_key_to_slot_[i] == kUnmatched) {
            unmatched_L.push_back(i);
          }
        }
        if (unmatched_L.empty()) break;

        if (kVerbosity >= 3 && num_keys_ >= kMinKeysThresholdLog) {
          fprintf(stderr, "\n  cur_path_cost=%d, unmatched=%zu\n",
                  cur_path_cost, unmatched_L.size());
        }

        bool found_paths_cur_path_cost = true;
        uint32_t round_for_cur_path_cost = 0;

        while (found_paths_cur_path_cost) {
          found_paths_cur_path_cost = false;
          ++round_for_cur_path_cost;

          std::vector<uint32_t> R0;
          if (!BFS_MinCost(cur_path_cost, unmatched_L, R0)) {
            break;
          }

          auto t_dfs_start = platform::Now();
          for (uint32_t idx : dirty_vis_R_) visited_R_[idx] = 0;
          dirty_vis_R_.clear();

          uint32_t paths_found = 0;

          for (uint32_t r : R0) {
            if (!visited_R_[r]) {
              if (DFS_MinCost(r)) {
                found_paths_cur_path_cost = true;
                ++matching_size;
                ++paths_found;
                ++phase3_matches;
              }
            }
          }

          for (uint32_t idx : dirty_R_) {
            if (visited_R_[idx]) dirty_vis_R_.push_back(idx);
          }
          for (uint32_t r : R0) {
            if (visited_R_[r]) dirty_vis_R_.push_back(r);
          }
          auto t_dfs_end = platform::Now();

          if (kVerbosity >= 3 && num_keys_ >= kMinKeysThresholdLog) {
            double dfs_ms = (t_dfs_end - t_dfs_start) * 1000;
            fprintf(
                stderr,
                "    round %u: |R0|=%zu, paths=%u, matched=%u/%zu, DFS=%.2f "
                "ms\n",
                round_for_cur_path_cost, R0.size(), paths_found, matching_size,
                num_keys_, dfs_ms);
          }

          if (stats && stats->collect_path_cost_stats && paths_found > 0) {
            if (stats->paths_per_path_cost.size() <=
                static_cast<size_t>(cur_path_cost)) {
              stats->paths_per_path_cost.resize(
                  static_cast<size_t>(cur_path_cost) + 1, 0);
            }
            stats->paths_per_path_cost[static_cast<size_t>(cur_path_cost)] +=
                paths_found;
          }

          std::vector<uint32_t> new_unmatched;
          new_unmatched.reserve(unmatched_L.size() - paths_found);
          for (uint32_t i : unmatched_L) {
            if (match_key_to_slot_[i] == kUnmatched) {
              new_unmatched.push_back(i);
            }
          }
          unmatched_L = std::move(new_unmatched);
        }

        ++cur_path_cost;
      }
      MaybeLogPhase3Stats(t_phase3_start, phase3_matches);
      return matching_size == num_keys_;
    } else if (algo == CuckooBuildAlgo::kLocalSearch) {
      // --- Phase 3: Local Search Allocation (LSA) ---
      // From Khosla & Anand: "A Faster Algorithm for Cuckoo Insertion and
      // Bipartite Matching in Large Graphs".
      uint32_t phase3_matches = 0;
      auto t_phase3_start = platform::Now();

      labels_.assign(num_buckets_, 0);
      AesCtrEngine engine(/*deterministic=*/true);
      RngStream rng(engine, 0);

      const uint32_t max_label = (num_buckets_ > 1) ? (num_buckets_ - 1) : 1u;
      const size_t max_total_moves =
          static_cast<size_t>(num_keys_) * 128 + 10000;
      size_t total_moves = 0;

      for (uint32_t init_k : unmatched_keys) {
        if (match_key_to_slot_[init_k] != kUnmatched) continue;
        uint32_t cur_key = init_k;
        bool placed = false;

        while (!placed) {
          if (++total_moves >= max_total_moves) {
            MaybeLogPhase3Stats(t_phase3_start, phase3_matches);
            return false;
          }

          const uint32_t b1 = primary_bucket_[cur_key];
          const uint32_t b2 = secondary_bucket_[cur_key];

          // Choose vertex v among the choices of cur_key with minimum label.
          const uint32_t v = (labels_[b1] <= labels_[b2]) ? b1 : b2;
          const uint32_t u = (v == b1) ? b2 : b1;

          if (labels_[v] >= max_label) {
            MaybeLogPhase3Stats(t_phase3_start, phase3_matches);
            return false;
          }

          if (bucket_fill_[v] == kBucketSize) {
            // Bucket v is full (Items(v) == s).
            // Update label: L(v) = 1 + min(L(u) | u != v and u in choices).
            labels_[v] = 1 + labels_[u];

            // Choose an item randomly from the s items in bucket v.
            const uint32_t slot_idx =
                static_cast<uint32_t>(rng() & (kBucketSize - 1));
            const uint32_t slot = v * kBucketSize + slot_idx;
            const uint32_t evicted_key = match_slot_to_key_[slot];
            HWY_ASSERT(evicted_key != kUnmatched);

            match_key_to_slot_[cur_key] = slot;
            match_slot_to_key_[slot] = cur_key;

            cur_key = evicted_key;
          } else {
            // Bucket v has space (Items(v) < s). Place cur_key in v.
            const uint32_t slot = v * kBucketSize + bucket_fill_[v];
            match_key_to_slot_[cur_key] = slot;
            match_slot_to_key_[slot] = cur_key;
            ++bucket_fill_[v];
            ++matching_size;
            ++phase3_matches;
            placed = true;
          }
        }
      }
      MaybeLogPhase3Stats(t_phase3_start, phase3_matches);
      return matching_size == num_keys_;
    } else {
      // --- Phase 3: Hopcroft-Karp for remaining unmatched keys ---
      uint32_t phase3_matches = 0;
      auto t_phase3_start = platform::Now();
      while (BFS(unmatched_keys)) {
        std::vector<uint32_t> next_unmatched;
        next_unmatched.reserve(unmatched_keys.size());
        for (uint32_t k : unmatched_keys) {
          if (DFS(k)) {
            ++matching_size;
            ++phase3_matches;
          } else {
            next_unmatched.push_back(k);
          }
        }
        unmatched_keys = std::move(next_unmatched);
      }
      MaybeLogPhase3Stats(t_phase3_start, phase3_matches);
      return matching_size == num_keys_;
    }
  }

  // Build the CuckooTableT from a successful matching.
  CuckooTableT<Traits> Take(const KeyT* keys) {
    AlignedVector<KeyT> slots(num_slots_);
    // Fill with sentinel.
    for (uint32_t i = 0; i < num_slots_; ++i) {
      slots[i] = static_cast<KeyT>(~KeyT{0});
    }

    uint32_t num_primary = 0;
    for (uint32_t k = 0; k < num_keys_; ++k) {
      const uint32_t slot = match_key_to_slot_[k];
      HWY_ASSERT(slot != kUnmatched);
      HWY_ASSERT(slots[slot] == static_cast<KeyT>(~KeyT{0}));
      slots[slot] = keys[k];

      // Check if this key ended up in its primary bucket.
      const uint32_t bucket_of_slot = slot / kBucketSize;
      if (bucket_of_slot == primary_bucket_[k]) {
        ++num_primary;
      }
    }

    CuckooTableT<Traits> table(config_, hash_primary_, hash_secondary_,
                               std::move(slots), num_primary);
    return table;
  }

 private:
  static constexpr uint32_t kMinKeysThresholdLog = 1 << 21;

  void MaybeLogPhase3Stats(double t_phase3_start, uint32_t phase3_matches) {
    if (num_keys_ < kMinKeysThresholdLog) return;
    auto t_phase3_end = platform::Now();
    double phase_ms = (t_phase3_end - t_phase3_start) * 1000;
    if (kVerbosity >= 2) {
      fprintf(stderr, "  Phase 3 completed in %.2f ms: matched=%u\n", phase_ms,
              phase3_matches);
    }
  }

  void BuildCuckooGraphRepresentation() {
    std::vector<uint32_t> prim_count(num_buckets_, 0);
    std::vector<uint32_t> sec_count(num_buckets_, 0);
    for (uint32_t i = 0; i < num_keys_; ++i) {
      prim_count[primary_bucket_[i]]++;
      if (primary_bucket_[i] != secondary_bucket_[i]) {
        sec_count[secondary_bucket_[i]]++;
      }
    }

    prim_offset_.assign(num_buckets_ + 1, 0);
    sec_offset_.assign(num_buckets_ + 1, 0);
    for (uint32_t b = 0; b < num_buckets_; ++b) {
      prim_offset_[b + 1] = prim_offset_[b] + prim_count[b];
      sec_offset_[b + 1] = sec_offset_[b] + sec_count[b];
    }

    prim_keys_.assign(prim_offset_[num_buckets_], 0);
    sec_keys_.assign(sec_offset_[num_buckets_], 0);

    prim_count.assign(num_buckets_, 0);
    sec_count.assign(num_buckets_, 0);
    for (uint32_t i = 0; i < num_keys_; ++i) {
      uint32_t b = primary_bucket_[i];
      prim_keys_[prim_offset_[b] + prim_count[b]++] = i;
      if (primary_bucket_[i] != secondary_bucket_[i]) {
        b = secondary_bucket_[i];
        sec_keys_[sec_offset_[b] + sec_count[b]++] = i;
      }
    }
  }

  // BFS phase of Algorithm 1 (Section 3.1) with cost relaxation from paper
  // Dietzfelbinger et al. "Cuckoo Hashing with Pages".
  // cur_path_cost is the cost of the augmenting paths we are searching for.
  bool BFS_MinCost(int32_t cur_path_cost,
                   const std::vector<uint32_t>& unmatched_L,
                   std::vector<uint32_t>& R0) {
    auto t0 = platform::Now();
    const int32_t kInfCost = 1000000;

    for (uint32_t idx : dirty_L_) {
      layer_L_[idx] = -1;
      cost_L_[idx] = kInfCost;
    }
    for (uint32_t idx : dirty_R_) {
      layer_R_[idx] = -1;
      cost_R_[idx] = kInfCost;
    }
    dirty_L_.clear();
    dirty_R_.clear();

    std::deque<int64_t> queue;
    for (uint32_t i : unmatched_L) {
      if (match_key_to_slot_[i] == kUnmatched) {
        layer_L_[i] = 0;
        cost_L_[i] = 0;
        dirty_L_.push_back(i);
        queue.push_back(static_cast<int64_t>(i));
      }
    }

    R0.clear();
    int32_t target_layer = -1;

    while (!queue.empty()) {
      int64_t val = queue.front();
      queue.pop_front();

      if (val >= 0) {
        // L node (key)
        uint32_t i = static_cast<uint32_t>(val);
        int32_t cur_layer = layer_L_[i];
        int32_t cur_cost = cost_L_[i];
        if (target_layer >= 0 && cur_layer + 1 > target_layer) continue;

        // Primary edges (cost 0)
        uint32_t base_p = primary_bucket_[i] * kBucketSize;
        for (uint32_t j = 0; j < kBucketSize; ++j) {
          uint32_t r = base_p + j;
          if (match_key_to_slot_[i] == r) continue;
          int32_t new_cost = cur_cost;  // primary edge cost = 0
          int32_t new_layer = cur_layer + 1;

          if (layer_R_[r] == -1 || new_cost < cost_R_[r]) {
            if (layer_R_[r] == -1) dirty_R_.push_back(r);
            layer_R_[r] = new_layer;
            cost_R_[r] = new_cost;
            if (match_slot_to_key_[r] == kUnmatched) {
              if (new_cost == cur_path_cost) {
                if (target_layer == -1) target_layer = new_layer;
                if (new_layer == target_layer) R0.push_back(r);
              }
            } else {
              queue.push_back(-static_cast<int64_t>(r) - 1);
            }
          }
        }

        // Secondary edges (cost 1)
        if (primary_bucket_[i] != secondary_bucket_[i]) {
          uint32_t base_s = secondary_bucket_[i] * kBucketSize;
          for (uint32_t j = 0; j < kBucketSize; ++j) {
            uint32_t r = base_s + j;
            if (match_key_to_slot_[i] == r) continue;
            int32_t new_cost = cur_cost + 1;  // secondary edge cost = 1
            int32_t new_layer = cur_layer + 1;

            if (layer_R_[r] == -1 || new_cost < cost_R_[r]) {
              if (layer_R_[r] == -1) dirty_R_.push_back(r);
              layer_R_[r] = new_layer;
              cost_R_[r] = new_cost;
              if (match_slot_to_key_[r] == kUnmatched) {
                if (new_cost == cur_path_cost) {
                  if (target_layer == -1) target_layer = new_layer;
                  if (new_layer == target_layer) R0.push_back(r);
                }
              } else {
                queue.push_back(-static_cast<int64_t>(r) - 1);
              }
            }
          }
        }
      } else {
        // R node (slot) — follow matched edge backward to L
        uint32_t r = static_cast<uint32_t>(-(val + 1));
        int32_t cur_layer_r = layer_R_[r];
        int32_t cur_cost_r = cost_R_[r];
        if (target_layer >= 0 && cur_layer_r + 1 > target_layer) continue;

        uint32_t matched_left = match_slot_to_key_[r];
        if (matched_left == kUnmatched) continue;

        // Backward matched edge cost = -original_cost
        uint32_t bucket_r = r / kBucketSize;
        int32_t orig_cost =
            (bucket_r == secondary_bucket_[matched_left] &&
             primary_bucket_[matched_left] != secondary_bucket_[matched_left])
                ? 1
                : 0;
        int32_t back_cost = -orig_cost;

        int32_t new_cost = cur_cost_r + back_cost;
        if (new_cost < 0) continue;
        int32_t new_layer = cur_layer_r + 1;

        if (layer_L_[matched_left] == -1 || new_cost < cost_L_[matched_left]) {
          if (layer_L_[matched_left] == -1) dirty_L_.push_back(matched_left);
          layer_L_[matched_left] = new_layer;
          cost_L_[matched_left] = new_cost;
          queue.push_back(static_cast<int64_t>(matched_left));
        }
      }
    }

    if (kVerbosity >= 3 && num_keys_ >= kMinKeysThresholdLog) {
      auto t1 = platform::Now();
      double bfs_ms = (t1 - t0) * 1000;
      fprintf(stderr,
              "    BFS_MinCost(cur_path_cost=%d): |R0|=%zu in %.2f ms\n",
              cur_path_cost, R0.size(), bfs_ms);
    }

    return !R0.empty();
  }

  // DFS phase of Algorithm 1 (Section 3.1): backward DFS from target right node
  // r.
  bool DFS_MinCost(uint32_t r) {
    visited_R_[r] = 1;
    int32_t r_layer = layer_R_[r];
    int32_t r_cost = cost_R_[r];
    uint32_t bkt = r / kBucketSize;

    // Try primary keys in this bucket (edge cost 0)
    for (uint32_t idx = prim_offset_[bkt]; idx < prim_offset_[bkt + 1]; ++idx) {
      uint32_t i = prim_keys_[idx];
      if (layer_L_[i] != r_layer - 1) continue;
      if (match_key_to_slot_[i] == r) continue;  // matched edge, skip
      if (cost_L_[i] + 0 != r_cost) continue;

      if (match_key_to_slot_[i] == kUnmatched) {
        // Found unmatched left node — augmenting path complete
        match_key_to_slot_[i] = r;
        match_slot_to_key_[r] = i;
        return true;
      } else {
        uint32_t old_r = match_key_to_slot_[i];
        if (!visited_R_[old_r] && layer_R_[old_r] != -1) {
          if (DFS_MinCost(old_r)) {
            match_key_to_slot_[i] = r;
            match_slot_to_key_[r] = i;
            return true;
          }
        }
      }
    }

    // Try secondary keys (edge cost 1)
    for (uint32_t idx = sec_offset_[bkt]; idx < sec_offset_[bkt + 1]; ++idx) {
      uint32_t i = sec_keys_[idx];
      if (layer_L_[i] != r_layer - 1) continue;
      if (match_key_to_slot_[i] == r) continue;
      if (cost_L_[i] + 1 != r_cost) continue;

      if (match_key_to_slot_[i] == kUnmatched) {
        match_key_to_slot_[i] = r;
        match_slot_to_key_[r] = i;
        return true;
      } else {
        uint32_t old_r = match_key_to_slot_[i];
        if (!visited_R_[old_r] && layer_R_[old_r] != -1) {
          if (DFS_MinCost(old_r)) {
            match_key_to_slot_[i] = r;
            match_slot_to_key_[r] = i;
            return true;
          }
        }
      }
    }

    return false;
  }

  // BFS phase of Hopcroft-Karp.
  // Builds a layered graph from all free (unmatched) keys. Stops at the
  // first layer k where free slots are reached: processes all keys at layer
  // k but does not enqueue keys at layer k+1. This ensures the DFS finds a
  // maximal set of vertex-disjoint shortest augmenting paths (meaning they are
  // globally shortest). Returns true if at least one augmenting path exists.
  bool BFS(const std::vector<uint32_t>& unmatched_keys) {
    std::vector<uint32_t> queue;
    queue.reserve(num_keys_);

    dist_.assign(num_keys_, kUnmatched);
    for (uint32_t k : unmatched_keys) {
      dist_[k] = 0;
      queue.push_back(k);
    }

    bool found = false;
    size_t head = 0;

    while (head < queue.size()) {
      const uint32_t k = queue[head++];

      // Enumerate candidate slots for key k.
      const uint32_t b1 = primary_bucket_[k] * kBucketSize;
      const uint32_t b2 = secondary_bucket_[k] * kBucketSize;

      for (int pass = 0; pass < 2; ++pass) {
        const uint32_t base = (pass == 0) ? b1 : b2;
        for (uint32_t s = base; s < base + kBucketSize; ++s) {
          const uint32_t other_key = match_slot_to_key_[s];
          if (other_key == kUnmatched) {
            // Free slot reachable → augmenting path exists.
            found = true;
          } else if (dist_[other_key] == kUnmatched && !found) {
            // Matched slot → continue BFS through the matched key.
            // Only enqueue if we haven't reached the terminal layer yet.
            dist_[other_key] = dist_[k] + 1;
            queue.push_back(other_key);
          }
        }
      }
    }

    return found;
  }

  // DFS phase of Hopcroft-Karp.
  // Attempts to find an augmenting path from key k along BFS layers.
  bool DFS(uint32_t k) {
    const uint32_t b1 = primary_bucket_[k] * kBucketSize;
    const uint32_t b2 = secondary_bucket_[k] * kBucketSize;

    for (int pass = 0; pass < 2; ++pass) {
      const uint32_t base = (pass == 0) ? b1 : b2;
      for (uint32_t s = base; s < base + kBucketSize; ++s) {
        const uint32_t other_key = match_slot_to_key_[s];
        if (other_key == kUnmatched) {
          // Found a free slot: augment the matching.
          match_key_to_slot_[k] = s;
          match_slot_to_key_[s] = k;
          return true;
        }
        if (dist_[other_key] == dist_[k] + 1) {
          if (DFS(other_key)) {
            // Augment: reassign k to slot s.
            match_key_to_slot_[k] = s;
            match_slot_to_key_[s] = k;
            return true;
          }
        }
      }
    }

    // No augmenting path found from k in this phase.
    dist_[k] = kUnmatched;
    return false;
  }

  CuckooConfigT<Traits> config_;
  size_t num_keys_;
  size_t num_slots_;
  size_t num_buckets_;

  HashT hash_primary_;
  HashT hash_secondary_;

  std::vector<uint32_t> primary_bucket_;    // [num_keys] → bucket index
  std::vector<uint32_t> secondary_bucket_;  // [num_keys] → bucket index

  std::vector<uint32_t> match_key_to_slot_;  // [num_keys] → slot index
  std::vector<uint32_t> match_slot_to_key_;  // [num_slots] → key index
  std::vector<uint32_t> dist_;               // [num_keys] BFS distance
  std::vector<int32_t> min_cost_dist_;       // [num_keys] Min-cost distance
  std::vector<uint32_t> labels_;             // [num_buckets] LSA labels
  std::vector<uint32_t> bucket_fill_;        // [num_buckets] slots used

  // Phase 3 optimal Hopcroft-Karp data structures
  std::vector<int32_t> layer_L_;    // [num_keys_]
  std::vector<int32_t> layer_R_;    // [num_slots_]
  std::vector<int32_t> cost_L_;     // [num_keys_]
  std::vector<int32_t> cost_R_;     // [num_slots_]
  std::vector<uint8_t> visited_R_;  // [num_slots_]

  std::vector<uint32_t> dirty_L_;
  std::vector<uint32_t> dirty_R_;
  std::vector<uint32_t> dirty_vis_R_;

  // Cuckoo graph representation:
  // prim_offset_ and sec_offset_ store cumulative key counts for each bucket.
  // prim_keys_ and sec_keys_ store contiguous list of key IDs mapping to each
  // bucket.
  std::vector<uint32_t> prim_offset_;  // [num_buckets_ + 1]
  std::vector<uint32_t> prim_keys_;    // [num_keys_]
  std::vector<uint32_t> sec_offset_;   // [num_buckets_ + 1]
  std::vector<uint32_t> sec_keys_;     // [num_keys_]
};

using CuckooBuilder = CuckooBuilderT<>;

// --------------------------------------------------------------------------
// Top-level build function

// Arguments for CuckooBuild, excluding traits, keys and stats.
struct CuckooBuildArgs {
  double epsilon = 0.25;
  uint32_t max_attempts = 100;
  CuckooBuildAlgo algo = CuckooBuildAlgo::kHopcroftKarp;
  // If true, tries all seeds up to max_attempts until one achieves 100%
  // primary placements, otherwise fails (returns empty table).
  bool require_no_secondary = false;
};

// Shared implementation for CuckooBuild and CuckooBuild64.
// Tries multiple hash function seeds. Returns an empty table on failure.
// If algo is CuckooBuildAlgo::kMinCost, runs a min-cost optimization phase
// after finding a valid matching, moving keys from secondary to primary buckets
// via displacement chains (Section 3.1 of arXiv:1104.5111).
// If algo is CuckooBuildAlgo::kLocalSearch, runs Local Search Allocation
// (Khosla and Anand, arXiv:1611.07786) during Phase 3 to match remaining keys.
// If algo is CuckooBuildAlgo::kHopcroftKarp (default), uses Hopcroft-Karp.
//
// Note about epsilon: epsilon is the load factor, i.e. the ratio of the number
// of keys to the number of slots. The table has num_keys / epsilon slots.
// We allow limited list of epsilons.
template <typename Traits, typename KeyT = typename Traits::KeyT>
static HWY_MAYBE_UNUSED CuckooTableT<Traits> CuckooBuild(
    Traits, Span<const KeyT> keys,
    const CuckooBuildArgs& args = CuckooBuildArgs(),
    CuckooBuildStats* stats = nullptr) {
  constexpr int kVerbosity = Traits::kVerbosity;
  using HashT = typename Traits::HashT;
  const size_t num_keys = keys.size();
  // TODO: automatically select epsilon if 0.0
  CuckooConfigT<Traits> config(num_keys, args.epsilon);

  AesCtrEngine engine(/*deterministic=*/true);

  if (args.require_no_secondary) {
    // Search all seeds, pick the first with all-primary placement.
    uint32_t best_num_primary = LimitsMax<uint32_t>();
    for (uint32_t attempt = 0; attempt < args.max_attempts; ++attempt) {
      CuckooBuilderT<Traits> builder(config);
      HashT h1(static_cast<typename HashT::LaneType>(
          RngStream(engine, attempt * 2 + 0)()));
      HashT h2(static_cast<typename HashT::LaneType>(
          RngStream(engine, attempt * 2 + 1)()));
      CuckooBuildStats trial;
      if (!builder.Build(keys.data(), h1, h2, args.algo, &trial)) {
        continue;
      }
      auto table = builder.Take(keys.data());
      const uint32_t np = table.NumPrimary();
      best_num_primary = HWY_MIN(best_num_primary, np);
      if (np == num_keys) {  // All primary
        if (stats) {
          stats->success = true;
          stats->global_seed = attempt;
          stats->attempts = attempt + 1;
          stats->num_primary = np;
        }
        return table;
      }
    }

    HWY_WARN(
        "CuckooTable all-primary placement failed after %u attempts, best "
        "was %u/%zu",
        args.max_attempts, best_num_primary, num_keys);
    if (stats) {
      stats->success = false;
      stats->attempts = args.max_attempts;
    }
    return CuckooTableT<Traits>();
  }

  // Default approach: stop at first successful seed.
  CuckooBuilderT<Traits> builder(config);
  for (uint32_t attempt = 0; attempt < args.max_attempts; ++attempt) {
    if (kVerbosity >= 2 && num_keys >= 1000000) {
      fprintf(stderr, "CuckooBuild attempt %u for %zu keys...\n", attempt,
              num_keys);
    }
    // Use different seeds for primary and secondary hash functions.
    HashT h1(static_cast<typename HashT::LaneType>(
        RngStream(engine, attempt * 2)()));
    HashT h2(static_cast<typename HashT::LaneType>(
        RngStream(engine, attempt * 2 + 1)()));

    if (builder.Build(keys.data(), h1, h2, args.algo, stats)) {
      if (stats) {
        stats->success = true;
        stats->global_seed = attempt;
        stats->attempts = attempt + 1;
      }
      auto table = builder.Take(keys.data());
      if (stats) {
        stats->num_primary = table.NumPrimary();
      }
      return table;
    }
  }

  // All attempts failed.
  if (stats) {
    stats->success = false;
    stats->attempts = args.max_attempts;
  }
  return CuckooTableT<Traits>();
}

// NOLINTNEXTLINE(google-readability-namespace-comments)
}  // namespace HWY_NAMESPACE
}  // namespace hwy
HWY_AFTER_NAMESPACE();
#endif  // HWY_TARGET != HWY_SCALAR

#endif  // HIGHWAY_HWY_CONTRIB_HASH_CUCKOO_INL_H_
