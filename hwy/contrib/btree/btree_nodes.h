// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0
// SPDX-License-Identifier: BSD-3-Clause

#ifndef HIGHWAY_HWY_CONTRIB_BTREE_BTREE_NODES_H_
#define HIGHWAY_HWY_CONTRIB_BTREE_BTREE_NODES_H_

#include <algorithm>  // std::fill_n
#include <cstddef>
#include <cstdint>
#include <cstring>

#include "hwy/base.h"

namespace hwy {

// -----------------------------------------------------------------------------
// Enums
// -----------------------------------------------------------------------------

// Controls how keys within a leaf node are compressed relative to base_key.
// The mode is chosen dynamically per leaf based on the spread (max_key -
// min_key).
enum CompactBitMode : uint8_t {
  kMode8Bit = 0,   // 8-bit unsigned offsets (holds up to 492/488 keys)
  kMode16Bit = 1,  // 16-bit unsigned offsets (holds up to 246/244 keys)
  kMode32Bit = 2,  // 32-bit keys: raw keys, no base_key subtraction (123 keys)
                   // 64-bit keys: 32-bit offsets from base_key (122 keys)
  kModeRaw64 = 3,  // 64-bit raw uncompressed keys (holds up to 61 keys)
};

// Controls whether leaf slot scanning computes lower_bound (< target) or
// upper_bound (<= target).
enum class BoundMode : uint8_t {
  kLowerBound = 0,  // Finds first slot where key >= target (strict Lt scan)
  kUpperBound = 1,  // Finds first slot where key > target (Le scan)
};

// -----------------------------------------------------------------------------
// Key Codec
// -----------------------------------------------------------------------------

template <typename KeyT>
constexpr bool IsPointer() {
  return !IsSame<RemovePtr<RemoveCvRef<KeyT>>, RemoveCvRef<KeyT>>();
}

template <typename KeyT>
constexpr bool IsSupportedKey() {
  return (IsInteger<KeyT>() || IsPointer<KeyT>() || IsEnum<KeyT>()) &&
         (sizeof(KeyT) == 4 || sizeof(KeyT) == 8);
}

template <typename KeyT>
constexpr bool IsSignedKey() {
  if constexpr (IsEnum<KeyT>()) {
    return IsSigned<UnderlyingType<KeyT>>();
  } else if constexpr (IsPointer<KeyT>()) {
    return false;
  } else {
    return IsSigned<KeyT>();
  }
}

// Maps supported 32/64-bit keys (signed/unsigned integers, pointers, and
// 32/64-bit enums) to/from unsigned integer storage keys (uint32_t, uint64_t).
// Signed integers and signed-underlying enums use an order-preserving MSB
// inversion (XOR); unsigned integers, unsigned-underlying enums, and pointers
// map via a zero-cost compile-time identity / bit-cast.
template <typename KeyT>
struct KeyCodec {
  static_assert(IsSupportedKey<KeyT>(),
                "Highway BTree only supports 32/64-bit integral, pointer, or "
                "enum keys.");

  static constexpr bool kIsSigned = IsSignedKey<KeyT>();
  using StorageKey = UnsignedFromSize<sizeof(KeyT)>;
  // Corresponding SIMD integer lane type (int32_t/uint32_t/int64_t/uint64_t)
  // matching the size and signedness of KeyT.
  using LaneType = If<kIsSigned, SignedFromSize<sizeof(KeyT)>, StorageKey>;

  // Mask for the Most Significant Bit (sign bit: 0x80000000 for 32-bit,
  // 0x8000000000000000 for 64-bit). Inverting this bit bijectively maps signed
  // two's complement integers [kMinSigned, kMaxSigned] to unsigned integers
  // [0, kMaxUnsigned] while strictly preserving relative order
  static constexpr StorageKey kSignBit = SignMask<StorageKey>();
  // Sign-bit mask to XOR when encoding KeyT to StorageKey: kSignBit for signed
  // keys, 0 (identity under XOR) for unsigned integers, unsigned enums, and
  // pointers.
  static constexpr StorageKey kSignMask = kIsSigned ? kSignBit : StorageKey{0};

  static HWY_INLINE StorageKey ToStorage(KeyT key) {
    if constexpr (IsPointer<KeyT>()) {
      return static_cast<StorageKey>(reinterpret_cast<uintptr_t>(key));
    } else if constexpr (kIsSigned) {
      return static_cast<StorageKey>(static_cast<LaneType>(key)) ^ kSignBit;
    } else {
      return static_cast<StorageKey>(key);
    }
  }

  static HWY_INLINE KeyT FromStorage(StorageKey key) {
    if constexpr (IsPointer<KeyT>()) {
      return reinterpret_cast<KeyT>(static_cast<uintptr_t>(key));
    } else if constexpr (kIsSigned) {
      return static_cast<KeyT>(static_cast<LaneType>(key ^ kSignBit));
    } else {
      return static_cast<KeyT>(key);
    }
  }
};

// -----------------------------------------------------------------------------
// Node Definitions
// -----------------------------------------------------------------------------

// Leaf node storing compressed key offsets (Set).
// Total node size is 512 bytes (8 cache lines):
// Matches TCMalloc's 512-byte size-class bin with zero internal fragmentation.
// 492-byte (32-bit) / 488-byte (64-bit) payload placed at offset 0.
// Metadata placed after payload (base_key, next_tagged, prev_tagged).
// Aligned to kNodeBytes (512 bytes), guaranteeing 9 (log2(512)) low zero bits
// in both next_tagged and prev_tagged pointers.
//
// Node Memory Layout (512 Bytes):
// +-------------------------------------------+-----------------------+
// | data[]: Key Offsets                       | Metadata Header       |
// | 492 bytes (32-bit key) /                  | base_key: 4B / 8B     |
// | 488 bytes (64-bit key)                    | next_tagged: 8B       |
// |                                           | prev_tagged: 8B       |
// +-------------------------------------------+-----------------------+
// 0                                         492/488                 512
//
// Tagged pointer low-bit packing:
//   next_tagged: bits [63..2] = Next ptr, bits [1..0] = bit_mode (0..3)
//   prev_tagged: bits [63..9] = Prev ptr, bits [8..0] = num_keys (0..511)
template <typename KeyT>
struct alignas(512) LeafNode {
  using StorageKeyT = typename KeyCodec<KeyT>::StorageKey;

  static constexpr size_t kNodeBytes = 512;
  // Bitmask for tagged pointer low bits (e.g. 512 - 1 = 0x1FF, gives 9 bits
  // for storing num_keys up to 511 without separate metadata overhead).
  static constexpr uintptr_t kNumKeysMask = kNodeBytes - 1;

  static constexpr size_t kDataBytes = (sizeof(StorageKeyT) == 4) ? 492 : 488;
  static constexpr size_t kMax8 = kDataBytes / sizeof(uint8_t);
  static constexpr size_t kMax16 = kDataBytes / sizeof(uint16_t);
  static constexpr size_t kMax32 = kDataBytes / sizeof(uint32_t);
  static constexpr size_t kMax64 = kDataBytes / sizeof(uint64_t);

  // Payload placed at offset 0
  uint8_t data[kDataBytes];

  // Metadata header placed at offset 492 (32-bit) / 488 (64-bit):
  StorageKeyT base_key = 0;
  uintptr_t next_tagged = 0;  // Low 2 bits: bit_mode (0..3)
  uintptr_t prev_tagged = 0;  // Low bits: num_keys

  LeafNode() {
    // Fill with 0xFF so unused slots hold UINT_MAX and are ignored by SIMD Lt
    // comparisons.
    std::memset(data, 0xFF, kDataBytes);
  }

  // Uniform key buffer accessor across Set and Map leaf node layouts.
  const uint8_t* KeyData() const { return data; }
  uint8_t* KeyData() { return data; }

  // Extracts the 2-bit compression mode from bits [1..0] of next_tagged.
  HWY_INLINE uint8_t BitMode() const {
    return static_cast<uint8_t>(next_tagged & 0x03);
  }

  // Updates the 2-bit compression mode in next_tagged while preserving the
  // Next pointer.
  HWY_INLINE void SetBitMode(uint8_t mode) {
    next_tagged = (next_tagged & ~uintptr_t{0x03}) | (mode & 0x03);
  }

  // Extracts the key count from the low 9 bits (0..511) of prev_tagged.
  HWY_INLINE uint16_t NumKeys() const {
    return static_cast<uint16_t>(prev_tagged & kNumKeysMask);
  }

  // Updates the key count in the low 9 bits of prev_tagged while preserving the
  // Prev pointer.
  HWY_INLINE void SetNumKeys(uint16_t n) {
    prev_tagged = (prev_tagged & ~kNumKeysMask) | (n & kNumKeysMask);
  }

  // Masks out the low 9 tag bits to return the aligned Next node pointer.
  HWY_INLINE LeafNode* Next() const {
    return reinterpret_cast<LeafNode*>(next_tagged & ~kNumKeysMask);
  }

  // Updates the Next node pointer while preserving the existing bit_mode tag.
  HWY_INLINE void SetNext(LeafNode* ptr) {
    const uintptr_t tag = next_tagged & uintptr_t{0x03};
    next_tagged = (reinterpret_cast<uintptr_t>(ptr) & ~kNumKeysMask) | tag;
  }

  // Masks out the low 9 tag bits to return the aligned Prev node pointer.
  HWY_INLINE LeafNode* Prev() const {
    return reinterpret_cast<LeafNode*>(prev_tagged & ~kNumKeysMask);
  }

  // Updates the Prev node pointer while preserving the existing num_keys count.
  HWY_INLINE void SetPrev(LeafNode* ptr) {
    const uintptr_t tag = prev_tagged & kNumKeysMask;
    prev_tagged = (reinterpret_cast<uintptr_t>(ptr) & ~kNumKeysMask) | tag;
  }
};

static_assert(sizeof(LeafNode<uint32_t>) == LeafNode<uint32_t>::kNodeBytes);
static_assert(sizeof(LeafNode<int32_t>) == LeafNode<int32_t>::kNodeBytes);
static_assert(sizeof(LeafNode<uint64_t>) == LeafNode<uint64_t>::kNodeBytes);
static_assert(sizeof(LeafNode<int64_t>) == LeafNode<int64_t>::kNodeBytes);
static_assert(alignof(LeafNode<uint32_t>) == LeafNode<uint32_t>::kNodeBytes);
static_assert(alignof(LeafNode<int32_t>) == LeafNode<int32_t>::kNodeBytes);
static_assert(alignof(LeafNode<uint64_t>) == LeafNode<uint64_t>::kNodeBytes);
static_assert(alignof(LeafNode<int64_t>) == LeafNode<int64_t>::kNodeBytes);

// Leaf node storing structure-of-arrays compressed keys and values (Map).
// Aligned to 512 bytes: payload placed at offset 0.
// Metadata placed at tail (base_key, next_tagged, prev_tagged).
// Aligned to kNodeBytes (512 bytes), guaranteeing 9 (log2(512)) low zero bits
// in both next_tagged and prev_tagged pointers.
//
// Node Memory Layout (512 Bytes):
// +-------------------------------------------+-----------------------+
// | payload[]: Structure-of-Arrays (SoA)      | Metadata Header       |
// | 492 bytes (32-bit key) /                  | base_key: 4B / 8B     |
// | 488 bytes (64-bit key)                    | next_tagged: 8B       |
// |                                           | prev_tagged: 8B       |
// +-------------------------------------------+-----------------------+
// 0                                         492/488                 512
//
// Structure-of-Arrays (SoA) inside payload[]:
// +--------------------+----------+--------------------+--------------+
// | Key Offsets        | Align    | Values Array       | Unused Slack |
// | OffsetT[max_pairs] | Padding  | ValueT[max_pairs]  |              |
// +--------------------+----------+--------------------+--------------+
// 0                    raw_offset ValuesOffset         492/488
//
// Tagged pointer low-bit packing:
//   next_tagged: bits [63..2] = Next ptr, bits [1..0] = bit_mode (0..3)
//   prev_tagged: bits [63..9] = Prev ptr, bits [8..0] = num_keys (0..511)
template <typename KeyT, typename ValueT>
struct alignas(512) MapLeafNode {
  using StorageKeyT = typename KeyCodec<KeyT>::StorageKey;
  using mapped_type = ValueT;

  static_assert(IsTriviallyCopyable<ValueT>(),
                "ValueT must be trivially copyable");

  static constexpr size_t kNodeBytes = 512;
  // Bitmask for tagged pointer low bits (e.g. 512 - 1 = 0x1FF, gives 9 bits
  // for storing num_keys up to 511 without separate metadata overhead).
  static constexpr uintptr_t kNumKeysMask = kNodeBytes - 1;
  static constexpr size_t kDataBytes = (sizeof(StorageKeyT) == 4) ? 492 : 488;
  static constexpr size_t kPayloadBytes = kDataBytes;

  template <typename OffsetT>
  static constexpr size_t ValuesOffset(size_t max_pairs) {
    const size_t raw_offset = max_pairs * sizeof(OffsetT);
    const size_t align = alignof(ValueT);
    return (raw_offset + align - 1) & ~(align - 1);
  }

  template <typename OffsetT>
  static constexpr size_t ComputeMaxPairs() {
    size_t n = kPayloadBytes / (sizeof(OffsetT) + sizeof(ValueT));
    while (n > 0 &&
           (ValuesOffset<OffsetT>(n) + n * sizeof(ValueT) > kPayloadBytes)) {
      --n;
    }
    return n;
  }

  static constexpr size_t kMax8 = ComputeMaxPairs<uint8_t>();
  static constexpr size_t kMax16 = ComputeMaxPairs<uint16_t>();
  static constexpr size_t kMax32 = ComputeMaxPairs<uint32_t>();
  static constexpr size_t kMax64 = ComputeMaxPairs<uint64_t>();
  // kMax64 <= kMax32 <= kMax16 <= kMax8, so this is the binding constraint.
  // With zero capacity in any mode, CompressIntoLeaf's fill_n(kMaxN - count)
  // underflows and corrupts memory on the first insert that selects that mode.
  static_assert(kMax64 >= 1,
                "sizeof(ValueT) is too large: at least one key/value pair must "
                "fit in a 512-byte MapLeafNode (roughly <= 480 bytes).");

  uint8_t payload[kPayloadBytes];

  StorageKeyT base_key = 0;
  uintptr_t next_tagged = 0;  // Low 2 bits: bit_mode (0..3)
  uintptr_t prev_tagged = 0;  // Low 9 bits: num_keys (0..511)

  MapLeafNode() { std::memset(payload, 0xFF, kPayloadBytes); }

  // Uniform key buffer accessor across Set and Map leaf node layouts.
  const uint8_t* KeyData() const { return payload; }
  uint8_t* KeyData() { return payload; }

  // Extracts the 2-bit compression mode from bits [1..0] of next_tagged.
  HWY_INLINE uint8_t BitMode() const {
    return static_cast<uint8_t>(next_tagged & 0x03);
  }

  // Updates the 2-bit compression mode in next_tagged while preserving the
  // Next pointer.
  HWY_INLINE void SetBitMode(uint8_t mode) {
    next_tagged = (next_tagged & ~uintptr_t{0x03}) | (mode & 0x03);
  }

  // Extracts the key count from the low 9 bits (0..511) of prev_tagged.
  HWY_INLINE uint16_t NumKeys() const {
    return static_cast<uint16_t>(prev_tagged & kNumKeysMask);
  }

  // Updates the key count in the low 9 bits of prev_tagged while preserving the
  // Prev pointer.
  HWY_INLINE void SetNumKeys(uint16_t count) {
    prev_tagged = (prev_tagged & ~kNumKeysMask) |
                  (static_cast<uintptr_t>(count) & kNumKeysMask);
  }

  // Masks out the low 9 tag bits to return the aligned Next node pointer.
  HWY_INLINE MapLeafNode* Next() const {
    return reinterpret_cast<MapLeafNode*>(next_tagged & ~kNumKeysMask);
  }

  // Updates the Next node pointer while preserving the existing bit_mode tag.
  HWY_INLINE void SetNext(MapLeafNode* ptr) {
    const uintptr_t tag = next_tagged & uintptr_t{0x03};
    next_tagged = (reinterpret_cast<uintptr_t>(ptr) & ~kNumKeysMask) | tag;
  }

  // Masks out the low 9 tag bits to return the aligned Prev node pointer.
  HWY_INLINE MapLeafNode* Prev() const {
    return reinterpret_cast<MapLeafNode*>(prev_tagged & ~kNumKeysMask);
  }

  // Updates the Prev node pointer while preserving the existing num_keys count.
  HWY_INLINE void SetPrev(MapLeafNode* ptr) {
    const uintptr_t tag = prev_tagged & kNumKeysMask;
    prev_tagged = (reinterpret_cast<uintptr_t>(ptr) & ~kNumKeysMask) | tag;
  }

  // Computes the mode-dependent ValuesOffset and returns a pointer to the
  // contiguous values array within payload.
  const ValueT* Values() const {
    const uint8_t mode = BitMode();
    if (HWY_LIKELY(mode == kMode16Bit)) {
      return HWY_RCAST_ALIGNED(const ValueT*,
                               payload + ValuesOffset<uint16_t>(kMax16));
    } else if (mode == kMode8Bit) {
      return HWY_RCAST_ALIGNED(const ValueT*,
                               payload + ValuesOffset<uint8_t>(kMax8));
    } else if (mode == kMode32Bit) {
      return HWY_RCAST_ALIGNED(const ValueT*,
                               payload + ValuesOffset<uint32_t>(kMax32));
    } else {
      return HWY_RCAST_ALIGNED(const ValueT*,
                               payload + ValuesOffset<uint64_t>(kMax64));
    }
  }

  ValueT* Values() {
    return const_cast<ValueT*>(const_cast<const MapLeafNode*>(this)->Values());
  }
};

static_assert(sizeof(MapLeafNode<uint32_t, uint32_t>) ==
              MapLeafNode<uint32_t, uint32_t>::kNodeBytes);
static_assert(sizeof(MapLeafNode<int32_t, uint32_t>) ==
              MapLeafNode<int32_t, uint32_t>::kNodeBytes);
static_assert(sizeof(MapLeafNode<uint32_t, uint64_t>) ==
              MapLeafNode<uint32_t, uint64_t>::kNodeBytes);
static_assert(sizeof(MapLeafNode<int32_t, uint64_t>) ==
              MapLeafNode<int32_t, uint64_t>::kNodeBytes);
static_assert(sizeof(MapLeafNode<uint64_t, uint64_t>) ==
              MapLeafNode<uint64_t, uint64_t>::kNodeBytes);
static_assert(sizeof(MapLeafNode<int64_t, uint64_t>) ==
              MapLeafNode<int64_t, uint64_t>::kNodeBytes);
static_assert(sizeof(MapLeafNode<uint64_t, uint32_t>) ==
              MapLeafNode<uint64_t, uint32_t>::kNodeBytes);
static_assert(sizeof(MapLeafNode<int64_t, uint32_t>) ==
              MapLeafNode<int64_t, uint32_t>::kNodeBytes);

// -----------------------------------------------------------------------------
// Internal Node
// -----------------------------------------------------------------------------

// Internal node storing separator keys and child pointers.
// Padded to a 64-byte multiple (256/320 bytes on 64-bit, 192/256 bytes on
// 32-bit) to match cache lines and TCMalloc's size classes.
template <typename KeyT>
struct alignas(64) InternalNode {
  using StorageKeyT = typename KeyCodec<KeyT>::StorageKey;
  static constexpr size_t kCapacity = 16;
  static constexpr size_t kMaxChildren = 17;
  static constexpr size_t kUsedBytes = kCapacity * sizeof(StorageKeyT) +
                                       kMaxChildren * sizeof(void*) +
                                       sizeof(uint8_t);
  static constexpr size_t kNodeBytes = (kUsedBytes + 63) & ~size_t{63};
  static constexpr size_t kPaddingBytes = kNodeBytes - kUsedBytes;

  StorageKeyT keys[kCapacity];
  void* children[kMaxChildren];
  uint8_t num_keys = 0;
  // Pad struct explicitly to kNodeBytes (on 64-bit: 256 bytes for 32-bit keys,
  // 320 bytes for 64-bit keys; on 32-bit: 192 bytes / 256 bytes).
  HWY_MEMBER_VAR_MAYBE_UNUSED uint8_t padding[kPaddingBytes] = {};

  InternalNode() {
    // Unused key slots hold the maximum value so SIMD comparisons ignore them.
    std::fill_n(keys, kCapacity, LimitsMax<StorageKeyT>());
    std::fill_n(children, kMaxChildren, nullptr);
  }
};

static_assert(sizeof(InternalNode<uint32_t>) ==
                  (sizeof(void*) == 8 ? 256 : 192),
              "InternalNode<uint32_t> must be 256 bytes (64-bit) or 192 bytes "
              "(32-bit)");
static_assert(sizeof(InternalNode<int32_t>) == (sizeof(void*) == 8 ? 256 : 192),
              "InternalNode<int32_t> must be 256 bytes (64-bit) or 192 bytes "
              "(32-bit)");
static_assert(sizeof(InternalNode<uint64_t>) ==
                  (sizeof(void*) == 8 ? 320 : 256),
              "InternalNode<uint64_t> must be 320 bytes (64-bit) or 256 bytes "
              "(32-bit)");
static_assert(sizeof(InternalNode<int64_t>) == (sizeof(void*) == 8 ? 320 : 256),
              "InternalNode<int64_t> must be 320 bytes (64-bit) or 256 bytes "
              "(32-bit)");

// Maximum possible B-Tree height on 64-bit architectures.
// Internal nodes have capacity for 16 keys (17 children) and split 50/50.
// RebalanceAfterErase keeps every non-root internal node at >= 8 keys
// (>= 9 children) and the root at >= 2 children, so a tree of height H has at
// least 2 * 9^(H-1) leaves. (Leaves have no minimum occupancy, so we count
// leaves rather than elements.)
// For H = 32, that is 2 * 9^31 > 2^99 leaves, which exceeds the entire 64-bit
// addressable memory space (2^64 bytes).
// In physical 64-bit RAM, the tree height can never exceed ~20 levels, so a
// fixed stack array of 32 elements is guaranteed safe against overflow.
static constexpr size_t kMaxTreeHeight = 32;

// Upper bound on the number of keys a single leaf can hold at runtime, used to
// size stack scratch buffers. kMax8 is the physical 8-bit slot count (492 /
// 488), but keys are unique and strictly increasing with 8-bit offsets in
// [0, 255], so an 8-bit leaf never holds more than 256 keys; every other mode
// holds at most kMax16 < 256.
template <typename Leaf>
constexpr size_t kMaxLiveLeafKeys = HWY_MIN(Leaf::kMax8, size_t{256});

// -----------------------------------------------------------------------------
// Iterator Validation (Sanitizer Builds Only)
// -----------------------------------------------------------------------------
// Similar to ABSL_BTREE_ENABLE_GENERATIONS: enables O(1) stale-iterator and
// cross-container iterator validation in whole-binary sanitizer builds (ODR-
// safe across mixed optimization levels, zero bytes / zero cycles in -c opt
// and fastbuild). Because this changes sizeof(BTreeState) (40B -> 48B) and
// sizeof(const_iterator) (24B -> 40B) across precompiled dispatch libraries, it
// cannot be directly overridden per-TU, and NDEBUG_SANITIZER (if used) must be
// defined consistently across the entire binary.
#ifdef HWY_BTREE_CHECK_ITERATORS
#error HWY_BTREE_CHECK_ITERATORS cannot be directly set
#elif (HWY_IS_ASAN || HWY_IS_HWASAN || HWY_IS_MSAN) && \
    !defined(NDEBUG_SANITIZER)
#define HWY_BTREE_CHECK_ITERATORS 1
#else
#define HWY_BTREE_CHECK_ITERATORS 0
#endif

// -----------------------------------------------------------------------------
// BTreeState: Shared layout for public container and internal SIMD engine.
template <typename KeyT,
          typename LeafT = LeafNode<typename KeyCodec<KeyT>::StorageKey>>
struct BTreeState {
  static_assert(IsSupportedKey<KeyT>(),
                "Highway BTree only supports 32/64-bit integral, pointer, or "
                "enum keys.");

  void* root_ = nullptr;
  LeafT* first_leaf_ = nullptr;
  LeafT* last_leaf_ = nullptr;
  size_t tree_height_ = 0;
  size_t num_elements_ = 0;
#if HWY_BTREE_CHECK_ITERATORS
  // Monotonic mutation counter (incremented on insert, erase, clear, move,
  // assign, and swap) used to detect invalidated iterators.
  size_t generation_ = 0;
#endif

  HWY_INLINE void BumpGeneration() {
#if HWY_BTREE_CHECK_ITERATORS
    ++generation_;
#endif
  }

  HWY_INLINE size_t Generation() const {
#if HWY_BTREE_CHECK_ITERATORS
    return generation_;
#else
    return 0;
#endif
  }

  HWY_INLINE void SetGeneration(size_t gen) {
#if HWY_BTREE_CHECK_ITERATORS
    generation_ = gen;
#else
    (void)gen;
#endif
  }
};

namespace detail {
// Internal accessor so BTreeMap/BTreeSet tests can construct a const_iterator
// bound to a tree's state without exposing a public raw `(leaf, slot, ...)`
// constructor. (Target-scoped BTree dispatch implementations use
// HWY_NAMESPACE::detail::BTreeIteratorAccess in btree-inl.h.)
struct BTreeIteratorAccess {
  template <typename TreeT, typename LeafPtrT>
  static HWY_INLINE auto MakeConstIterator(const TreeT& tree HWY_LIFETIME_BOUND,
                                           LeafPtrT leaf, size_t slot) {
    return tree.MakeConstIterator(leaf, slot);
  }
};
}  // namespace detail

// -----------------------------------------------------------------------------
// Key Decompression Primitives
// -----------------------------------------------------------------------------

// Decompresses and returns the raw key stored at the given slot index in a
// leaf. Reinterprets the raw byte buffer leaf->KeyData() as the appropriate
// integer array (uint8_t, uint16_t, uint32_t, or uint64_t) and adds base_key.
template <typename LeafNode>
HWY_INLINE auto GetLeafKey(const LeafNode* HWY_RESTRICT leaf, size_t slot) {
  using KeyT = decltype(leaf->base_key);
  if (HWY_UNLIKELY(slot == 0)) return leaf->base_key;

  const uint8_t mode = leaf->BitMode();
  if (HWY_LIKELY(mode == kMode16Bit)) {
    const auto* offsets = HWY_RCAST_ALIGNED(const uint16_t*, leaf->KeyData());
    return leaf->base_key + static_cast<KeyT>(offsets[slot]);
  } else if (mode == kMode8Bit) {
    const auto* offsets = HWY_RCAST_ALIGNED(const uint8_t*, leaf->KeyData());
    return leaf->base_key + static_cast<KeyT>(offsets[slot]);
  } else if (mode == kMode32Bit) {
    if constexpr (sizeof(KeyT) == 4) {
      const auto* raw_keys =
          HWY_RCAST_ALIGNED(const uint32_t*, leaf->KeyData());
      return static_cast<KeyT>(raw_keys[slot]);
    } else {
      const auto* offsets = HWY_RCAST_ALIGNED(const uint32_t*, leaf->KeyData());
      return leaf->base_key + static_cast<KeyT>(offsets[slot]);
    }
  } else {
    const auto* raw_keys = HWY_RCAST_ALIGNED(const uint64_t*, leaf->KeyData());
    return static_cast<KeyT>(raw_keys[slot]);
  }
}

}  // namespace hwy

#endif  // HIGHWAY_HWY_CONTRIB_BTREE_BTREE_NODES_H_
