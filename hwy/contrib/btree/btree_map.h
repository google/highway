// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0
// SPDX-License-Identifier: BSD-3-Clause
//
// Interface to Highway BTreeMap with dynamic dispatch.
//
// Methods in this header incur a small dynamic dispatch overhead per call.
// To amortize this overhead, callers should prefer using the batch query APIs
// (e.g. ContainsBatch, FindBatch, LowerBoundBatch, LookupBatch). For maximum
// performance / direct inlining without dynamic dispatch overhead, users should
// prefer including "hwy/contrib/btree/btree-inl.h"
// directly.

#ifndef HIGHWAY_HWY_CONTRIB_BTREE_BTREE_MAP_H_
#define HIGHWAY_HWY_CONTRIB_BTREE_BTREE_MAP_H_

#include <cstddef>
#include <cstdint>
#include <functional>
#include <initializer_list>
#include <iterator>
#include <memory>
#include <utility>

#include "hwy/base.h"
#include "hwy/contrib/btree/btree_nodes.h"

namespace hwy {

// Keys are type-erased via KeyCodec<KeyT>::StorageKey (uint32_t, uint64_t) and
// values via StorageValueT (uint32_t, uint64_t) so that any supported
// 32/64-bit integer, pointer (T*), or 32/64-bit enum key and any trivially
// copyable 32/64-bit value share a fixed set of pre-compiled SIMD dispatch
// instantiations.
//
// Note: For other value sizes, use btree-inl.h directly.
namespace detail {

template <typename StorageKeyT, typename StorageValueT>
struct MapDispatch;

#define HWY_BTREE_MAP_DISPATCH_DECLARE(StorageKeyT, StorageValueT)             \
  template <>                                                                  \
  struct HWY_CONTRIB_DLLEXPORT MapDispatch<StorageKeyT, StorageValueT> {       \
    using Leaf = MapLeafNode<StorageKeyT, StorageValueT>;                      \
    using State = BTreeState<StorageKeyT, Leaf>;                               \
                                                                               \
    static void Clear(State* state);                                           \
    static void CopyConstruct(State* dst, const State* src);                   \
    static void CopyAssign(State* dst, const State* src);                      \
    static void MoveConstruct(State* dst, State* src);                         \
    static void MoveAssign(State* dst, State* src);                            \
    static void Build(const StorageKeyT* keys, const void* values,             \
                      size_t count, float fill, StorageKeyT sign_mask,         \
                      State* out_state);                                       \
    static bool Contains(const State* state, StorageKeyT key);                 \
    static const StorageValueT* FindValue(const State* state,                  \
                                          StorageKeyT key);                    \
    static std::pair<const Leaf*, size_t> LowerBound(const State* state,       \
                                                     StorageKeyT key);         \
    static std::pair<const Leaf*, size_t> UpperBound(const State* state,       \
                                                     StorageKeyT key);         \
    static std::pair<const Leaf*, size_t> Find(const State* state,             \
                                               StorageKeyT key);               \
    static std::pair<std::pair<Leaf*, size_t>, bool> Insert(                   \
        State* state, StorageKeyT key, const void* value,                      \
        bool assign_if_exists);                                                \
    static std::pair<Leaf*, size_t> InsertHint(                                \
        State* state, const Leaf* hint_leaf, size_t hint_slot,                 \
        StorageKeyT key, const void* value, bool assign_if_exists);            \
    static size_t Erase(State* state, StorageKeyT key);                        \
    static std::pair<Leaf*, size_t> EraseIter(State* state, const Leaf* leaf,  \
                                              size_t slot);                    \
    static void ContainsBatch(const State* state, const StorageKeyT* keys,     \
                              size_t count, StorageKeyT sign_mask, bool* out); \
    static void FindBatch(const State* state, const StorageKeyT* keys,         \
                          size_t count, StorageKeyT sign_mask, void* out);     \
    static void LowerBoundBatch(const State* state, const StorageKeyT* keys,   \
                                size_t count, StorageKeyT sign_mask,           \
                                void* out);                                    \
    static void LookupBatch(const State* state, const StorageKeyT* keys,       \
                            size_t count, StorageKeyT sign_mask,               \
                            void* out_values, bool* out_found);                \
  }

#define HWY_BTREE_MAP_DISPATCH_DECLARE_VALUES(StorageKeyT) \
  HWY_BTREE_MAP_DISPATCH_DECLARE(StorageKeyT, uint32_t);   \
  HWY_BTREE_MAP_DISPATCH_DECLARE(StorageKeyT, uint64_t)

HWY_BTREE_MAP_DISPATCH_DECLARE_VALUES(uint32_t);
HWY_BTREE_MAP_DISPATCH_DECLARE_VALUES(uint64_t);

#undef HWY_BTREE_MAP_DISPATCH_DECLARE_VALUES
#undef HWY_BTREE_MAP_DISPATCH_DECLARE

}  // namespace detail

// Type-erasure traits: maps any trivially copyable 32-bit type to uint32_t
// storage, and any trivially copyable 64-bit type to uint64_t storage.
// This allows the compiled dispatch table to only instantiate two value sizes
// while supporting floats, doubles, integers, pointers, custom structs etc.
template <typename ValueT>
struct ValueStorageTraits {
  static_assert(IsTriviallyCopyable<ValueT>(),
                "Highway BTreeMap only supports trivially copyable values.");
  static_assert(sizeof(ValueT) == 4 || sizeof(ValueT) == 8,
                "Highway BTreeMap only supports 32-bit and 64-bit values.");

  using Type = If<sizeof(ValueT) == 4, uint32_t, uint64_t>;
};

// SIMD-accelerated ordered map from 32/64-bit integer, pointer, or enum keys to
// trivially copyable 32/64-bit values, with an API modelled on std::map /
// absl::btree_map. Keys are stored delta-compressed in 512-byte leaves; SIMD
// kernels are selected at runtime via dynamic dispatch. Keys are always ordered
// by their numeric, address, or underlying enum value; custom operator<
// overloads and key_compare functors are ignored.
//
// Iterator invalidation: as with absl::btree_map, if an insertion or erasure
// occurs (insert, insert_or_assign, emplace, operator[], erase, clear, Build,
// move, swap, assignment), ALL outstanding iterators, pointers and references
// may be invalidated, including end() and ValueT& obtained from operator[]/at/
// FindValue. Note: invalidating iterators on swap is stricter than
// absl::btree_map because Highway iterators bind to `&state_` for O(1)
// cross-container validation. To continue iterating after a mutation, use the
// iterator returned by insert() or erase(iterator):
//   for (auto it = m.begin(); it != m.end();) {
//     if (ShouldErase(it->second)) it = m.erase(it); else ++it;
//   }
template <typename KeyT, typename ValueT>
class HWY_ATTR_OWNER BTreeMap {
 public:
  using key_type = KeyT;
  using mapped_type = ValueT;
  using value_type = std::pair<KeyT, ValueT>;
  using size_type = size_t;
  using difference_type = ptrdiff_t;
  using key_compare = std::less<KeyT>;
  using allocator_type = std::allocator<value_type>;

  using StorageValueT = typename ValueStorageTraits<ValueT>::Type;
  using StorageKeyT = typename KeyCodec<KeyT>::StorageKey;
  using LeafT = MapLeafNode<StorageKeyT, StorageValueT>;
  using StateT = BTreeState<StorageKeyT, LeafT>;
  static constexpr StorageKeyT kSignMask = KeyCodec<KeyT>::kSignMask;

  static constexpr bool kIsMap = true;

  BTreeMap() = default;
  explicit BTreeMap(const key_compare& /*comp*/,
                    const allocator_type& /*alloc*/ = allocator_type()) {}
  explicit BTreeMap(const allocator_type& /*alloc*/) {}
  ~BTreeMap() { clear(); }

  BTreeMap(const BTreeMap& other) {
    Dispatch::CopyConstruct(&state_, &other.state_);
  }
  BTreeMap& operator=(const BTreeMap& other) {
    if (this != &other) {
      Dispatch::CopyAssign(&state_, &other.state_);
    }
    return *this;
  }
  BTreeMap(BTreeMap&& other) noexcept {
    Dispatch::MoveConstruct(&state_, &other.state_);
  }
  BTreeMap& operator=(BTreeMap&& other) noexcept {
    if (this != &other) {
      Dispatch::MoveAssign(&state_, &other.state_);
    }
    return *this;
  }
  BTreeMap& operator=(std::initializer_list<value_type> ilist) {
    clear();
    for (const auto& v : ilist) insert(v.first, v.second);
    return *this;
  }

  // Bulk-builds a map from `num_keys` keys and values in O(N) time if keys are
  // strictly ascending, or O(N log N) time via VQSort if unsorted or duplicate
  // keys are present (retaining the first occurrence of each duplicate key).
  // Key and value arrays cross an opaque function-pointer dispatch table into
  // `btree-inl.h` as `const StorageKeyT*` (with `kSignMask`) and `const void*`.
  // Assigning the result to an existing map invalidates all of its iterators.
  static BTreeMap Build(const KeyT* keys, const ValueT* values, size_t num_keys,
                        float fill_ratio = 1.0f) {
    BTreeMap map;
    Dispatch::Build(reinterpret_cast<const StorageKeyT*>(keys),
                    static_cast<const void*>(values), num_keys, fill_ratio,
                    kSignMask, &map.state_);
    return map;
  }

  // Removes all elements. Invalidates all iterators, pointers and references.
  void clear() { Dispatch::Clear(&state_); }

  // ---------------------------------------------------------------------------
  // Bidirectional Iterators & Value Proxies
  // ---------------------------------------------------------------------------
  struct MapConstRef {
    const KeyT first;
    const mapped_type& second;
    // Lets `value_type kv = *it;` and range constructors such as
    // std::vector<value_type>(m.begin(), m.end()) compile.
    operator std::pair<KeyT, mapped_type>() const { return {first, second}; }
  };

  struct MapConstArrowProxy {
    MapConstRef ref;
    const MapConstRef* operator->() const HWY_LIFETIME_BOUND { return &ref; }
  };

  struct MapMutRef {
    const KeyT first;
    mapped_type& second;
    operator std::pair<KeyT, mapped_type>() const { return {first, second}; }
    // iterator::reference -> const_iterator::reference, as for std containers.
    operator MapConstRef() const { return {first, second}; }
  };

  struct MapMutArrowProxy {
    MapMutRef ref;
    const MapMutRef* operator->() const HWY_LIFETIME_BOUND { return &ref; }
  };

  class HWY_ATTR_VIEW const_iterator {
   public:
    using iterator_category = std::bidirectional_iterator_tag;
    using value_type = std::pair<KeyT, ValueT>;
    using difference_type = std::ptrdiff_t;
    using reference = MapConstRef;
    using pointer = MapConstArrowProxy;

    const_iterator() = default;

    // Reinterprets the aligned StorageValueT* array in the leaf node as
    // const mapped_type* with zero copy overhead.
    auto operator*() const {
      AssertValidGeneration();
      HWY_DASSERT_M(
          leaf_ != nullptr && slot_ < leaf_->NumKeys(),
          "Attempting to dereference an invalid or end() BTree iterator");
      const auto* vals = reinterpret_cast<const mapped_type*>(leaf_->Values());
      return MapConstRef{KeyCodec<KeyT>::FromStorage(GetLeafKey(leaf_, slot_)),
                         vals[slot_]};
    }
    auto operator->() const { return MapConstArrowProxy{operator*()}; }

    const_iterator& operator++() HWY_LIFETIME_BOUND {
      AssertValidGeneration();
      if (HWY_UNLIKELY(leaf_ == nullptr)) return *this;
      slot_++;
      if (HWY_UNLIKELY(slot_ >= leaf_->NumKeys())) {
        last_leaf_ = leaf_;
        leaf_ = leaf_->Next();
        slot_ = 0;
      }
      return *this;
    }

    const_iterator operator++(int) {
      const_iterator tmp = *this;
      ++(*this);
      return tmp;
    }

    const_iterator& operator--() HWY_LIFETIME_BOUND {
      AssertValidGeneration();
      if (HWY_UNLIKELY(leaf_ == nullptr)) {
        leaf_ = last_leaf_;
        slot_ = (leaf_ != nullptr) ? leaf_->NumKeys() - 1 : 0;
        return *this;
      }
      if (HWY_UNLIKELY(slot_ == 0)) {
        leaf_ = leaf_->Prev();
        slot_ = (leaf_ != nullptr) ? leaf_->NumKeys() - 1 : 0;
      } else {
        --slot_;
      }
      return *this;
    }

    const_iterator operator--(int) {
      const_iterator tmp = *this;
      --(*this);
      return tmp;
    }

    bool operator==(const const_iterator& other) const {
#if HWY_BTREE_CHECK_ITERATORS
      HWY_ASSERT_M(
          owner_state_ == other.owner_state_,
          "Comparing iterators from different or default-constructed BTrees");
      if (owner_state_ != nullptr) {
        HWY_ASSERT_M(generation_ == owner_state_->Generation() &&
                         other.generation_ == owner_state_->Generation(),
                     "Attempting to compare an invalidated BTree iterator");
      }
#endif
      if (leaf_ == nullptr && other.leaf_ == nullptr) return true;
      return leaf_ == other.leaf_ && slot_ == other.slot_;
    }
    bool operator!=(const const_iterator& other) const {
      return !(*this == other);
    }

    const LeafT* node() const { return leaf_; }
    const LeafT* leaf() const { return leaf_; }
    size_t slot() const { return slot_; }
#if HWY_BTREE_CHECK_ITERATORS
    const StateT* owner_state() const { return owner_state_; }
    size_t generation() const { return generation_; }
#endif

   protected:
    friend class BTreeMap;

    const_iterator(const LeafT* leaf HWY_LIFETIME_BOUND, size_t slot,
                   const LeafT* last_leaf HWY_LIFETIME_BOUND
#if HWY_BTREE_CHECK_ITERATORS
                   ,
                   const StateT* owner_state HWY_LIFETIME_BOUND,
                   size_t generation
#endif
                   )
        : leaf_(leaf),
          slot_(slot),
          last_leaf_(last_leaf)
#if HWY_BTREE_CHECK_ITERATORS
          ,
          owner_state_(owner_state),
          generation_(generation)
#endif
    {
    }

    void AssertValidGeneration() const {
#if HWY_BTREE_CHECK_ITERATORS
      HWY_ASSERT_M(
          owner_state_ != nullptr && owner_state_->Generation() == generation_,
          "Attempting to use an invalidated BTree iterator");
#endif
    }

    const LeafT* leaf_ = nullptr;
    size_t slot_ = 0;
    const LeafT* last_leaf_ = nullptr;
#if HWY_BTREE_CHECK_ITERATORS
    const StateT* owner_state_ = nullptr;
    size_t generation_ = 0;
#endif
  };

  class HWY_ATTR_VIEW iterator : public const_iterator {
   public:
    using iterator_category = std::bidirectional_iterator_tag;
    using value_type = std::pair<KeyT, ValueT>;
    using difference_type = std::ptrdiff_t;
    using reference = MapMutRef;
    using pointer = MapMutArrowProxy;

    iterator() = default;

    // Reinterprets the aligned StorageValueT* array in the leaf node as
    // mapped_type*, providing a mutable reference that allows in-place
    // mutation.
    auto operator*() const {
      this->AssertValidGeneration();
      HWY_DASSERT_M(
          this->leaf_ != nullptr && this->slot_ < this->leaf_->NumKeys(),
          "Attempting to dereference an invalid or end() BTree iterator");
      auto* vals = reinterpret_cast<mapped_type*>(
          const_cast<LeafT*>(this->leaf_)->Values());
      return MapMutRef{
          KeyCodec<KeyT>::FromStorage(GetLeafKey(this->leaf_, this->slot_)),
          vals[this->slot_]};
    }
    auto operator->() const { return MapMutArrowProxy{operator*()}; }

    iterator& operator++() HWY_LIFETIME_BOUND {
      const_iterator::operator++();
      return *this;
    }

    iterator operator++(int) {
      iterator tmp = *this;
      ++(*this);
      return tmp;
    }

    iterator& operator--() HWY_LIFETIME_BOUND {
      const_iterator::operator--();
      return *this;
    }

    iterator operator--(int) {
      iterator tmp = *this;
      --(*this);
      return tmp;
    }

    LeafT* node() const { return const_cast<LeafT*>(this->leaf_); }
    LeafT* leaf() const { return const_cast<LeafT*>(this->leaf_); }

   private:
    friend class BTreeMap;

    iterator(LeafT* leaf HWY_LIFETIME_BOUND, size_t slot,
             LeafT* last_leaf HWY_LIFETIME_BOUND
#if HWY_BTREE_CHECK_ITERATORS
             ,
             const StateT* owner_state HWY_LIFETIME_BOUND, size_t generation
#endif
             )
        : const_iterator(leaf, slot, last_leaf
#if HWY_BTREE_CHECK_ITERATORS
                         ,
                         owner_state, generation
#endif
          ) {
    }
  };

  class HWY_ATTR_VIEW const_reverse_iterator {
   public:
    using iterator_category = std::bidirectional_iterator_tag;
    using value_type = std::pair<KeyT, ValueT>;
    using difference_type = std::ptrdiff_t;
    using reference = MapConstRef;
    using pointer = MapConstArrowProxy;

    const_reverse_iterator() = default;
    explicit const_reverse_iterator(const_iterator it HWY_LIFETIME_BOUND)
        : current_(it) {}

    auto operator*() const {
      auto tmp = current_;
      --tmp;
      return *tmp;
    }

    auto operator->() const {
      auto tmp = current_;
      --tmp;
      return tmp.operator->();
    }

    const_reverse_iterator& operator++() HWY_LIFETIME_BOUND {
      --current_;
      return *this;
    }
    const_reverse_iterator operator++(int) {
      const_reverse_iterator tmp = *this;
      --current_;
      return tmp;
    }
    const_reverse_iterator& operator--() HWY_LIFETIME_BOUND {
      ++current_;
      return *this;
    }
    const_reverse_iterator operator--(int) {
      const_reverse_iterator tmp = *this;
      ++current_;
      return tmp;
    }

    bool operator==(const const_reverse_iterator& other) const {
      return current_ == other.current_;
    }
    bool operator!=(const const_reverse_iterator& other) const {
      return !(*this == other);
    }

    const_iterator base() const { return current_; }

   private:
    const_iterator current_;
  };

  class HWY_ATTR_VIEW reverse_iterator {
   public:
    using iterator_category = std::bidirectional_iterator_tag;
    using value_type = std::pair<KeyT, ValueT>;
    using difference_type = std::ptrdiff_t;
    using reference = MapMutRef;
    using pointer = MapMutArrowProxy;

    reverse_iterator() = default;
    explicit reverse_iterator(iterator it HWY_LIFETIME_BOUND) : current_(it) {}

    auto operator*() const {
      auto tmp = current_;
      --tmp;
      return *tmp;
    }

    auto operator->() const {
      auto tmp = current_;
      --tmp;
      return tmp.operator->();
    }

    reverse_iterator& operator++() HWY_LIFETIME_BOUND {
      --current_;
      return *this;
    }
    reverse_iterator operator++(int) {
      reverse_iterator tmp = *this;
      --current_;
      return tmp;
    }
    reverse_iterator& operator--() HWY_LIFETIME_BOUND {
      ++current_;
      return *this;
    }
    reverse_iterator operator--(int) {
      reverse_iterator tmp = *this;
      ++current_;
      return tmp;
    }

    bool operator==(const reverse_iterator& other) const {
      return current_ == other.current_;
    }
    bool operator!=(const reverse_iterator& other) const {
      return !(*this == other);
    }
    // Mixed comparisons (rit == crit). Needed before C++20, where the
    // implicit object parameter does not undergo user-defined conversions.
    bool operator==(const const_reverse_iterator& other) const {
      return current_ == other.base();
    }
    bool operator!=(const const_reverse_iterator& other) const {
      return !(*this == other);
    }

    operator const_reverse_iterator() const {
      return const_reverse_iterator(current_);
    }

    iterator base() const { return current_; }

   private:
    iterator current_;
  };

  using reference = typename iterator::reference;
  using const_reference = typename const_iterator::reference;
  using pointer = typename iterator::pointer;
  using const_pointer = typename const_iterator::pointer;

  iterator begin() HWY_LIFETIME_BOUND {
    return MakeIterator(state_.first_leaf_, 0);
  }
  const_iterator cbegin() const HWY_LIFETIME_BOUND { return begin(); }
  const_iterator begin() const HWY_LIFETIME_BOUND {
    return MakeConstIterator(state_.first_leaf_, 0);
  }
  iterator end() HWY_LIFETIME_BOUND { return MakeIterator(nullptr, 0); }
  const_iterator end() const HWY_LIFETIME_BOUND {
    return MakeConstIterator(nullptr, 0);
  }
  const_iterator cend() const HWY_LIFETIME_BOUND { return end(); }

  reverse_iterator rbegin() HWY_LIFETIME_BOUND {
    return reverse_iterator(end());
  }
  const_reverse_iterator rbegin() const HWY_LIFETIME_BOUND {
    return const_reverse_iterator(end());
  }
  const_reverse_iterator crbegin() const HWY_LIFETIME_BOUND {
    return const_reverse_iterator(end());
  }

  reverse_iterator rend() HWY_LIFETIME_BOUND {
    return reverse_iterator(begin());
  }
  const_reverse_iterator rend() const HWY_LIFETIME_BOUND {
    return const_reverse_iterator(begin());
  }
  const_reverse_iterator crend() const HWY_LIFETIME_BOUND {
    return const_reverse_iterator(begin());
  }

  // ---------------------------------------------------------------------------
  // Status & Accessors
  // ---------------------------------------------------------------------------
  size_t size() const { return state_.num_elements_; }
  size_t height() const { return state_.tree_height_; }
  bool empty() const { return state_.num_elements_ == 0; }

  struct value_compare {
    bool operator()(const value_type& lhs, const value_type& rhs) const {
      return lhs.first < rhs.first;
    }
  };

  value_compare value_comp() const { return value_compare(); }
  key_compare key_comp() const { return key_compare(); }
  allocator_type get_allocator() const { return allocator_type(); }

  void swap(BTreeMap& other) noexcept {
    if (this == &other) return;
    const size_t a_gen = state_.Generation();
    const size_t b_gen = other.state_.Generation();
    std::swap(state_, other.state_);
    state_.SetGeneration(a_gen + 1);
    other.state_.SetGeneration(b_gen + 1);
  }

  // ---------------------------------------------------------------------------
  // Element Access
  // ---------------------------------------------------------------------------
  // Returns a mutable reference to the value associated with key, inserting a
  // default-constructed value if the key does not exist. Reinterprets the
  // leaf's StorageValueT* array as ValueT* with zero overhead.
  ValueT& operator[](KeyT key) HWY_LIFETIME_BOUND {
    auto res = insert(key, ValueT{});
    auto* vals = reinterpret_cast<ValueT*>(res.first.leaf()->Values());
    return vals[res.first.slot()];
  }

  const ValueT& at(KeyT key) const HWY_LIFETIME_BOUND {
    auto it = find(key);
    if (HWY_UNLIKELY(it == end())) {
      HWY_ABORT("BTreeMap::at: key not found");
    }
    const auto* vals = reinterpret_cast<const ValueT*>(it.leaf()->Values());
    return vals[it.slot()];
  }

  ValueT& at(KeyT key) HWY_LIFETIME_BOUND {
    auto it = find(key);
    if (HWY_UNLIKELY(it == end())) {
      HWY_ABORT("BTreeMap::at: key not found");
    }
    auto* vals = reinterpret_cast<ValueT*>(it.leaf()->Values());
    return vals[it.slot()];
  }

  // ---------------------------------------------------------------------------
  // Range Queries & Mutation
  // ---------------------------------------------------------------------------
  const_iterator lower_bound(KeyT key) const HWY_LIFETIME_BOUND {
    auto res = Dispatch::LowerBound(&state_, KeyCodec<KeyT>::ToStorage(key));
    return MakeConstIterator(res.first, res.second);
  }
  const_iterator upper_bound(KeyT key) const HWY_LIFETIME_BOUND {
    auto res = Dispatch::UpperBound(&state_, KeyCodec<KeyT>::ToStorage(key));
    return MakeConstIterator(res.first, res.second);
  }
  const_iterator find(KeyT key) const HWY_LIFETIME_BOUND {
    auto res = Dispatch::Find(&state_, KeyCodec<KeyT>::ToStorage(key));
    return MakeConstIterator(res.first, res.second);
  }

  iterator lower_bound(KeyT key) HWY_LIFETIME_BOUND {
    auto it = static_cast<const BTreeMap*>(this)->lower_bound(key);
    return MakeIterator(const_cast<LeafT*>(it.node()), it.slot());
  }
  iterator upper_bound(KeyT key) HWY_LIFETIME_BOUND {
    auto it = static_cast<const BTreeMap*>(this)->upper_bound(key);
    return MakeIterator(const_cast<LeafT*>(it.node()), it.slot());
  }
  iterator find(KeyT key) HWY_LIFETIME_BOUND {
    auto it = static_cast<const BTreeMap*>(this)->find(key);
    return MakeIterator(const_cast<LeafT*>(it.node()), it.slot());
  }

  // Direct pointer lookup avoiding iterator construction. Reinterprets the
  // aligned 32-bit or 64-bit storage address to the user's ValueT*.
  const ValueT* FindValue(KeyT key) const HWY_LIFETIME_BOUND {
    const StorageValueT* p =
        Dispatch::FindValue(&state_, KeyCodec<KeyT>::ToStorage(key));
    return reinterpret_cast<const ValueT*>(p);
  }
  ValueT* FindValue(KeyT key) HWY_LIFETIME_BOUND {
    return const_cast<ValueT*>(
        static_cast<const BTreeMap*>(this)->FindValue(key));
  }

  // Inserts key and value. Passes `&value` as `const void*` across the
  // dispatch boundary (copied byte-wise via CopyBytes) so trivially copyable
  // structs with uninitialized padding bytes never hit bit_cast / noundef UB.
  // Returns (iterator to the element, whether it was inserted). If an
  // insertion occurs, all other iterators are invalidated.
  std::pair<iterator, bool> insert(KeyT key,
                                   const ValueT& value) HWY_LIFETIME_BOUND {
    auto res = Dispatch::Insert(&state_, KeyCodec<KeyT>::ToStorage(key),
                                static_cast<const void*>(&value),
                                /*assign_if_exists=*/false);
    return {MakeIterator(res.first.first, res.first.second), res.second};
  }
  std::pair<iterator, bool> insert(const value_type& kv) HWY_LIFETIME_BOUND {
    return insert(kv.first, kv.second);
  }
  template <typename... Args>
  std::pair<iterator, bool> emplace(KeyT key,
                                    Args&&... args) HWY_LIFETIME_BOUND {
    return insert(key, ValueT(std::forward<Args>(args)...));
  }
  std::pair<iterator, bool> insert_or_assign(KeyT key, const ValueT& value)
      HWY_LIFETIME_BOUND {
    auto res = Dispatch::Insert(&state_, KeyCodec<KeyT>::ToStorage(key),
                                static_cast<const void*>(&value),
                                /*assign_if_exists=*/true);
    return {MakeIterator(res.first.first, res.first.second), res.second};
  }
  // Inserts key and value using `hint` as a suggestion for the insertion
  // position. Returns an iterator to the inserted or existing element. If an
  // insertion occurs, all other iterators are invalidated.
  iterator insert(const_iterator hint, KeyT key,
                  const ValueT& value) HWY_LIFETIME_BOUND {
    AssertValidIterator(hint);
    auto res = Dispatch::InsertHint(&state_, hint.leaf(), hint.slot(),
                                    KeyCodec<KeyT>::ToStorage(key),
                                    static_cast<const void*>(&value),
                                    /*assign_if_exists=*/false);
    return MakeIterator(res.first, res.second);
  }
  iterator insert(const_iterator hint,
                  const value_type& kv) HWY_LIFETIME_BOUND {
    return insert(hint, kv.first, kv.second);
  }
  template <typename... Args>
  iterator emplace_hint(const_iterator hint, KeyT key,
                        Args&&... args) HWY_LIFETIME_BOUND {
    return insert(hint, key, ValueT(std::forward<Args>(args)...));
  }
  iterator insert_or_assign(const_iterator hint, KeyT key,
                            const ValueT& value) HWY_LIFETIME_BOUND {
    AssertValidIterator(hint);
    auto res = Dispatch::InsertHint(&state_, hint.leaf(), hint.slot(),
                                    KeyCodec<KeyT>::ToStorage(key),
                                    static_cast<const void*>(&value),
                                    /*assign_if_exists=*/true);
    return MakeIterator(res.first, res.second);
  }
  // Erases `key` if present. Returns the number of elements erased (0 or 1).
  // If an erasure occurs, all iterators are invalidated.
  size_t erase(KeyT key) {
    return Dispatch::Erase(&state_, KeyCodec<KeyT>::ToStorage(key));
  }
  // Erases the element at `pos` (must not be end()). Returns an iterator to the
  // following element, or end(). All other iterators are invalidated.
  iterator erase(const_iterator pos) HWY_LIFETIME_BOUND {
    AssertValidIterator(pos);
    auto res = Dispatch::EraseIter(&state_, pos.leaf(), pos.slot());
    return MakeIterator(res.first, res.second);
  }

  const LeafT* last_leaf() const HWY_LIFETIME_BOUND {
    return state_.last_leaf_;
  }
  LeafT* last_leaf() HWY_LIFETIME_BOUND { return state_.last_leaf_; }
  const StateT* state() const HWY_LIFETIME_BOUND { return &state_; }

  // Batch Query (Amortizes dynamic dispatch overhead)
  bool contains(KeyT key) const { return Contains(key); }
  bool Contains(KeyT key) const {
    return Dispatch::Contains(&state_, KeyCodec<KeyT>::ToStorage(key));
  }
  void ContainsBatch(const KeyT* keys, size_t count, bool* out) const {
    Dispatch::ContainsBatch(&state_, reinterpret_cast<const StorageKeyT*>(keys),
                            count, kSignMask, out);
  }
  void FindBatch(const KeyT* keys, size_t count, const_iterator* out) const {
#if HWY_BTREE_CHECK_ITERATORS
    static_assert(sizeof(const_iterator) ==
                  3 * sizeof(void*) + 2 * sizeof(size_t));
#else
    static_assert(sizeof(const_iterator) == 2 * sizeof(void*) + sizeof(size_t));
#endif
    static_assert(IsTriviallyCopyable<const_iterator>());
    static_assert(IsStandardLayout<const_iterator>());
    Dispatch::FindBatch(&state_, reinterpret_cast<const StorageKeyT*>(keys),
                        count, kSignMask, reinterpret_cast<void*>(out));
  }
  void LowerBoundBatch(const KeyT* keys, size_t count,
                       const_iterator* out) const {
#if HWY_BTREE_CHECK_ITERATORS
    static_assert(sizeof(const_iterator) ==
                  3 * sizeof(void*) + 2 * sizeof(size_t));
#else
    static_assert(sizeof(const_iterator) == 2 * sizeof(void*) + sizeof(size_t));
#endif
    static_assert(IsTriviallyCopyable<const_iterator>());
    static_assert(IsStandardLayout<const_iterator>());
    Dispatch::LowerBoundBatch(&state_,
                              reinterpret_cast<const StorageKeyT*>(keys), count,
                              kSignMask, reinterpret_cast<void*>(out));
  }
  // Bulk-lookups values directly into the caller's ValueT* output buffer.
  // Key and value buffers cross the opaque function-pointer dispatch boundary
  // into `btree-inl.h` as `const StorageKeyT*` (with `kSignMask`) and `void*`.
  void LookupBatch(const KeyT* keys, size_t count, ValueT* out_values,
                   bool* out_found) const {
    Dispatch::LookupBatch(&state_, reinterpret_cast<const StorageKeyT*>(keys),
                          count, kSignMask, static_cast<void*>(out_values),
                          out_found);
  }

 private:
  friend struct detail::BTreeIteratorAccess;
  using Dispatch = detail::MapDispatch<StorageKeyT, StorageValueT>;

  HWY_INLINE const_iterator
  MakeConstIterator(const LeafT* leaf, size_t slot) const HWY_LIFETIME_BOUND {
#if HWY_BTREE_CHECK_ITERATORS
    return const_iterator(leaf, slot, state_.last_leaf_, &state_,
                          state_.Generation());
#else
    return const_iterator(leaf, slot, state_.last_leaf_);
#endif
  }

  HWY_INLINE iterator MakeIterator(LeafT* leaf,
                                   size_t slot) HWY_LIFETIME_BOUND {
#if HWY_BTREE_CHECK_ITERATORS
    return iterator(leaf, slot, state_.last_leaf_, &state_,
                    state_.Generation());
#else
    return iterator(leaf, slot, state_.last_leaf_);
#endif
  }

  HWY_INLINE void AssertValidIterator(const const_iterator& it) const {
#if HWY_BTREE_CHECK_ITERATORS
    HWY_ASSERT_M(
        it.owner_state() == &state_,
        "Iterator belongs to a different or default-constructed BTree");
    HWY_ASSERT_M(it.generation() == state_.Generation(),
                 "Iterator was invalidated by a previous mutation");
#else
    (void)it;
#endif
  }

  StateT state_;
};

template <typename KeyT, typename ValueT>
void swap(BTreeMap<KeyT, ValueT>& a, BTreeMap<KeyT, ValueT>& b) noexcept {
  a.swap(b);
}

template <typename KeyT, typename ValueT>
using btree_map = BTreeMap<KeyT, ValueT>;

}  // namespace hwy

#endif  // HIGHWAY_HWY_CONTRIB_BTREE_BTREE_MAP_H_
