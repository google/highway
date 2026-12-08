// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0
// SPDX-License-Identifier: BSD-3-Clause

#include <stdint.h>
#include <stdio.h>

#include <limits>
#include <map>
#include <vector>

#include "hwy/contrib/btree/btree_nodes.h"

// Skip older x86 and redundant Arm targets (NEON_WITHOUT_AES, SVE2, and
// SVE2_128 still run) to keep CppCompile time well within CI limits.
#ifndef HWY_DISABLED_TARGETS
#define HWY_DISABLED_TARGETS                                              \
  (HWY_SSE2 | HWY_SSSE3 | HWY_SSE4 | HWY_NEON | HWY_NEON_BF16 | HWY_SVE | \
   HWY_SVE_256)
#endif  // HWY_DISABLED_TARGETS

#include "hwy/base.h"

// clang-format off
#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "hwy/contrib/btree/btree_map64_test.cc"  // NOLINT
// clang-format on

#include "hwy/foreach_target.h"  // IWYU pragma: keep
#include "hwy/highway.h"
// After highway.h
#include "hwy/contrib/btree/btree_map.h"
#include "hwy/contrib/btree/btree_test_util-inl.h"
#include "hwy/tests/hwy_gtest.h"
#include "hwy/tests/test_util-inl.h"

HWY_BEFORE_NAMESPACE();
namespace hwy {
namespace HWY_NAMESPACE {
namespace {

enum class ScopedSignedEnum64 : int64_t {};
enum class ScopedUnsignedEnum64 : uint64_t {};

struct Custom32 {
  int16_t a = 0;
  int16_t b = 0;

  constexpr Custom32() = default;
  constexpr Custom32(int v1, int v2)
      : a(static_cast<int16_t>(v1)), b(static_cast<int16_t>(v2)) {}

  bool operator==(const Custom32& other) const {
    return a == other.a && b == other.b;
  }
};
static_assert(sizeof(Custom32) == 4);
static_assert(hwy::IsTriviallyCopyable<Custom32>());

struct Custom64 {
  int32_t a = 0;
  int32_t b = 0;

  constexpr Custom64() = default;
  constexpr Custom64(int v1, int v2) : a(v1), b(v2) {}

  bool operator==(const Custom64& other) const {
    return a == other.a && b == other.b;
  }
};
static_assert(sizeof(Custom64) == 8);
static_assert(hwy::IsTriviallyCopyable<Custom64>());

#if (HWY_TARGET == HWY_SCALAR || HWY_TARGET == HWY_EMU128) && !HWY_IDE
#define DEFINE_MAP_KEY_STUBS(KeySuffix)               \
  HWY_NOINLINE void TestBTreeMap##KeySuffix##U32() {} \
  HWY_NOINLINE void TestBTreeMap##KeySuffix##I32() {} \
  HWY_NOINLINE void TestBTreeMap##KeySuffix##U64() {} \
  HWY_NOINLINE void TestBTreeMap##KeySuffix##I64() {} \
  HWY_NOINLINE void TestBTreeMap##KeySuffix##F32() {} \
  HWY_NOINLINE void TestBTreeMap##KeySuffix##F64() {}

DEFINE_MAP_KEY_STUBS(U64)
DEFINE_MAP_KEY_STUBS(I64)
#undef DEFINE_MAP_KEY_STUBS

HWY_NOINLINE void TestBTreeMapPtrAndEnum64() {}
HWY_NOINLINE void TestMapCustomValues64() {}
HWY_NOINLINE void TestMapBatchOperations64() {}
HWY_NOINLINE void TestMapSignedBoundaries64() {}
#else

void TestCustomValues64() {
  hwy::BTreeMap<int64_t, Custom64> map64;
  map64[-100] = Custom64(10, 20);
  map64[200] = Custom64(30, 40);
  HWY_ASSERT_EQ(size_t{2}, map64.size());
  HWY_ASSERT_EQ(true, (map64[-100] == Custom64(10, 20)));
  HWY_ASSERT_EQ(true, (map64[200] == Custom64(30, 40)));

  auto it = map64.find(200);
  HWY_ASSERT_EQ(true, it != map64.end());
  HWY_ASSERT_EQ(true, (it->second == Custom64(30, 40)));

  const Custom64* val_ptr = map64.FindValue(-100);
  HWY_ASSERT_EQ(true, val_ptr != nullptr);
  HWY_ASSERT_EQ(true, (*val_ptr == Custom64(10, 20)));
}

void TestPaddedValues64() {
  VerifyPaddedMapOps<hwy::BTreeMap<uint64_t, Padded64> >(
      [](Padded64* out, size_t i) {
        out->id = static_cast<uint32_t>(i * 17 + 1);
        out->active = (i & 1) != 0;
      });
  VerifyPaddedMapOps<hwy::BTreeMap<int64_t, Padded32> >(
      [](Padded32* out, size_t i) {
        out->tag = static_cast<uint16_t>(i * 13 + 3);
        out->ok = (i & 1) == 0;
      });
  VerifyPaddedMapOps<hwy::BTreeMap<uint64_t, InteriorPadded64> >(
      [](InteriorPadded64* out, size_t i) {
        out->val = static_cast<uint16_t>(i * 11 + 5);
        out->count = static_cast<uint32_t>(i * 29 + 7);
      });

  // Also exercise emplace / emplace_hint with constructor leaving padding
  // uninitialized.
  hwy::BTreeMap<uint64_t, Padded64> m64;
  auto [it1, ins1] = m64.emplace(10, uint32_t{42}, true);
  HWY_ASSERT_EQ(true, ins1);
  HWY_ASSERT_EQ(uint32_t{42}, it1->second.id);
  HWY_ASSERT_EQ(true, it1->second.active);
  auto it2 = m64.emplace_hint(it1, 20, uint32_t{99}, false);
  HWY_ASSERT_EQ(uint32_t{99}, it2->second.id);
  HWY_ASSERT_EQ(false, it2->second.active);
}

template <typename KeyT, typename ValueT, typename MakeValFunc>
void TestBatchOperationsForType(MakeValFunc make_val) {
  constexpr size_t kNumItems = 100;
  std::vector<KeyT> sorted_keys(kNumItems);
  std::vector<ValueT> sorted_vals(kNumItems);
  for (size_t i = 0; i < kNumItems; ++i) {
    sorted_keys[i] = KeyFromRawInt<KeyT>(i * 10);
    sorted_vals[i] = make_val(i);
  }

  // 1. Test BTreeMap::Build
  auto map = hwy::BTreeMap<KeyT, ValueT>::Build(sorted_keys.data(),
                                                sorted_vals.data(), kNumItems);
  HWY_ASSERT_EQ(kNumItems, map.size());

  // 2. Test ContainsBatch
  const KeyT queries[5] = {KeyFromRawInt<KeyT>(0), KeyFromRawInt<KeyT>(20),
                           KeyFromRawInt<KeyT>(25), KeyFromRawInt<KeyT>(990),
                           KeyFromRawInt<KeyT>(1000)};
  bool contains_out[5] = {};
  map.ContainsBatch(queries, 5, contains_out);
  HWY_ASSERT_EQ(true, contains_out[0]);
  HWY_ASSERT_EQ(true, contains_out[1]);
  HWY_ASSERT_EQ(false, contains_out[2]);
  HWY_ASSERT_EQ(true, contains_out[3]);
  HWY_ASSERT_EQ(false, contains_out[4]);

  // 3. Test FindBatch
  using const_iterator = typename hwy::BTreeMap<KeyT, ValueT>::const_iterator;
  const_iterator find_out[5] = {};
  map.FindBatch(queries, 5, find_out);
  HWY_ASSERT_EQ(true, find_out[0] != map.end());
  VerifyEqualValues(sorted_keys[0], find_out[0]->first);
  HWY_ASSERT_EQ(true, (find_out[0]->second == sorted_vals[0]));

  HWY_ASSERT_EQ(true, find_out[1] != map.end());
  VerifyEqualValues(sorted_keys[2], find_out[1]->first);
  HWY_ASSERT_EQ(true, (find_out[1]->second == sorted_vals[2]));

  HWY_ASSERT_EQ(true, find_out[2] == map.end());
  HWY_ASSERT_EQ(true, find_out[3] != map.end());
  HWY_ASSERT_EQ(true, find_out[4] == map.end());

  // 4. Test LowerBoundBatch
  const_iterator lb_out[5] = {};
  map.LowerBoundBatch(queries, 5, lb_out);
  HWY_ASSERT_EQ(true, lb_out[0] != map.end());
  VerifyEqualValues(sorted_keys[0], lb_out[0]->first);

  HWY_ASSERT_EQ(true, lb_out[1] != map.end());
  VerifyEqualValues(sorted_keys[2], lb_out[1]->first);

  HWY_ASSERT_EQ(true, lb_out[2] != map.end());
  VerifyEqualValues(KeyFromRawInt<KeyT>(30), lb_out[2]->first);

  HWY_ASSERT_EQ(true, lb_out[3] != map.end());
  VerifyEqualValues(sorted_keys[99], lb_out[3]->first);

  HWY_ASSERT_EQ(true, lb_out[4] == map.end());

  // 5. Test LookupBatch
  ValueT lookup_vals[5] = {};
  bool lookup_found[5] = {};
  map.LookupBatch(queries, 5, lookup_vals, lookup_found);
  HWY_ASSERT_EQ(true, lookup_found[0]);
  HWY_ASSERT_EQ(true, (lookup_vals[0] == sorted_vals[0]));

  HWY_ASSERT_EQ(true, lookup_found[1]);
  HWY_ASSERT_EQ(true, (lookup_vals[1] == sorted_vals[2]));

  HWY_ASSERT_EQ(false, lookup_found[2]);

  HWY_ASSERT_EQ(true, lookup_found[3]);
  HWY_ASSERT_EQ(true, (lookup_vals[3] == sorted_vals[99]));

  HWY_ASSERT_EQ(false, lookup_found[4]);
}

void TestBatchOperations64() {
  TestBatchOperationsForType<int64_t, double>(
      [](size_t i) { return static_cast<double>(i) * 2.5; });
  TestBatchOperationsForType<int64_t, Custom64>([](size_t i) {
    return Custom64(static_cast<int>(i), static_cast<int>(i * 3));
  });
  TestBatchOperationsForType<void*, Custom64>([](size_t i) {
    return Custom64(static_cast<int>(i), static_cast<int>(i * 3));
  });
  TestBatchOperationsForType<ScopedSignedEnum64, Custom32>([](size_t i) {
    return Custom32(static_cast<int>(i), static_cast<int>(i * 2));
  });
}

template <typename KeyT, typename ValueT>
void TestMapSpecificSemantics() {
  hwy::BTreeMap<KeyT, ValueT> map;
  const KeyT k10 = KeyFromRawInt<KeyT>(10);
  const KeyT k20 = KeyFromRawInt<KeyT>(20);
  const KeyT k30 = KeyFromRawInt<KeyT>(30);
  const KeyT k40 = KeyFromRawInt<KeyT>(40);
  const KeyT k999 = KeyFromRawInt<KeyT>(999);

  // 1. operator[] insertions and updates
  map[k10] = static_cast<ValueT>(100);
  map[k20] = static_cast<ValueT>(200);
  map[k30] = static_cast<ValueT>(300);
  HWY_ASSERT_EQ(size_t{3}, map.size());
  HWY_ASSERT_EQ(static_cast<ValueT>(100), map[k10]);
  HWY_ASSERT_EQ(static_cast<ValueT>(200), map[k20]);
  HWY_ASSERT_EQ(static_cast<ValueT>(300), map[k30]);

  // Overwrite via operator[]
  map[k20] = static_cast<ValueT>(250);
  HWY_ASSERT_EQ(static_cast<ValueT>(250), map[k20]);
  HWY_ASSERT_EQ(size_t{3}, map.size());

  // 2. at() checked access (testing both const and mutable overloads)
  const auto& const_map = map;
  HWY_ASSERT_EQ(static_cast<ValueT>(100), const_map.at(k10));
  HWY_ASSERT_EQ(static_cast<ValueT>(250), const_map.at(k20));
  map.at(k10) = static_cast<ValueT>(105);
  HWY_ASSERT_EQ(static_cast<ValueT>(105), const_map.at(k10));

  // 3. FindValue direct pointer lookup (testing both const and mutable
  // overloads)
  const auto* const_val_ptr = const_map.FindValue(k30);
  HWY_ASSERT_EQ(true, const_val_ptr != nullptr);
  HWY_ASSERT_EQ(static_cast<ValueT>(300), *const_val_ptr);
  HWY_ASSERT_EQ(true, const_map.FindValue(k999) == nullptr);

  auto* mut_val_ptr = map.FindValue(k30);
  HWY_ASSERT_EQ(true, mut_val_ptr != nullptr);
  HWY_ASSERT_EQ(static_cast<ValueT>(300), *mut_val_ptr);
  HWY_ASSERT_EQ(true, map.FindValue(k999) == nullptr);

  // 4. In-place mutable iterator value updates
  for (auto it = map.begin(); it != map.end(); ++it) {
    it->second += static_cast<ValueT>(1);
  }
  HWY_ASSERT_EQ(static_cast<ValueT>(106), map[k10]);
  HWY_ASSERT_EQ(static_cast<ValueT>(251), map[k20]);
  HWY_ASSERT_EQ(static_cast<ValueT>(301), map[k30]);

  // 5. insert_or_assign
  auto res1 = map.insert_or_assign(k10, static_cast<ValueT>(110));
  HWY_ASSERT_EQ(false, res1.second);  // existing key updated
  HWY_ASSERT_EQ(static_cast<ValueT>(110), map[k10]);

  auto res2 = map.insert_or_assign(k40, static_cast<ValueT>(400));
  HWY_ASSERT_EQ(true, res2.second);  // new key inserted
  HWY_ASSERT_EQ(static_cast<ValueT>(400), map[k40]);
  HWY_ASSERT_EQ(size_t{4}, map.size());
}

template <typename KeyT, typename ValueT>
void TestOneCombo() {
  RunFullTestSuite<hwy::BTreeMap<KeyT, ValueT>, std::map<KeyT, ValueT> >();
  TestMapSpecificSemantics<KeyT, ValueT>();
}

#define DEFINE_MAP_KEY_TESTS(KeySuffix, KeyT)        \
  HWY_NOINLINE void TestBTreeMap##KeySuffix##U32() { \
    TestOneCombo<KeyT, uint32_t>();                  \
  }                                                  \
  HWY_NOINLINE void TestBTreeMap##KeySuffix##I32() { \
    TestOneCombo<KeyT, int32_t>();                   \
  }                                                  \
  HWY_NOINLINE void TestBTreeMap##KeySuffix##U64() { \
    TestOneCombo<KeyT, uint64_t>();                  \
  }                                                  \
  HWY_NOINLINE void TestBTreeMap##KeySuffix##I64() { \
    TestOneCombo<KeyT, int64_t>();                   \
  }                                                  \
  HWY_NOINLINE void TestBTreeMap##KeySuffix##F32() { \
    TestOneCombo<KeyT, float>();                     \
  }                                                  \
  HWY_NOINLINE void TestBTreeMap##KeySuffix##F64() { \
    TestOneCombo<KeyT, double>();                    \
  }

DEFINE_MAP_KEY_TESTS(U64, uint64_t)
DEFINE_MAP_KEY_TESTS(I64, int64_t)

#undef DEFINE_MAP_KEY_TESTS

HWY_NOINLINE void TestBTreeMapPtrAndEnum64() {
  fprintf(stderr,
          "Running Public API BTreeMap pointer and 64-bit enum key tests...\n");
  TestOneCombo<uint64_t*, uint64_t>();
  TestOneCombo<const uint32_t*, double>();
  TestOneCombo<void*, uint32_t>();
  TestOneCombo<ScopedSignedEnum64, double>();
  TestOneCombo<ScopedUnsignedEnum64, uint64_t>();
}

HWY_NOINLINE void TestMapCustomValues64() {
  fprintf(stderr, "Running Custom64 and padded value type tests...\n");
  TestCustomValues64();
  TestPaddedValues64();
}

HWY_NOINLINE void TestMapBatchOperations64() {
  fprintf(stderr,
          "Running 64-bit batch operations tests (double, Custom32, "
          "Custom64)...\n");
  TestBatchOperations64();
}

template <typename SignedKeyT, typename ValueT>
void VerifySignedMapBoundaries() {
  constexpr SignedKeyT kMin = std::numeric_limits<SignedKeyT>::min();
  constexpr SignedKeyT kMax = std::numeric_limits<SignedKeyT>::max();
  const SignedKeyT sorted_keys[] = {kMin, -1000, -1, 0, 1, 1000, kMax};
  const ValueT sorted_vals[] = {10, 20, 30, 40, 50, 60, 70};
  constexpr size_t kNumKeys = sizeof(sorted_keys) / sizeof(sorted_keys[0]);

  auto map_sorted = hwy::BTreeMap<SignedKeyT, ValueT>::Build(
      sorted_keys, sorted_vals, kNumKeys);
  HWY_ASSERT_EQ(kNumKeys, map_sorted.size());

  // Unsorted with duplicates: first occurrence of each key must win.
  const SignedKeyT unsorted_keys[] = {kMax, 0,    kMin, -1,    0,
                                      1,    kMin, 1000, -1000, kMax};
  const ValueT unsorted_vals[] = {70, 40, 10, 30, 999, 50, 888, 60, 20, 777};
  auto map_unsorted = hwy::BTreeMap<SignedKeyT, ValueT>::Build(
      unsorted_keys, unsorted_vals,
      sizeof(unsorted_keys) / sizeof(unsorted_keys[0]));
  HWY_ASSERT_EQ(kNumKeys, map_unsorted.size());

  // Exercise CopyConstruct and CopyAssign on signed storage-erased maps.
  hwy::BTreeMap<SignedKeyT, ValueT> copied(map_sorted);
  hwy::BTreeMap<SignedKeyT, ValueT> assigned;
  assigned = map_unsorted;

  for (const auto* m : {&map_sorted, &map_unsorted, &copied, &assigned}) {
    size_t idx = 0;
    for (auto kv : *m) {
      HWY_ASSERT_EQ(sorted_keys[idx], kv.first);
      HWY_ASSERT_EQ(sorted_vals[idx], kv.second);
      ++idx;
    }
    HWY_ASSERT_EQ(kNumKeys, idx);

    // 11 queries = 8-way SIMD micro-batch + 3-element scalar tail.
    const SignedKeyT queries[11] = {kMin, -2000, -1000, -2,   -1,  0,
                                    1,    2,     1000,  2000, kMax};
    const bool expected_found[11] = {true, false, true, false, true, true,
                                     true, false, true, false, true};
    const ValueT expected_vals[11] = {10, 0, 20, 0, 30, 40, 50, 0, 60, 0, 70};

    // Test both < 8 tail-only (count = 5) and >= 8 pipelined + tail (11).
    for (size_t count : {size_t{5}, size_t{11}}) {
      bool found[11] = {};
      m->ContainsBatch(queries, count, found);
      ValueT out_vals[11] = {};
      bool lookup_found[11] = {};
      m->LookupBatch(queries, count, out_vals, lookup_found);
      typename hwy::BTreeMap<SignedKeyT, ValueT>::const_iterator find_it[11] =
          {};
      m->FindBatch(queries, count, find_it);
      typename hwy::BTreeMap<SignedKeyT, ValueT>::const_iterator lb_it[11] = {};
      m->LowerBoundBatch(queries, count, lb_it);

      for (size_t i = 0; i < count; ++i) {
        HWY_ASSERT_EQ(expected_found[i], found[i]);
        HWY_ASSERT_EQ(expected_found[i], lookup_found[i]);
        HWY_ASSERT_EQ(expected_found[i], find_it[i] != m->end());
        if (expected_found[i]) {
          HWY_ASSERT_EQ(expected_vals[i], out_vals[i]);
          HWY_ASSERT_EQ(queries[i], find_it[i]->first);
          HWY_ASSERT_EQ(expected_vals[i], find_it[i]->second);
        }
        auto scalar_lb = m->lower_bound(queries[i]);
        HWY_ASSERT(lb_it[i] == scalar_lb);
      }
    }
  }
}

HWY_NOINLINE void TestMapSignedBoundaries64() {
  VerifySignedMapBoundaries<int64_t, uint32_t>();
  VerifySignedMapBoundaries<int64_t, uint64_t>();
}

#endif  // (HWY_TARGET == HWY_SCALAR || HWY_TARGET == HWY_EMU128) && !HWY_IDE

}  // namespace
// NOLINTNEXTLINE(google-readability-namespace-comments)
}  // namespace HWY_NAMESPACE
}  // namespace hwy
HWY_AFTER_NAMESPACE();

#if HWY_ONCE
namespace hwy {
HWY_BEFORE_TEST(BTreeMap64PublicTest);
#define EXPORT_MAP_KEY_TESTS(KeySuffix)                                      \
  HWY_EXPORT_AND_TEST_P(BTreeMap64PublicTest, TestBTreeMap##KeySuffix##U32); \
  HWY_EXPORT_AND_TEST_P(BTreeMap64PublicTest, TestBTreeMap##KeySuffix##I32); \
  HWY_EXPORT_AND_TEST_P(BTreeMap64PublicTest, TestBTreeMap##KeySuffix##U64); \
  HWY_EXPORT_AND_TEST_P(BTreeMap64PublicTest, TestBTreeMap##KeySuffix##I64); \
  HWY_EXPORT_AND_TEST_P(BTreeMap64PublicTest, TestBTreeMap##KeySuffix##F32); \
  HWY_EXPORT_AND_TEST_P(BTreeMap64PublicTest, TestBTreeMap##KeySuffix##F64)

EXPORT_MAP_KEY_TESTS(U64);
EXPORT_MAP_KEY_TESTS(I64);
#undef EXPORT_MAP_KEY_TESTS
HWY_EXPORT_AND_TEST_P(BTreeMap64PublicTest, TestBTreeMapPtrAndEnum64);
HWY_EXPORT_AND_TEST_P(BTreeMap64PublicTest, TestMapCustomValues64);
HWY_EXPORT_AND_TEST_P(BTreeMap64PublicTest, TestMapBatchOperations64);
HWY_EXPORT_AND_TEST_P(BTreeMap64PublicTest, TestMapSignedBoundaries64);
HWY_AFTER_TEST();

#if defined(GTEST_HAS_DEATH_TEST) && (HWY_TARGETS != HWY_SCALAR)

TEST(BTreeMap64DeathTest, EraseEndAndOutOfRangeSlot) {
  using Map = hwy::BTreeMap<uint64_t, uint64_t>;
  Map m;
  m.insert(10, 100);
  m.insert(20, 200);
  m.insert(30, 300);

  ASSERT_DEATH(m.erase(m.end()), "iterator is not dereferenceable");

  auto first = m.begin();
  auto oob = hwy::detail::BTreeIteratorAccess::MakeConstIterator(
      m, first.leaf(), first.leaf()->NumKeys());
  ASSERT_DEATH(m.erase(oob), "iterator is not dereferenceable");
  ASSERT_DEATH(m.insert(oob, 99, 990), "iterator slot out of range");

#if HWY_IS_DEBUG_BUILD
  ASSERT_DEATH((void)*m.end(), "dereference an invalid or end");
  ASSERT_DEATH((void)m.end().operator->(), "dereference an invalid or end");
  ASSERT_DEATH((void)*oob, "dereference an invalid or end");
#endif  // HWY_IS_DEBUG_BUILD

  // Non-end() hint on an empty tree is rejected even without sanitizer checks.
  Map empty_map;
#if HWY_BTREE_CHECK_ITERATORS
  ASSERT_DEATH(empty_map.insert(first, 1, 10),
               "different or default-constructed BTree");
#else
  ASSERT_DEATH(empty_map.insert(first, 1, 10),
               "non-end iterator on empty tree");
#endif

  // Realistic stale-slot shrink (erasing the last key makes `it.slot() ==
  // NumKeys()`): caught by generation check under sanitizers and by always-on
  // HWY_ASSERT bounds checks in -c opt / fastbuild.
  auto stale_tail = m.find(30);
  m.erase(30);
#if HWY_BTREE_CHECK_ITERATORS
  ASSERT_DEATH(m.erase(stale_tail), "invalidated by a previous mutation");
  ASSERT_DEATH(m.insert(stale_tail, 25, 250),
               "invalidated by a previous mutation");
#else
  ASSERT_DEATH(m.erase(stale_tail), "iterator is not dereferenceable");
  ASSERT_DEATH(m.insert(stale_tail, 25, 250), "iterator slot out of range");
#endif

  // Stale non-end() hint after clear() on a now-empty tree.
  auto stale_before_clear = m.begin();
  m.clear();
#if HWY_BTREE_CHECK_ITERATORS
  ASSERT_DEATH(m.insert(stale_before_clear, 5, 50),
               "invalidated by a previous mutation");
#else
  ASSERT_DEATH(m.insert(stale_before_clear, 5, 50),
               "non-end iterator on empty tree");
#endif
}

#if HWY_BTREE_CHECK_ITERATORS
TEST(BTreeMap64DeathTest, SanitizerGenerationAndOwnerChecks) {
  using Map = hwy::BTreeMap<uint64_t, uint64_t>;
  Map a;
  a.insert(10, 100);
  a.insert(20, 200);
  a.insert(30, 300);

  // Two default-constructed iterators may still be compared.
  Map::const_iterator def1;
  Map::const_iterator def2;
  HWY_ASSERT(def1 == def2);

  // Non-mutating duplicate insert and missing erase do not invalidate live
  // iterators.
  auto live_it = a.find(20);
  auto rev_it = a.rbegin();
  HWY_ASSERT(!a.insert(20, 999).second);
  HWY_ASSERT_EQ(size_t{0}, a.erase(999));
  HWY_ASSERT_EQ(uint64_t{20}, live_it->first);
  HWY_ASSERT_EQ(uint64_t{200}, live_it->second);
  HWY_ASSERT_EQ(uint64_t{30}, rev_it->first);

  // Mutating `a` invalidates all outstanding iterators (including
  // reverse_iterator and operator->) even when slot < count.
  a.insert(5, 50);
  ASSERT_DEATH((void)*live_it, "invalidated BTree iterator");
  ASSERT_DEATH((void)live_it->first, "invalidated BTree iterator");
  ASSERT_DEATH(++live_it, "invalidated BTree iterator");
  ASSERT_DEATH(--live_it, "invalidated BTree iterator");
  ASSERT_DEATH((void)(live_it == a.end()), "invalidated BTree iterator");
  ASSERT_DEATH((void)*rev_it, "invalidated BTree iterator");
  ASSERT_DEATH((void)rev_it->first, "invalidated BTree iterator");
  ASSERT_DEATH(a.erase(live_it), "invalidated by a previous mutation");
  ASSERT_DEATH(a.insert(live_it, 25, 250),
               "invalidated by a previous mutation");

  // Batch lookup iterators (both 8-way SIMD loop and scalar tail, including
  // hits, misses, and next-leaf rollover in LowerBoundBatch) carry valid
  // owner/generation metadata until the next mutation.
  Map big;
  for (uint64_t i = 0; i < 200; ++i) {
    big.insert(i * 10, i * 100);
  }
  HWY_ASSERT(big.height() >= 1);
  const auto* first_leaf = big.state()->first_leaf_;
  HWY_ASSERT(first_leaf != nullptr && first_leaf->Next() != nullptr);
  const uint64_t leaf0_max = GetLeafKey(first_leaf, first_leaf->NumKeys() - 1);
  const uint64_t leaf1_min = GetLeafKey(first_leaf->Next(), 0);
  HWY_ASSERT(leaf1_min - leaf0_max >= 3);
  const uint64_t rollover_q = leaf0_max + 1;

  constexpr size_t kBatchCount = 10;  // 8-way SIMD micro-batch + 2 scalar tail
  const uint64_t queries[kBatchCount] = {
      0,    5,  rollover_q, 50000, leaf0_max, leaf1_min, leaf1_min + 1,
      1990, 20, 25};
  Map::const_iterator find_out[kBatchCount];
  Map::const_iterator lb_out[kBatchCount];
  big.FindBatch(queries, kBatchCount, find_out);
  big.LowerBoundBatch(queries, kBatchCount, lb_out);

  for (size_t i = 0; i < kBatchCount; ++i) {
    HWY_ASSERT(find_out[i] == big.find(queries[i]));
    HWY_ASSERT(lb_out[i] == big.lower_bound(queries[i]));
  }
  HWY_ASSERT(find_out[0] != big.end());
  HWY_ASSERT_EQ(uint64_t{0}, find_out[0]->second);
  HWY_ASSERT(find_out[2] == big.end());
  HWY_ASSERT(find_out[3] == big.end());
  HWY_ASSERT(lb_out[2] != big.end());
  HWY_ASSERT_EQ(leaf1_min, lb_out[2]->first);
  HWY_ASSERT(lb_out[3] == big.end());

  big.insert(1, 1);
  ASSERT_DEATH((void)*find_out[0], "invalidated BTree iterator");
  ASSERT_DEATH((void)(find_out[3] == big.end()), "invalidated BTree iterator");
  ASSERT_DEATH((void)*find_out[8], "invalidated BTree iterator");
  ASSERT_DEATH((void)*lb_out[0], "invalidated BTree iterator");
  ASSERT_DEATH((void)*lb_out[2], "invalidated BTree iterator");
  ASSERT_DEATH((void)(lb_out[3] == big.end()), "invalidated BTree iterator");
  ASSERT_DEATH((void)*lb_out[8], "invalidated BTree iterator");

  // Cross-container iterators are rejected on both non-empty and empty trees.
  Map b;
  b.insert(10, 100);
  b.insert(20, 200);
  b.insert(30, 300);
  Map empty_map;
  ASSERT_DEATH(a.erase(b.find(20)), "different or default-constructed BTree");
  ASSERT_DEATH(a.insert(b.find(20), 15, 150),
               "different or default-constructed BTree");
  ASSERT_DEATH(a.insert_or_assign(b.find(20), 15, 150),
               "different or default-constructed BTree");
  ASSERT_DEATH(empty_map.insert(b.find(20), 15, 150),
               "different or default-constructed BTree");
  ASSERT_DEATH((void)(a.begin() == b.begin()),
               "different or default-constructed BTree");

  // Default-constructed iterators are rejected against live trees.
  ASSERT_DEATH((void)(def1 == a.end()),
               "different or default-constructed BTree");
  ASSERT_DEATH(a.erase(def1), "different or default-constructed BTree");
  ASSERT_DEATH(a.insert(def1, 1, 10), "different or default-constructed BTree");

  // swap(), clear(), copy assignment, move construction, and move assignment
  // invalidate outstanding iterators.
  auto swap_it_a = a.begin();
  auto swap_it_b = b.begin();
  a.swap(b);
  ASSERT_DEATH((void)*swap_it_a, "invalidated BTree iterator");
  ASSERT_DEATH((void)*swap_it_b, "invalidated BTree iterator");

  auto copy_dst_it = a.begin();
  auto copy_src_it = b.begin();
  a = b;
  ASSERT_DEATH((void)*copy_dst_it, "invalidated BTree iterator");
  HWY_ASSERT_EQ(uint64_t{5}, copy_src_it->first);

  auto clear_it = a.begin();
  a.clear();
  ASSERT_DEATH((void)(clear_it == a.end()), "invalidated BTree iterator");

  a.insert(40, 400);
  auto move_dst_it = a.begin();
  auto move_src_it = b.begin();
  a = std::move(b);
  ASSERT_DEATH((void)*move_dst_it, "invalidated BTree iterator");
  ASSERT_DEATH((void)*move_src_it, "invalidated BTree iterator");

  auto move_ctor_it = a.begin();
  Map moved = std::move(a);
  (void)moved;
  ASSERT_DEATH((void)*move_ctor_it, "invalidated BTree iterator");
}
#endif  // HWY_BTREE_CHECK_ITERATORS

#endif  // defined(GTEST_HAS_DEATH_TEST) && (HWY_TARGETS != HWY_SCALAR)

}  // namespace hwy
HWY_TEST_MAIN();
#endif  // HWY_ONCE
