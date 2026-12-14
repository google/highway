// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0
// SPDX-License-Identifier: BSD-3-Clause

#include <stdint.h>
#include <stdio.h>

#include <limits>
#include <set>
#include <vector>

#include "hwy/contrib/btree/btree_nodes.h"

// Skip older x86 and redundant Arm targets (NEON_WITHOUT_AES, SVE2, and
// SVE2_128 still run) to keep CppCompile time well within CI limits.
#ifndef HWY_DISABLED_TARGETS
#define HWY_DISABLED_TARGETS                                              \
  (HWY_SSE2 | HWY_SSSE3 | HWY_SSE4 | HWY_NEON | HWY_NEON_BF16 | HWY_SVE | \
   HWY_SVE_256)
#endif  // HWY_DISABLED_TARGETS

// clang-format off
#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "hwy/contrib/btree/btree_set64_test.cc"  // NOLINT
// clang-format on

#include "hwy/foreach_target.h"  // IWYU pragma: keep
#include "hwy/highway.h"
// After highway.h
#include "hwy/contrib/btree/btree_set.h"
#include "hwy/contrib/btree/btree_test_util-inl.h"
#include "hwy/tests/hwy_gtest.h"
#include "hwy/tests/test_util-inl.h"

HWY_BEFORE_NAMESPACE();
namespace hwy {
namespace HWY_NAMESPACE {
namespace {

enum class ScopedSignedEnum64 : int64_t {};
enum class ScopedUnsignedEnum64 : uint64_t {};

#if (HWY_TARGET == HWY_SCALAR || HWY_TARGET == HWY_EMU128) && !HWY_IDE
HWY_NOINLINE void TestBTreeSetU64() {}
HWY_NOINLINE void TestBTreeSetI64() {}
HWY_NOINLINE void TestBTreeSetPtrAndEnum64() {}
HWY_NOINLINE void TestBTreeSetSignedBoundaries64() {}
#else

HWY_NOINLINE void TestBTreeSetU64() {
  fprintf(stderr, "Running Public API BTreeSet uint64_t tests...\n");
  RunFullTestSuite<hwy::BTreeSet<uint64_t>, std::set<uint64_t> >();
}

HWY_NOINLINE void TestBTreeSetI64() {
  fprintf(stderr, "Running Public API BTreeSet int64_t tests...\n");
  RunFullTestSuite<hwy::BTreeSet<int64_t>, std::set<int64_t> >();
}

HWY_NOINLINE void TestBTreeSetPtrAndEnum64() {
  fprintf(stderr,
          "Running Public API BTreeSet pointer and 64-bit enum tests...\n");
  RunFullTestSuite<hwy::BTreeSet<uint64_t*>, std::set<uint64_t*> >();
  RunFullTestSuite<hwy::BTreeSet<const uint32_t*>,
                   std::set<const uint32_t*> >();
  RunFullTestSuite<hwy::BTreeSet<void*>, std::set<void*> >();
  RunFullTestSuite<hwy::BTreeSet<ScopedSignedEnum64>,
                   std::set<ScopedSignedEnum64> >();
  RunFullTestSuite<hwy::BTreeSet<ScopedUnsignedEnum64>,
                   std::set<ScopedUnsignedEnum64> >();
}

template <typename SignedKeyT>
void VerifySignedSetBoundaries() {
  constexpr SignedKeyT kMin = std::numeric_limits<SignedKeyT>::min();
  constexpr SignedKeyT kMax = std::numeric_limits<SignedKeyT>::max();
  const SignedKeyT sorted_keys[] = {kMin, -1000, -1, 0, 1, 1000, kMax};
  constexpr size_t kNumKeys = sizeof(sorted_keys) / sizeof(sorted_keys[0]);

  auto set_sorted = hwy::BTreeSet<SignedKeyT>::Build(sorted_keys, kNumKeys);
  HWY_ASSERT_EQ(kNumKeys, set_sorted.size());

  const SignedKeyT unsorted_dups[] = {kMax, 0,    kMin, -1,    0,
                                      1,    kMin, 1000, -1000, kMax};
  auto set_unsorted = hwy::BTreeSet<SignedKeyT>::Build(
      unsorted_dups, sizeof(unsorted_dups) / sizeof(unsorted_dups[0]));
  HWY_ASSERT_EQ(kNumKeys, set_unsorted.size());

  // Exercise CopyConstruct and CopyAssign on signed storage-erased sets.
  hwy::BTreeSet<SignedKeyT> copied(set_sorted);
  hwy::BTreeSet<SignedKeyT> assigned;
  assigned = set_unsorted;

  for (const auto* s : {&set_sorted, &set_unsorted, &copied, &assigned}) {
    size_t idx = 0;
    for (SignedKeyT k : *s) {
      HWY_ASSERT_EQ(sorted_keys[idx++], k);
    }
    HWY_ASSERT_EQ(kNumKeys, idx);

    // 11 queries = 8-way SIMD micro-batch + 3-element scalar tail.
    const SignedKeyT queries[11] = {kMin, -2000, -1000, -2,   -1,  0,
                                    1,    2,     1000,  2000, kMax};
    const bool expected_found[11] = {true, false, true, false, true, true,
                                     true, false, true, false, true};

    // Test both < 8 tail-only (count = 5) and >= 8 pipelined + tail (11).
    for (size_t count : {size_t{5}, size_t{11}}) {
      bool found[11] = {};
      s->ContainsBatch(queries, count, found);
      typename hwy::BTreeSet<SignedKeyT>::const_iterator find_it[11] = {};
      s->FindBatch(queries, count, find_it);
      typename hwy::BTreeSet<SignedKeyT>::const_iterator lb_it[11] = {};
      s->LowerBoundBatch(queries, count, lb_it);

      for (size_t i = 0; i < count; ++i) {
        HWY_ASSERT_EQ(expected_found[i], found[i]);
        HWY_ASSERT_EQ(expected_found[i], find_it[i] != s->end());
        if (expected_found[i]) {
          HWY_ASSERT_EQ(queries[i], *find_it[i]);
        }
        auto scalar_lb = s->lower_bound(queries[i]);
        HWY_ASSERT(lb_it[i] == scalar_lb);
      }
    }
  }
}

HWY_NOINLINE void TestBTreeSetSignedBoundaries64() {
  VerifySignedSetBoundaries<int64_t>();
}

#endif  // (HWY_TARGET == HWY_SCALAR || HWY_TARGET == HWY_EMU128) && !HWY_IDE

}  // namespace
// NOLINTNEXTLINE(google-readability-namespace-comments)
}  // namespace HWY_NAMESPACE
}  // namespace hwy
HWY_AFTER_NAMESPACE();

#if HWY_ONCE
namespace hwy {
HWY_BEFORE_TEST(BTreeSet64PublicTest);
HWY_EXPORT_AND_TEST_P(BTreeSet64PublicTest, TestBTreeSetU64);
HWY_EXPORT_AND_TEST_P(BTreeSet64PublicTest, TestBTreeSetI64);
HWY_EXPORT_AND_TEST_P(BTreeSet64PublicTest, TestBTreeSetPtrAndEnum64);
HWY_EXPORT_AND_TEST_P(BTreeSet64PublicTest, TestBTreeSetSignedBoundaries64);
HWY_AFTER_TEST();

#if defined(GTEST_HAS_DEATH_TEST) && (HWY_TARGETS != HWY_SCALAR)

TEST(BTreeSet64DeathTest, EraseEndAndOutOfRangeSlot) {
  using Set = hwy::BTreeSet<uint64_t>;
  Set s;
  s.insert(10);
  s.insert(20);
  s.insert(30);

  ASSERT_DEATH(s.erase(s.end()), "iterator is not dereferenceable");

  auto first = s.begin();
  auto oob = hwy::detail::BTreeIteratorAccess::MakeConstIterator(
      s, first.leaf(), first.leaf()->NumKeys());
  ASSERT_DEATH(s.erase(oob), "iterator is not dereferenceable");
  ASSERT_DEATH(s.insert(oob, 99), "iterator slot out of range");

#if HWY_IS_DEBUG_BUILD
  ASSERT_DEATH((void)*s.end(), "dereference an invalid or end");
  ASSERT_DEATH((void)s.end().operator->(), "dereference an invalid or end");
  ASSERT_DEATH((void)*oob, "dereference an invalid or end");
#endif  // HWY_IS_DEBUG_BUILD

  Set empty_set;
#if HWY_BTREE_CHECK_ITERATORS
  ASSERT_DEATH(empty_set.insert(first, 1),
               "different or default-constructed BTree");
#else
  ASSERT_DEATH(empty_set.insert(first, 1), "non-end iterator on empty tree");
#endif

  auto stale_tail = s.find(30);
  s.erase(30);
#if HWY_BTREE_CHECK_ITERATORS
  ASSERT_DEATH(s.erase(stale_tail), "invalidated by a previous mutation");
  ASSERT_DEATH(s.insert(stale_tail, 25), "invalidated by a previous mutation");
#else
  ASSERT_DEATH(s.erase(stale_tail), "iterator is not dereferenceable");
  ASSERT_DEATH(s.insert(stale_tail, 25), "iterator slot out of range");
#endif

  auto stale_before_clear = s.begin();
  s.clear();
#if HWY_BTREE_CHECK_ITERATORS
  ASSERT_DEATH(s.insert(stale_before_clear, 5),
               "invalidated by a previous mutation");
#else
  ASSERT_DEATH(s.insert(stale_before_clear, 5),
               "non-end iterator on empty tree");
#endif
}

#if HWY_BTREE_CHECK_ITERATORS
TEST(BTreeSet64DeathTest, SanitizerGenerationAndOwnerChecks) {
  using Set = hwy::BTreeSet<uint64_t>;
  Set a;
  a.insert(10);
  a.insert(20);
  a.insert(30);

  Set::const_iterator def1;
  Set::const_iterator def2;
  HWY_ASSERT(def1 == def2);

  auto live_it = a.find(20);
  auto rev_it = a.rbegin();
  HWY_ASSERT(!a.insert(20).second);
  HWY_ASSERT_EQ(size_t{0}, a.erase(999));
  HWY_ASSERT_EQ(uint64_t{20}, *live_it);
  HWY_ASSERT_EQ(uint64_t{30}, *rev_it);

  a.insert(5);
  ASSERT_DEATH((void)*live_it, "invalidated BTree iterator");
  ASSERT_DEATH((void)live_it.operator->(), "invalidated BTree iterator");
  ASSERT_DEATH(++live_it, "invalidated BTree iterator");
  ASSERT_DEATH(--live_it, "invalidated BTree iterator");
  ASSERT_DEATH((void)(live_it == a.end()), "invalidated BTree iterator");
  ASSERT_DEATH((void)*rev_it, "invalidated BTree iterator");
  ASSERT_DEATH((void)rev_it.operator->(), "invalidated BTree iterator");
  ASSERT_DEATH(a.erase(live_it), "invalidated by a previous mutation");
  ASSERT_DEATH(a.insert(live_it, 25), "invalidated by a previous mutation");

  // Batch lookup iterators (both 8-way SIMD loop and scalar tail, including
  // hits, misses, and next-leaf rollover in LowerBoundBatch).
  Set big;
  for (uint64_t i = 0; i < 300; ++i) {
    big.insert(i * 10);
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
      2990, 20, 25};
  Set::const_iterator find_out[kBatchCount];
  Set::const_iterator lb_out[kBatchCount];
  big.FindBatch(queries, kBatchCount, find_out);
  big.LowerBoundBatch(queries, kBatchCount, lb_out);

  for (size_t i = 0; i < kBatchCount; ++i) {
    HWY_ASSERT(find_out[i] == big.find(queries[i]));
    HWY_ASSERT(lb_out[i] == big.lower_bound(queries[i]));
  }
  HWY_ASSERT(find_out[0] != big.end());
  HWY_ASSERT_EQ(uint64_t{0}, *find_out[0]);
  HWY_ASSERT(find_out[2] == big.end());
  HWY_ASSERT(find_out[3] == big.end());
  HWY_ASSERT(lb_out[2] != big.end());
  HWY_ASSERT_EQ(leaf1_min, *lb_out[2]);
  HWY_ASSERT(lb_out[3] == big.end());

  big.insert(1);
  ASSERT_DEATH((void)*find_out[0], "invalidated BTree iterator");
  ASSERT_DEATH((void)(find_out[3] == big.end()), "invalidated BTree iterator");
  ASSERT_DEATH((void)*find_out[8], "invalidated BTree iterator");
  ASSERT_DEATH((void)*lb_out[0], "invalidated BTree iterator");
  ASSERT_DEATH((void)*lb_out[2], "invalidated BTree iterator");
  ASSERT_DEATH((void)(lb_out[3] == big.end()), "invalidated BTree iterator");
  ASSERT_DEATH((void)*lb_out[8], "invalidated BTree iterator");

  Set b;
  b.insert(10);
  b.insert(20);
  b.insert(30);
  Set empty_set;
  ASSERT_DEATH(a.erase(b.find(20)), "different or default-constructed BTree");
  ASSERT_DEATH(a.insert(b.find(20), 15),
               "different or default-constructed BTree");
  ASSERT_DEATH(empty_set.insert(b.find(20), 15),
               "different or default-constructed BTree");
  ASSERT_DEATH((void)(a.begin() == b.begin()),
               "different or default-constructed BTree");

  ASSERT_DEATH((void)(def1 == a.end()),
               "different or default-constructed BTree");
  ASSERT_DEATH(a.erase(def1), "different or default-constructed BTree");
  ASSERT_DEATH(a.insert(def1, 1), "different or default-constructed BTree");

  auto swap_it_a = a.begin();
  auto swap_it_b = b.begin();
  a.swap(b);
  ASSERT_DEATH((void)*swap_it_a, "invalidated BTree iterator");
  ASSERT_DEATH((void)*swap_it_b, "invalidated BTree iterator");

  auto copy_dst_it = a.begin();
  auto copy_src_it = b.begin();
  a = b;
  ASSERT_DEATH((void)*copy_dst_it, "invalidated BTree iterator");
  HWY_ASSERT_EQ(uint64_t{5}, *copy_src_it);

  auto clear_it = a.begin();
  a.clear();
  ASSERT_DEATH((void)(clear_it == a.end()), "invalidated BTree iterator");

  a.insert(40);
  auto move_dst_it = a.begin();
  auto move_src_it = b.begin();
  a = std::move(b);
  ASSERT_DEATH((void)*move_dst_it, "invalidated BTree iterator");
  ASSERT_DEATH((void)*move_src_it, "invalidated BTree iterator");

  auto move_ctor_it = a.begin();
  Set moved = std::move(a);
  (void)moved;
  ASSERT_DEATH((void)*move_ctor_it, "invalidated BTree iterator");
}
#endif  // HWY_BTREE_CHECK_ITERATORS

#endif  // defined(GTEST_HAS_DEATH_TEST) && (HWY_TARGETS != HWY_SCALAR)

}  // namespace hwy
HWY_TEST_MAIN();
#endif  // HWY_ONCE
