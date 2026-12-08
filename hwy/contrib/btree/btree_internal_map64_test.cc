// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0
// SPDX-License-Identifier: BSD-3-Clause
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     https://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include <stdint.h>
#include <stdio.h>

#include <map>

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
#define HWY_TARGET_INCLUDE "hwy/contrib/btree/btree_internal_map64_test.cc"  // NOLINT
// clang-format on
#include "hwy/foreach_target.h"  // IWYU pragma: keep
#include "hwy/highway.h"
// After highway.h
#include "hwy/contrib/btree/btree-inl.h"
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
HWY_NOINLINE void TestMapAdapterMove64() {}
HWY_NOINLINE void TestBTreeMapU64U64() {}
HWY_NOINLINE void TestBTreeMapU64F64() {}
HWY_NOINLINE void TestBTreeMapI64F64() {}
HWY_NOINLINE void TestBTreeMapPtrAndEnum64() {}
#if defined(GTEST_HAS_DEATH_TEST) && (HWY_TARGETS != HWY_SCALAR)
HWY_NOINLINE void TestBTreeDirectIteratorDeath64() {}
#endif
#else
#if defined(GTEST_HAS_DEATH_TEST) && (HWY_TARGETS != HWY_SCALAR)
HWY_NOINLINE void TestBTreeDirectIteratorDeath64() {
  using DirectMap = BTreeMap<uint64_t, uint64_t>;
  DirectMap a;
  a.insert(10, 100);
  a.insert(20, 200);
  a.insert(30, 300);

  ASSERT_DEATH(a.erase(a.end()), "iterator is not dereferenceable");

  auto first = a.begin();
  auto oob = detail::BTreeIteratorAccess::MakeConstIterator(
      a, first.leaf(), first.leaf()->NumKeys());
  ASSERT_DEATH(a.erase(oob), "iterator is not dereferenceable");
  ASSERT_DEATH(a.insert(oob, 99, 990), "iterator slot out of range");

  // Non-end() hint on an empty tree is rejected even without sanitizer checks.
  DirectMap empty_map;
#if HWY_BTREE_CHECK_ITERATORS
  ASSERT_DEATH(empty_map.insert(first, 1, 10),
               "different or default-constructed BTree");
#else
  ASSERT_DEATH(empty_map.insert(first, 1, 10),
               "non-end iterator on empty tree");
#endif

#if HWY_IS_DEBUG_BUILD
  ASSERT_DEATH((void)*a.end(), "dereference an invalid or end");
  ASSERT_DEATH((void)a.end().operator->(), "dereference an invalid or end");
  ASSERT_DEATH((void)a.cend().operator->(), "dereference an invalid or end");
  ASSERT_DEATH((void)*oob, "dereference an invalid or end");

  BTreeSet<uint64_t> s;
  s.insert(10);
  ASSERT_DEATH((void)*s.end(), "dereference an invalid or end");
  ASSERT_DEATH((void)s.end().operator->(), "dereference an invalid or end");
  ASSERT_DEATH((void)s.cend().operator->(), "dereference an invalid or end");
#endif  // HWY_IS_DEBUG_BUILD

#if HWY_BTREE_CHECK_ITERATORS
  auto live_it = a.find(20);
  a.insert(5, 50);
  ASSERT_DEATH((void)*live_it, "invalidated BTree iterator");
  ASSERT_DEATH((void)live_it->first, "invalidated BTree iterator");
  ASSERT_DEATH(a.erase(live_it), "invalidated by a previous mutation");
  ASSERT_DEATH(a.insert(live_it, 25, 250),
               "invalidated by a previous mutation");

  DirectMap b;
  b.insert(10, 100);
  b.insert(20, 200);
  b.insert(30, 300);
  ASSERT_DEATH(a.erase(b.find(20)), "different or default-constructed BTree");
  ASSERT_DEATH(a.insert(b.find(20), 15, 150),
               "different or default-constructed BTree");
#endif  // HWY_BTREE_CHECK_ITERATORS
}
#endif  // defined(GTEST_HAS_DEATH_TEST) && (HWY_TARGETS != HWY_SCALAR)

HWY_NOINLINE void TestMapAdapterMove64() {
  fprintf(stderr, "Running BTreeMap 64-bit adapter move semantics tests...\n");
  DoAdapterMoveTest<BTreeMap<uint64_t, double> >();
  DoAdapterMoveTest<BTreeMap<const uint64_t*, uint64_t> >();
}

HWY_NOINLINE void TestBTreeMapU64U64() {
  fprintf(stderr, "Running BTreeMap uint64_t -> uint64_t tests...\n");
  RunFullTestSuite<BTreeMap<uint64_t, uint64_t>,
                   std::map<uint64_t, uint64_t> >();

  // Regression test for self-referential inserts aliasing a shifted leaf slot.
  BTreeMap<uint64_t, uint64_t> m;
  m.insert(10, 100);
  m.insert(20, 200);
  m.insert(30, 300);
  HWY_ASSERT_EQ(uint8_t{kMode8Bit}, m.state()->first_leaf_->BitMode());
  m.insert(5, m.at(20));   // new_key < base_key
  m.insert(15, m.at(30));  // new_key >= base_key, aliased slot > target slot
  m.insert(m.find(15), 12, m.at(30));
  m.insert_or_assign(13, m.at(30));
  HWY_ASSERT_EQ(uint64_t{200}, m.at(5));
  HWY_ASSERT_EQ(uint64_t{300}, m.at(12));
  HWY_ASSERT_EQ(uint64_t{300}, m.at(13));
  HWY_ASSERT_EQ(uint64_t{300}, m.at(15));

  BTreeMap<uint64_t, uint64_t> m_raw;
  const uint64_t kFarKey = uint64_t{1} << 40;
  m_raw.insert(100, 1000);
  m_raw.insert(200, 2000);
  m_raw.insert(kFarKey, 3000);
  HWY_ASSERT_EQ(uint8_t{kModeRaw64}, m_raw.state()->first_leaf_->BitMode());
  m_raw.insert(50, m_raw.at(kFarKey));
  m_raw.insert(150, m_raw.at(kFarKey));
  HWY_ASSERT_EQ(uint64_t{3000}, m_raw.at(50));
  HWY_ASSERT_EQ(uint64_t{3000}, m_raw.at(150));
}

HWY_NOINLINE void TestBTreeMapU64F64() {
  fprintf(stderr, "Running BTreeMap uint64_t -> double tests...\n");
  RunFullTestSuite<BTreeMap<uint64_t, double>, std::map<uint64_t, double> >();
}

HWY_NOINLINE void TestBTreeMapI64F64() {
  fprintf(stderr, "Running BTreeMap int64_t -> double tests...\n");
  RunFullTestSuite<BTreeMap<int64_t, double>, std::map<int64_t, double> >();
}

HWY_NOINLINE void TestBTreeMapPtrAndEnum64() {
  fprintf(stderr, "Running BTreeMap pointer and 64-bit enum key tests...\n");
  RunFullTestSuite<BTreeMap<uint64_t*, uint64_t>,
                   std::map<uint64_t*, uint64_t> >();
  RunFullTestSuite<BTreeMap<const uint32_t*, double>,
                   std::map<const uint32_t*, double> >();
  RunFullTestSuite<BTreeMap<void*, uint32_t>, std::map<void*, uint32_t> >();
  RunFullTestSuite<BTreeMap<ScopedSignedEnum64, double>,
                   std::map<ScopedSignedEnum64, double> >();
  RunFullTestSuite<BTreeMap<ScopedUnsignedEnum64, uint64_t>,
                   std::map<ScopedUnsignedEnum64, uint64_t> >();
}

#endif  // (HWY_TARGET == HWY_SCALAR || HWY_TARGET == HWY_EMU128) && !HWY_IDE

}  // namespace
}  // namespace HWY_NAMESPACE
}  // namespace hwy
HWY_AFTER_NAMESPACE();

#if HWY_ONCE

namespace hwy {
HWY_BEFORE_TEST(BTreeInternalMap64Test);
HWY_EXPORT_AND_TEST_P(BTreeInternalMap64Test, TestMapAdapterMove64);
HWY_EXPORT_AND_TEST_P(BTreeInternalMap64Test, TestBTreeMapU64U64);
HWY_EXPORT_AND_TEST_P(BTreeInternalMap64Test, TestBTreeMapU64F64);
HWY_EXPORT_AND_TEST_P(BTreeInternalMap64Test, TestBTreeMapI64F64);
HWY_EXPORT_AND_TEST_P(BTreeInternalMap64Test, TestBTreeMapPtrAndEnum64);
HWY_AFTER_TEST();

#if defined(GTEST_HAS_DEATH_TEST) && (HWY_TARGETS != HWY_SCALAR)
HWY_EXPORT(TestBTreeDirectIteratorDeath64);
TEST(BTreeInternalMap64DeathTest, DirectIteratorChecks) {
  HWY_DYNAMIC_DISPATCH(TestBTreeDirectIteratorDeath64)();
}
#endif  // defined(GTEST_HAS_DEATH_TEST) && (HWY_TARGETS != HWY_SCALAR)
}  // namespace hwy
HWY_TEST_MAIN();

#endif  // HWY_ONCE
