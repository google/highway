// Copyright 2020 Google LLC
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

#include "hwy/aligned_allocator.h"

#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>  // malloc

#include <array>
#include <initializer_list>
#include <random>
#include <set>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "hwy/base.h"
#include "hwy/per_target.h"
#include "hwy/tests/hwy_gtest.h"
#include "hwy/tests/test_util-inl.h"  // HWY_ASSERT_EQ

#if HWY_CXX_LANG >= 201703L
#if defined(__has_include)
#if __has_include(<string_view>)
#include <string_view>
#if defined(__cpp_lib_string_view)
#define HWY_ALIGNED_ALLOCATOR_TEST_HAVE_STRING_VIEW 1
#endif
#endif
#endif
#endif

#if HWY_CXX_LANG >= 202002L
#if defined(__has_include)
#if __has_include(<span>)
#include <span>  // NOLINT(build/c++20)
#if defined(__cpp_lib_span)
#define HWY_ALIGNED_ALLOCATOR_TEST_HAVE_SPAN 1
#endif
#endif
#endif
#endif

namespace {

// Sample object that keeps track on an external counter of how many times was
// the explicit constructor and destructor called.
template <size_t N>
class SampleObject {
 public:
  SampleObject() { data_[0] = 'a'; }
  explicit SampleObject(int* counter) : counter_(counter) {
    if (counter) (*counter)++;
    data_[0] = 'b';
  }

  ~SampleObject() {
    if (counter_) (*counter_)--;
  }

  static_assert(N > sizeof(int*), "SampleObject size too small.");
  int* counter_ = nullptr;
  char data_[N - sizeof(int*)];
};

class FakeAllocator {
 public:
  // static `AllocPtr` and FreePtr member to be used with the aligned
  // allocator. These functions calls the private non-static members.
  static void* StaticAlloc(void* opaque, size_t bytes) {
    return reinterpret_cast<FakeAllocator*>(opaque)->Alloc(bytes);
  }
  static void StaticFree(void* opaque, void* memory) {
    return reinterpret_cast<FakeAllocator*>(opaque)->Free(memory);
  }

  // Returns the number of pending allocations to be freed.
  size_t PendingAllocs() { return allocs_.size(); }

 private:
  void* Alloc(size_t bytes) {
    void* ret = malloc(bytes);
    allocs_.insert(ret);
    return ret;
  }
  void Free(void* memory) {
    if (!memory) return;
    HWY_ASSERT(allocs_.end() != allocs_.find(memory));
    allocs_.erase(memory);
    free(memory);
  }

  std::set<void*> allocs_;
};

}  // namespace

namespace hwy {
namespace {

#if !HWY_TEST_STANDALONE
class AlignedAllocatorTest : public testing::Test {};
#endif

TEST(AlignedAllocatorTest, TestFreeNullptr) {
  // Calling free with a nullptr is always ok.
  FreeAlignedBytes(/*aligned_pointer=*/nullptr, /*free_ptr=*/nullptr,
                   /*opaque_ptr=*/nullptr);
}

TEST(AlignedAllocatorTest, TestLog2) {
  HWY_ASSERT_EQ(0u, detail::ShiftCount(1));
  HWY_ASSERT_EQ(1u, detail::ShiftCount(2));
  HWY_ASSERT_EQ(3u, detail::ShiftCount(8));
}

// Allocator returns null when it detects overflow of items * sizeof(T).
TEST(AlignedAllocatorTest, TestOverflow) {
  constexpr size_t max = ~size_t(0);
  constexpr size_t msb = (max >> 1) + 1;
  using Size5 = std::array<uint8_t, 5>;
  using Size10 = std::array<uint8_t, 10>;
  HWY_ASSERT(nullptr ==
             detail::AllocateAlignedItems<uint32_t>(max / 2, nullptr, nullptr));
  HWY_ASSERT(nullptr ==
             detail::AllocateAlignedItems<uint32_t>(max / 3, nullptr, nullptr));
  HWY_ASSERT(nullptr ==
             detail::AllocateAlignedItems<Size5>(max / 4, nullptr, nullptr));
  HWY_ASSERT(nullptr ==
             detail::AllocateAlignedItems<uint16_t>(msb, nullptr, nullptr));
  HWY_ASSERT(nullptr ==
             detail::AllocateAlignedItems<double>(msb + 1, nullptr, nullptr));
  HWY_ASSERT(nullptr ==
             detail::AllocateAlignedItems<Size10>(msb / 4, nullptr, nullptr));
}

TEST(AlignedAllocatorTest, TestAllocDefaultPointers) {
  const size_t kSize = 7777;
  void* ptr = AllocateAlignedBytes(kSize, /*alloc_ptr=*/nullptr,
                                   /*opaque_ptr=*/nullptr);
  HWY_ASSERT(ptr != nullptr);
  // Make sure the pointer is actually aligned.
  HWY_ASSERT_EQ(0U, reinterpret_cast<uintptr_t>(ptr) % HWY_ALIGNMENT);
  char* p = static_cast<char*>(ptr);
  size_t ret = 0;
  for (size_t i = 0; i < kSize; i++) {
    // Performs a computation using p[] to prevent it being optimized away.
    p[i] = static_cast<char>(i & 0x7F);
    if (i) ret += static_cast<size_t>(p[i] * p[i - 1]);
  }
  HWY_ASSERT(ret != size_t{0});
  FreeAlignedBytes(ptr, /*free_ptr=*/nullptr, /*opaque_ptr=*/nullptr);
}

TEST(AlignedAllocatorTest, TestEmptyAlignedUniquePtr) {
  AlignedUniquePtr<SampleObject<32>> ptr(nullptr, AlignedDeleter());
  AlignedUniquePtr<SampleObject<32>[]> arr(nullptr, AlignedDeleter());
}

TEST(AlignedAllocatorTest, TestEmptyAlignedPtr) {
  AlignedPtr<std::array<char, 32>> ptr;
  AlignedPtr<std::array<char, 32>> ptr_null(nullptr);
  HWY_ASSERT(!ptr);
  HWY_ASSERT(!ptr_null);
  HWY_ASSERT(ptr == nullptr);
  HWY_ASSERT(nullptr == ptr);
  HWY_ASSERT_EQ(0u, ptr.size());
  HWY_ASSERT_EQ(0u, ptr.size_bytes());
  HWY_ASSERT(ptr.empty());
  HWY_ASSERT(ptr.get() == nullptr);
  HWY_ASSERT(ptr.data() == nullptr);
}

TEST(AlignedAllocatorTest, TestCustomAlloc) {
  FakeAllocator fake_alloc;

  const size_t kSize = 7777;
  void* ptr =
      AllocateAlignedBytes(kSize, &FakeAllocator::StaticAlloc, &fake_alloc);
  HWY_ASSERT(ptr != nullptr);
  // We should have only requested one alloc from the allocator.
  HWY_ASSERT_EQ(1U, fake_alloc.PendingAllocs());
  // Make sure the pointer is actually aligned.
  HWY_ASSERT_EQ(0U, reinterpret_cast<uintptr_t>(ptr) % HWY_ALIGNMENT);
  FreeAlignedBytes(ptr, &FakeAllocator::StaticFree, &fake_alloc);
  HWY_ASSERT_EQ(0U, fake_alloc.PendingAllocs());
}

TEST(AlignedAllocatorTest, TestAllocateAlignedWithCustomAlloc) {
  FakeAllocator fake_alloc;
  const size_t kItems = 128;
  {
    AlignedPtr<uint32_t> ptr =
        AllocateAligned<uint32_t>(kItems, &FakeAllocator::StaticAlloc,
                                  &FakeAllocator::StaticFree, &fake_alloc);
    HWY_ASSERT(ptr != nullptr);
    HWY_ASSERT(&detail::FreeAlignedMemory == ptr.free_fn());
    HWY_ASSERT_EQ(kItems, ptr.size());
    HWY_ASSERT_EQ(kItems * sizeof(uint32_t), ptr.size_bytes());
    HWY_ASSERT_EQ(1U, fake_alloc.PendingAllocs());
    for (size_t i = 0; i < kItems; ++i) {
      ptr[i] = static_cast<uint32_t>(i);
    }
    Span<const uint32_t> s = ptr;
    HWY_ASSERT_EQ(kItems, s.size());
    HWY_ASSERT_EQ(42u, s[42]);

    // NOLINTNEXTLINE(bugprone-use-after-move)
    AlignedPtr<const uint32_t> cptr = std::move(ptr);
    HWY_ASSERT(ptr == nullptr);
    HWY_ASSERT_EQ(0u, ptr.size());
    HWY_ASSERT_EQ(kItems, cptr.size());
    HWY_ASSERT_EQ(42u, cptr[42]);
  }
  HWY_ASSERT_EQ(0U, fake_alloc.PendingAllocs());
}

TEST(AlignedAllocatorTest, TestAlignedPtrCustomDeleterAndLegacyConversion) {
  int free_calls = 0;
  uint32_t raw[4] = {10, 20, 30, 40};
  const FreePtr custom_free =
      +[](void* opaque, void* /*memory*/) { (*static_cast<int*>(opaque))++; };
  {
    AlignedPtr<const uint32_t> mapped(raw, 4, custom_free, &free_calls);
    HWY_ASSERT_EQ(4u, mapped.size());
    HWY_ASSERT_EQ(30u, mapped[2]);
    Span<const uint32_t> s = mapped.span();
    HWY_ASSERT_EQ(4u, s.size());
    HWY_ASSERT_EQ(10u, s[0]);
  }
  HWY_ASSERT_EQ(1, free_calls);

  // Legacy rvalue conversion to AlignedFreeUniquePtr<T[]>
  AlignedFreeUniquePtr<uint32_t[]> legacy = AllocateAligned<uint32_t>(16);
  HWY_ASSERT(legacy != nullptr);
  legacy[0] = 99;
  HWY_ASSERT_EQ(99u, legacy[0]);

  FakeAllocator fake_alloc;
  {
    AlignedFreeUniquePtr<uint32_t[]> legacy_custom =
        AllocateAligned<uint32_t>(8, &FakeAllocator::StaticAlloc,
                                  &FakeAllocator::StaticFree, &fake_alloc);
    HWY_ASSERT(legacy_custom != nullptr);
    HWY_ASSERT_EQ(1U, fake_alloc.PendingAllocs());
  }
  HWY_ASSERT_EQ(0U, fake_alloc.PendingAllocs());

  {
    AlignedPtr<uint32_t> non_owning(raw, 4, &AlignedFreer::DoNothing);
    HWY_ASSERT(raw == non_owning.get());
    HWY_ASSERT(&AlignedFreer::DoNothing == non_owning.free_fn());
  }

  AlignedFreeUniquePtr<uint32_t[]> legacy_non_owning =
      AlignedPtr<uint32_t>(raw, 4, &AlignedFreer::DoNothing);
  HWY_ASSERT(raw == legacy_non_owning.get());
}

TEST(AlignedAllocatorTest, TestMakeUniqueAlignedDefaultConstructor) {
  {
    auto ptr = MakeUniqueAligned<SampleObject<24>>();
    // Default constructor sets the data_[0] to 'a'.
    HWY_ASSERT_EQ('a', ptr->data_[0]);
    HWY_ASSERT(nullptr == ptr->counter_);
  }
}

TEST(AlignedAllocatorTest, TestMakeUniqueAligned) {
  int counter = 0;
  {
    // Creates the object, initializes it with the explicit constructor and
    // returns an unique_ptr to it.
    auto ptr = MakeUniqueAligned<SampleObject<24>>(&counter);
    HWY_ASSERT_EQ(1, counter);
    // Custom constructor sets the data_[0] to 'b'.
    HWY_ASSERT_EQ('b', ptr->data_[0]);
  }
  HWY_ASSERT_EQ(0, counter);
}

TEST(AlignedAllocatorTest, TestMakeUniqueAlignedArray) {
  int counter = 0;
  {
    // Creates the array of objects and initializes them with the explicit
    // constructor.
    auto arr = MakeUniqueAlignedArray<SampleObject<24>>(7, &counter);
    HWY_ASSERT_EQ(7, counter);
    for (size_t i = 0; i < 7; i++) {
      // Custom constructor sets the data_[0] to 'b'.
      HWY_ASSERT_EQ('b', arr[i].data_[0]);
    }
  }
  HWY_ASSERT_EQ(0, counter);
}

TEST(AlignedAllocatorTest, TestAllocSingleInt) {
  auto ptr = AllocateAligned<uint32_t>(1);
  HWY_ASSERT(ptr.get() != nullptr);
  HWY_ASSERT_EQ(1u, ptr.size());
  HWY_ASSERT_EQ(0U, reinterpret_cast<uintptr_t>(ptr.get()) % HWY_ALIGNMENT);
  // Force delete of the AlignedPtr now to check that it doesn't crash.
  ptr.reset(nullptr);
  HWY_ASSERT(nullptr == ptr.get());
  HWY_ASSERT_EQ(0u, ptr.size());
}

TEST(AlignedAllocatorTest, TestAllocMultipleInt) {
  const size_t kSize = 7777;
  auto ptr = AllocateAligned<uint32_t>(kSize);
  HWY_ASSERT(ptr.get() != nullptr);
  HWY_ASSERT_EQ(kSize, ptr.size());
  HWY_ASSERT_EQ(0U, reinterpret_cast<uintptr_t>(ptr.get()) % HWY_ALIGNMENT);
  HWY_ASSERT(&(ptr[0]) + 1 == &(ptr[1]));

  size_t ret = 0;
  for (size_t i = 0; i < kSize; i++) {
    // Performs a computation using ptr[] to prevent it being optimized away.
    ptr[i] = static_cast<uint32_t>(i);
    if (i) ret += static_cast<size_t>(ptr[i]) * ptr[i - 1];
  }
  HWY_ASSERT(ret != size_t{0});
}

TEST(AlignedAllocatorTest, TestMakeUniqueAlignedArrayWithCustomAlloc) {
  FakeAllocator fake_alloc;
  int counter = 0;
  {
    // Creates the array of objects and initializes them with the explicit
    // constructor.
    auto arr = MakeUniqueAlignedArrayWithAlloc<SampleObject<24>>(
        7, FakeAllocator::StaticAlloc, FakeAllocator::StaticFree, &fake_alloc,
        &counter);
    HWY_ASSERT(arr.get() != nullptr);
    // An array should still only call a single allocation.
    HWY_ASSERT_EQ(1u, fake_alloc.PendingAllocs());
    HWY_ASSERT_EQ(7, counter);
    for (size_t i = 0; i < 7; i++) {
      // Custom constructor sets the data_[0] to 'b'.
      HWY_ASSERT_EQ('b', arr[i].data_[0]);
    }
  }
  HWY_ASSERT_EQ(0, counter);
  HWY_ASSERT_EQ(0u, fake_alloc.PendingAllocs());
}

TEST(AlignedAllocatorTest, TestDefaultInit) {
  // The test is whether this compiles. Default-init is useful for output params
  // and per-thread storage.
  std::vector<AlignedUniquePtr<int[]>> ptrs;
  std::vector<AlignedPtr<double>> free_ptrs;
  ptrs.resize(128);
  free_ptrs.resize(128);
  // The following is to prevent elision of the pointers.
  std::mt19937 rng(129);  // Emscripten lacks random_device.
  std::uniform_int_distribution<size_t> dist(0, 127);
  ptrs[dist(rng)] = MakeUniqueAlignedArray<int>(123);
  free_ptrs[dist(rng)] = AllocateAligned<double>(456);
  // "Use" pointer without resorting to printf. 0 == 0. Can't shift by 64.
  const auto addr1 = reinterpret_cast<uintptr_t>(ptrs[dist(rng)].get());
  const auto addr2 = reinterpret_cast<uintptr_t>(free_ptrs[dist(rng)].get());
  constexpr size_t kBits = sizeof(uintptr_t) * 8;
  HWY_ASSERT_EQ((addr1 >> (kBits - 1)) >> (kBits - 1),
                (addr2 >> (kBits - 1)) >> (kBits - 1));
}

using std::array;
using std::vector;

template <typename T>
void CheckEqual(const T& t1, const T& t2) {
  HWY_ASSERT_EQ(t1.size(), t2.size());
  for (size_t i = 0; i < t1.size(); i++) {
    HWY_ASSERT_EQ(t1[i], t2[i]);
  }
}

template <typename T>
void CheckEqual(const AlignedNDArray<T, 1>& a, const vector<T>& v) {
  const array<size_t, 1> want_shape({v.size()});
  const array<size_t, 1> got_shape = a.shape();
  CheckEqual(got_shape, want_shape);

  Span<const T> a_span = a[{}];
  HWY_ASSERT_EQ(a_span.size(), v.size());
  for (size_t i = 0; i < a_span.size(); i++) {
    HWY_ASSERT_EQ(a_span[i], v[i]);
    HWY_ASSERT_EQ(*(a_span.data() + i), v[i]);
  }
}

template <typename T>
void CheckEqual(const AlignedNDArray<T, 2>& a, const vector<vector<T>>& v) {
  const array<size_t, 2> want_shape({v.size(), v[1].size()});
  for (const vector<T>& row : v) {
    HWY_ASSERT_EQ(row.size(), want_shape[1]);
  }
  const std::array<size_t, 2> got_shape = a.shape();
  CheckEqual(got_shape, want_shape);

  HWY_ASSERT_EQ(a.size(), want_shape[0] * want_shape[1]);

  for (size_t row_index = 0; row_index < v.size(); ++row_index) {
    vector<T> want_row = v[row_index];
    Span<const T> got_row = a[{row_index}];
    HWY_ASSERT_EQ(got_row.size(), want_row.size());
    for (size_t column_index = 0; column_index < got_row.size();
         column_index++) {
      HWY_ASSERT_EQ(a[{row_index}][column_index], want_row[column_index]);
      HWY_ASSERT_EQ(got_row[column_index], want_row[column_index]);
      HWY_ASSERT_EQ(*(a[{row_index}].data() + column_index),
                    want_row[column_index]);
    }
  }
}

TEST(AlignedAllocatorTest, TestAlignedNDArray) {
  AlignedNDArray<float, 1> a1({4});
  CheckEqual(a1, {0, 0, 0, 0});
  a1[{}][2] = 3.4f;
  CheckEqual(a1, {0, 0, 3.4f, 0});

  AlignedNDArray<float, 2> a2({2, 3});
  CheckEqual(a2, {{0, 0, 0}, {0, 0, 0}});
  a2[{1}][1] = 5.1f;
  a2[{0}] = {1.0f, 2.0f, 3.0f};
  a2[{1}] = {4.0f, 5.0f, 6.0f};
  CheckEqual(a2, {{1.0f, 2.0f, 3.0f}, {4.0f, 5.0f, 6.0f}});
}

// Tests that each innermost row in an AlignedNDArray is aligned to the max
// bytes available for SIMD operations on this architecture.
TEST(AlignedAllocatorTest, TestAlignedNDArrayAlignment) {
  AlignedNDArray<float, 4> a({3, 3, 3, 3});
  for (size_t d0 = 0; d0 < a.shape()[0]; d0++) {
    for (size_t d1 = 0; d1 < a.shape()[1]; d1++) {
      for (size_t d2 = 0; d2 < a.shape()[2]; d2++) {
        // Check that the address this innermost array starts at is an even
        // number of VectorBytes(), which is the max bytes available for SIMD
        // operations.
        HWY_ASSERT_EQ(
            reinterpret_cast<uintptr_t>(a[{d0, d1, d2}].data()) % VectorBytes(),
            0);
      }
    }
  }
}

TEST(AlignedAllocatorTest, TestSpanCopyAssignment) {
  AlignedNDArray<float, 2> a({2, 2});
  CheckEqual(a, {{0.0f, 0.0f}, {0.0f, 0.0f}});
  a[{0}] = {1.0f, 2.0f};
  a[{1}] = {3.0f, 4.0f};
  CheckEqual(a, {{1.0f, 2.0f}, {3.0f, 4.0f}});
}

TEST(AlignedAllocatorTest, TestAlignedNDArrayTruncate) {
  AlignedNDArray<size_t, 4> a({8, 8, 8, 8});
  const size_t last_axis_memory_shape = a.memory_shape()[3];
  const auto compute_value = [&](const std::array<size_t, 4>& index) {
    return index[0] * 8 * 8 * 8 + index[1] * 8 * 8 + index[2] * 8 * 8 +
           index[3];
  };
  for (size_t axis0 = 0; axis0 < a.shape()[0]; ++axis0) {
    for (size_t axis1 = 0; axis1 < a.shape()[1]; ++axis1) {
      for (size_t axis2 = 0; axis2 < a.shape()[2]; ++axis2) {
        for (size_t axis3 = 0; axis3 < a.shape()[3]; ++axis3) {
          a[{axis0, axis1, axis2}][axis3] =
              compute_value({axis0, axis1, axis2, axis3});
        }
      }
    }
  }
  const auto verify_values = [&](const AlignedNDArray<size_t, 4>& array) {
    for (size_t axis0 = 0; axis0 < array.shape()[0]; ++axis0) {
      for (size_t axis1 = 0; axis1 < array.shape()[1]; ++axis1) {
        for (size_t axis2 = 0; axis2 < array.shape()[2]; ++axis2) {
          for (size_t axis3 = 0; axis3 < array.shape()[3]; ++axis3) {
            HWY_ASSERT_EQ((array[{axis0, axis1, axis2}][axis3]),
                          (compute_value({axis0, axis1, axis2, axis3})));
          }
        }
      }
    }
  };
  a.truncate({7, 7, 7, 7});
  HWY_ASSERT_EQ(a.shape()[0], 7);
  HWY_ASSERT_EQ(a.shape()[1], 7);
  HWY_ASSERT_EQ(a.shape()[2], 7);
  HWY_ASSERT_EQ(a.shape()[3], 7);
  HWY_ASSERT_EQ(a.memory_shape()[0], 8);
  HWY_ASSERT_EQ(a.memory_shape()[1], 8);
  HWY_ASSERT_EQ(a.memory_shape()[2], 8);
  HWY_ASSERT_EQ(a.memory_shape()[3], last_axis_memory_shape);
  verify_values(a);
  a.truncate({6, 5, 4, 3});
  HWY_ASSERT_EQ(a.shape()[0], 6);
  HWY_ASSERT_EQ(a.shape()[1], 5);
  HWY_ASSERT_EQ(a.shape()[2], 4);
  HWY_ASSERT_EQ(a.shape()[3], 3);
  HWY_ASSERT_EQ(a.memory_shape()[0], 8);
  HWY_ASSERT_EQ(a.memory_shape()[1], 8);
  HWY_ASSERT_EQ(a.memory_shape()[2], 8);
  HWY_ASSERT_EQ(a.memory_shape()[3], last_axis_memory_shape);
  verify_values(a);
}

TEST(AlignedAllocatorTest, TestAlignedVector) {
  AlignedVector<int> vec{0, 1, 2, 3, 4};
  HWY_ASSERT_EQ(5, vec.size());
  HWY_ASSERT_EQ(0, vec[0]);
  HWY_ASSERT_EQ(2, vec.at(2));
  HWY_ASSERT_EQ(0, vec.front());
  HWY_ASSERT_EQ(4, vec.back());

  vec.pop_back();
  HWY_ASSERT_EQ(3, vec.back());
  HWY_ASSERT_EQ(4, vec.size());

  vec.push_back(4);
  vec.push_back(5);
  HWY_ASSERT_EQ(5, vec.back());
  HWY_ASSERT_EQ(6, vec.size());

  const size_t initialCapacity = vec.capacity();

  // Add elements to exceed initial capacity
  for (auto i = vec.size(); i < initialCapacity + 10; ++i) {
    vec.push_back(static_cast<int>(i));
  }

  // Check if the capacity increased and elements are intact
  HWY_ASSERT(vec.capacity() > initialCapacity);
  for (size_t i = 0; i < vec.size(); ++i) {
    HWY_ASSERT_EQ(i, vec[i]);
  }

  vec.clear();
  HWY_ASSERT(vec.empty());
}

TEST(AlignedAllocatorTest, TestSpanBasicAndConstructors) {
  // Default constructor
  Span<int> empty_span;
  HWY_ASSERT(empty_span.empty());
  HWY_ASSERT_EQ(empty_span.size(), 0);
  HWY_ASSERT_EQ(empty_span.size_bytes(), 0);
  HWY_ASSERT(empty_span.data() == nullptr);

  // Pointer and size constructor
  int raw[] = {10, 20, 30, 40, 50};
  Span<int> s1(raw, 5);
  HWY_ASSERT(!s1.empty());
  HWY_ASSERT_EQ(s1.size(), 5);
  HWY_ASSERT_EQ(s1.size_bytes(), 5 * sizeof(int));
  HWY_ASSERT_EQ(s1[0], 10);
  HWY_ASSERT_EQ(s1.front(), 10);
  HWY_ASSERT_EQ(s1.back(), 50);

  // Pointer pair constructor
  Span<int> s2(raw + 1, raw + 4);
  HWY_ASSERT_EQ(s2.size(), 3);
  HWY_ASSERT_EQ(s2.front(), 20);
  HWY_ASSERT_EQ(s2.back(), 40);

  // Fixed C-style array constructor
  Span<int> s3(raw);
  HWY_ASSERT_EQ(s3.size(), 5);
  HWY_ASSERT_EQ(s3[2], 30);

  const int const_raw[] = {1, 2, 3};
  Span<const int> s_const_arr(const_raw);
  HWY_ASSERT_EQ(s_const_arr.size(), 3);
  HWY_ASSERT_EQ(s_const_arr[1], 2);

  // Non-const array to Span<const T>
  Span<const int> s_const_from_mut(raw);
  HWY_ASSERT_EQ(s_const_from_mut.size(), 5);

  // Converting constructor Span<T> -> Span<const T>
  Span<const int> s_converted = s1;
  HWY_ASSERT_EQ(s_converted.size(), 5);
  HWY_ASSERT(s_converted.data() == s1.data());

  // std::vector constructor
  std::vector<int> vec = {100, 200, 300};
  Span<int> s_vec(vec);
  HWY_ASSERT_EQ(s_vec.size(), 3);
  HWY_ASSERT_EQ(s_vec[0], 100);

  const std::vector<int> const_vec = {400, 500};
  Span<const int> s_cvec(const_vec);
  HWY_ASSERT_EQ(s_cvec.size(), 2);
  HWY_ASSERT_EQ(s_cvec[1], 500);

  // std::array constructor
  std::array<int, 3> std_arr = {{7, 8, 9}};
  Span<int> s_std_arr(std_arr);
  HWY_ASSERT_EQ(s_std_arr.size(), 3);
  HWY_ASSERT_EQ(s_std_arr[0], 7);

  // Verify dangling pointer prevention via static_asserts
  static_assert(
      !std::is_constructible<Span<const int>, std::vector<int>>::value,
      "Rvalue std::vector must not construct Span");
  static_assert(!std::is_constructible<Span<const int>, std::string>::value,
                "Rvalue std::string must not construct Span");
  static_assert(!std::is_constructible<Span<const int>,
                                       std::initializer_list<int>>::value,
                "initializer_list must not construct Span");
  static_assert(
      std::is_constructible<Span<const int>, std::vector<int>&>::value,
      "Lvalue std::vector must construct Span");
  static_assert(
      std::is_constructible<Span<const int>, const std::vector<int>&>::value,
      "Const lvalue std::vector must construct Span");
  static_assert(std::is_constructible<Span<const int>, Span<int>>::value,
                "Rvalue Span must construct Span");
}

TEST(AlignedAllocatorTest, TestSpanConstIteration) {
  const int raw[] = {1, 2, 3, 4};
  const Span<const int> s(raw);

  int sum = 0;
  for (int x : s) {
    sum += x;
  }
  HWY_ASSERT_EQ(sum, 10);

  int sum_c = 0;
  for (auto it = s.cbegin(); it != s.cend(); ++it) {
    sum_c += *it;
  }
  HWY_ASSERT_EQ(sum_c, 10);

  // Verify that const Span<int>& can also be iterated over (shallow const)
  int mut_raw[] = {10, 20};
  const Span<int> mut_s(mut_raw);
  for (int& x : mut_s) {
    x += 1;
  }
  HWY_ASSERT_EQ(mut_raw[0], 11);
  HWY_ASSERT_EQ(mut_raw[1], 21);
}

TEST(AlignedAllocatorTest, TestSpanSubspanAndSlicing) {
  int raw[] = {0, 1, 2, 3, 4, 5, 6, 7};
  Span<int> s(raw);

  Span<int> sub1 = s.subspan(2, 4);
  HWY_ASSERT_EQ(sub1.size(), 4);
  HWY_ASSERT_EQ(sub1[0], 2);
  HWY_ASSERT_EQ(sub1.back(), 5);

  Span<int> sub_to_end = s.subspan(5);
  HWY_ASSERT_EQ(sub_to_end.size(), 3);
  HWY_ASSERT_EQ(sub_to_end[0], 5);
  HWY_ASSERT_EQ(sub_to_end.back(), 7);

  Span<int> head = s.first(3);
  HWY_ASSERT_EQ(head.size(), 3);
  HWY_ASSERT_EQ(head[0], 0);
  HWY_ASSERT_EQ(head.back(), 2);

  Span<int> tail = s.last(3);
  HWY_ASSERT_EQ(tail.size(), 3);
  HWY_ASSERT_EQ(tail[0], 5);
  HWY_ASSERT_EQ(tail.back(), 7);

  Span<int> mut_view = s;
  mut_view.remove_prefix(2);
  HWY_ASSERT_EQ(mut_view.size(), 6);
  HWY_ASSERT_EQ(mut_view.front(), 2);

  mut_view.remove_suffix(3);
  HWY_ASSERT_EQ(mut_view.size(), 3);
  HWY_ASSERT_EQ(mut_view.back(), 4);

  // Test zero-length subspan and boundary subspan
  Span<int> empty_s;
  Span<int> empty_sub = empty_s.subspan(0, 0);
  HWY_ASSERT(empty_sub.empty());
  HWY_ASSERT_EQ(empty_sub.size(), 0);
  HWY_ASSERT_EQ(empty_s.first(0).size(), 0);
  HWY_ASSERT_EQ(empty_s.last(0).size(), 0);

  Span<int> boundary_sub = s.subspan(s.size(), 0);
  HWY_ASSERT(boundary_sub.empty());
  HWY_ASSERT_EQ(boundary_sub.size(), 0);
  HWY_ASSERT_EQ(s.first(0).size(), 0);
  HWY_ASSERT_EQ(s.last(0).size(), 0);
}

TEST(AlignedAllocatorTest, TestSpanByteViews) {
  uint32_t values[] = {0x12345678, 0x9ABCDEF0};
  Span<uint32_t> s(values);

  HWY_ASSERT_EQ(s.size_bytes(), 2 * sizeof(uint32_t));

  Span<const uint8_t> byte_view = as_bytes(s);
  HWY_ASSERT_EQ(byte_view.size(), 8);
  HWY_ASSERT(byte_view.data() == reinterpret_cast<const uint8_t*>(values));

  Span<uint8_t> writable_byte_view = as_writable_bytes(s);
  HWY_ASSERT_EQ(writable_byte_view.size(), 8);
  writable_byte_view[0] = 0x55;
  HWY_ASSERT_EQ(reinterpret_cast<uint8_t*>(values)[0], 0x55);
}

struct TestConstView {
  const uint32_t* ptr;
  size_t len;
  const uint32_t* data() const { return ptr; }
  size_t size() const { return len; }
};

struct TestMutView {
  uint32_t* ptr;
  size_t len;
  uint32_t* data() const { return ptr; }
  size_t size() const { return len; }
};

struct TestOptInView {
  using absl_internal_is_view = std::true_type;
  uint32_t* ptr;
  size_t len;
  uint32_t* data() const { return ptr; }
  size_t size() const { return len; }
};

// Trivially-copyable inline-buffer PODs whose data() has identical const and
// non-const return types: must remain rejected as rvalues.
struct TestInlineBuf {
  uint8_t buf[16];
  const uint8_t* data() const { return buf; }
  size_t size() const { return sizeof(buf); }
};

struct TestMutInlineBuf {
  mutable uint8_t buf[16];
  uint8_t* data() const { return buf; }
  size_t size() const { return sizeof(buf); }
};

struct TestOptOutOwner {
  using absl_internal_is_view = std::false_type;
  uint8_t buf[16];
  const uint8_t* data() const { return buf; }
  size_t size() const { return sizeof(buf); }
};

struct TestVoidIsView {
  using absl_internal_is_view = void;
  uint8_t buf[16];
  const uint8_t* data() const { return buf; }
  size_t size() const { return sizeof(buf); }
};

struct TestVoidIsViewOwner {
  using absl_internal_is_view = void;
  uint8_t buf[16];
  uint8_t* data() { return buf; }
  const uint8_t* data() const { return buf; }
  size_t size() const { return sizeof(buf); }
};

struct TestConstPropOptInView {
  using absl_internal_is_view = std::true_type;
  uint32_t* ptr;
  size_t len;
  uint32_t* data() { return ptr; }
  const uint32_t* data() const { return ptr; }
  size_t size() const { return len; }
};

struct TestMutOnlyOptInView {
  using absl_internal_is_view = std::true_type;
  uint32_t* ptr;
  size_t len;
  uint32_t* data() { return ptr; }
  size_t size() const { return len; }
};

template <typename T, typename = void>
struct CanCallByteSpan : std::false_type {};
template <typename T>
struct CanCallByteSpan<T, detail::VoidT<decltype(ByteSpan(DeclVal<T>()))>>
    : std::true_type {};

template <typename T, typename = void>
struct CanCallWritableByteSpan : std::false_type {};
template <typename T>
struct CanCallWritableByteSpan<
    T, detail::VoidT<decltype(WritableByteSpan(DeclVal<T>()))>>
    : std::true_type {};

// Returning a Span/ByteSpan/WritableByteSpan from a by-value view parameter
// must not trigger dangling/return-stack-address warnings.
Span<const uint32_t> SpanFromConstView(TestConstView v) {
  return Span<const uint32_t>(v);
}
Span<const uint8_t> ByteSpanFromConstView(TestConstView v) {
  return ByteSpan(v);
}
Span<uint32_t> SpanFromMutView(TestMutView v) { return Span<uint32_t>(v); }
Span<uint8_t> WritableByteSpanFromMutView(TestMutView v) {
  return WritableByteSpan(v);
}
Span<uint32_t> SpanFromConstPropOptInView(TestConstPropOptInView v) {
  return Span<uint32_t>(v);
}
Span<uint8_t> WritableByteSpanFromConstPropOptInView(
    TestConstPropOptInView v) {
  return WritableByteSpan(v);
}
Span<uint32_t> SpanFromMutOnlyOptInView(TestMutOnlyOptInView v) {
  return Span<uint32_t>(v);
}
Span<uint8_t> WritableByteSpanFromMutOnlyOptInView(TestMutOnlyOptInView v) {
  return WritableByteSpan(v);
}
#if defined(HWY_ALIGNED_ALLOCATOR_TEST_HAVE_STRING_VIEW)
Span<const char> SpanFromStringView(std::string_view sv) {
  return Span<const char>(sv);
}
Span<const uint8_t> ByteSpanFromStringView(std::string_view sv) {
  return ByteSpan(sv);
}
#endif
#if defined(HWY_ALIGNED_ALLOCATOR_TEST_HAVE_SPAN)
Span<uint32_t> SpanFromStdSpan(std::span<uint32_t> sp) {
  return Span<uint32_t>(sp);
}
Span<uint8_t> WritableByteSpanFromStdSpan(std::span<uint32_t> sp) {
  return WritableByteSpan(sp);
}
#endif

TEST(AlignedAllocatorTest, TestSpanExternalViews) {
  static_assert(Span<int>::absl_internal_is_view::value, "");
  static_assert(detail::HasAbslIsViewT<Span<int>>::value, "");
  static_assert(!detail::IsView<std::vector<int>>(), "");
  static_assert(!detail::IsView<std::string>(), "");
  static_assert(!detail::IsView<std::array<int, 4>>(), "");
  static_assert(!detail::IsView<std::array<const int, 4>>(), "");
  static_assert(!detail::IsView<std::initializer_list<int>>(), "");
  static_assert(!detail::IsView<AlignedPtr<int>>(), "");
  static_assert(!detail::IsView<AlignedNDArray<int, 2>>(), "");
  static_assert(!detail::IsView<TestOptOutOwner>(), "");
  static_assert(!detail::IsKnownView<TestOptOutOwner>(), "");
  static_assert(detail::IsView<TestConstView>(), "");
  static_assert(!detail::IsKnownView<TestConstView>(), "");
  static_assert(detail::IsView<TestMutView>(), "");
  static_assert(!detail::IsKnownView<TestMutView>(), "");
  static_assert(detail::IsView<TestOptInView>(), "");
  static_assert(detail::IsKnownView<TestOptInView>(), "");
  static_assert(!detail::HasAbslIsViewT<TestVoidIsView>::present, "");
  static_assert(!detail::IsKnownView<TestVoidIsView>(), "");
  static_assert(!detail::HasAbslIsViewT<TestVoidIsViewOwner>::present, "");
  static_assert(!detail::IsView<TestVoidIsViewOwner>(), "");
  static_assert(!detail::IsKnownView<TestVoidIsViewOwner>(), "");
  static_assert(detail::IsView<TestConstPropOptInView>(), "");
  static_assert(detail::IsKnownView<TestConstPropOptInView>(), "");
  static_assert(detail::IsView<TestMutOnlyOptInView>(), "");
  static_assert(detail::IsKnownView<TestMutOnlyOptInView>(), "");

  // Heuristic matches and opt-out owners must stay rejected as rvalues.
  static_assert(
      !std::is_constructible<Span<const uint8_t>, TestInlineBuf>::value, "");
  static_assert(
      !std::is_constructible<Span<uint8_t>, TestMutInlineBuf>::value, "");
  static_assert(
      !std::is_constructible<Span<const uint8_t>, TestOptOutOwner>::value, "");
  static_assert(
      !std::is_constructible<Span<const uint8_t>, TestVoidIsView>::value, "");
  static_assert(
      !std::is_constructible<Span<const uint8_t>, TestVoidIsViewOwner>::value,
      "");
  static_assert(
      !std::is_constructible<Span<const uint32_t>, TestConstView>::value, "");
  static_assert(!std::is_constructible<Span<uint32_t>, TestMutView>::value, "");
  static_assert(!CanCallByteSpan<TestInlineBuf>::value, "");
  static_assert(!CanCallByteSpan<TestOptOutOwner>::value, "");
  static_assert(!CanCallByteSpan<TestVoidIsView>::value, "");
  static_assert(!CanCallByteSpan<TestConstView>::value, "");
  static_assert(!CanCallWritableByteSpan<TestMutInlineBuf>::value, "");
  static_assert(!CanCallWritableByteSpan<TestMutView>::value, "");

  // Explicitly opted-in views work as both lvalues and rvalues, including
  // mutable lvalues whose data() is const-propagating or non-const-only.
  static_assert(std::is_constructible<Span<uint32_t>, TestOptInView>::value,
                "");
  static_assert(CanCallByteSpan<TestOptInView>::value, "");
  static_assert(CanCallWritableByteSpan<TestOptInView>::value, "");
  static_assert(
      std::is_constructible<Span<uint32_t>, TestConstPropOptInView&>::value,
      "");
  static_assert(std::is_constructible<Span<const uint32_t>,
                                      TestConstPropOptInView&>::value,
                "");
  static_assert(std::is_constructible<Span<const uint32_t>,
                                      const TestConstPropOptInView&>::value,
                "");
  static_assert(!std::is_constructible<Span<uint32_t>,
                                       const TestConstPropOptInView&>::value,
                "");
  static_assert(CanCallWritableByteSpan<TestConstPropOptInView&>::value, "");
  static_assert(!CanCallWritableByteSpan<const TestConstPropOptInView&>::value,
                "");
  static_assert(
      std::is_constructible<Span<uint32_t>, TestMutOnlyOptInView&>::value, "");
  static_assert(
      std::is_constructible<Span<const uint32_t>, TestMutOnlyOptInView&>::value,
      "");
  static_assert(
      !std::is_constructible<Span<const uint32_t>,
                             const TestMutOnlyOptInView&>::value,
      "");
  static_assert(CanCallWritableByteSpan<TestMutOnlyOptInView&>::value, "");
  static_assert(!CanCallWritableByteSpan<const TestMutOnlyOptInView&>::value,
                "");

  uint32_t values[] = {10, 20};
  const Span<const uint32_t> cs = SpanFromConstView(TestConstView{values, 2});
  HWY_ASSERT_EQ(cs.size(), 2);
  HWY_ASSERT_EQ(cs[1], 20u);

  const Span<const uint8_t> cb =
      ByteSpanFromConstView(TestConstView{values, 2});
  HWY_ASSERT_EQ(cb.size(), 2 * sizeof(uint32_t));

  const Span<uint32_t> ms = SpanFromMutView(TestMutView{values, 2});
  ms[0] = 30;
  HWY_ASSERT_EQ(values[0], 30u);

  const Span<uint8_t> mb = WritableByteSpanFromMutView(TestMutView{values, 2});
  HWY_ASSERT_EQ(mb.size(), 2 * sizeof(uint32_t));
  mb[0] = 0x77;
  HWY_ASSERT_EQ(reinterpret_cast<uint8_t*>(values)[0], 0x77);

  const Span<uint32_t> opt_in_rval(TestOptInView{values, 2});
  HWY_ASSERT_EQ(opt_in_rval.size(), 2);
  HWY_ASSERT_EQ(ByteSpan(TestOptInView{values, 2}).size(),
                2 * sizeof(uint32_t));
  HWY_ASSERT_EQ(WritableByteSpan(TestOptInView{values, 2}).size(),
                2 * sizeof(uint32_t));

  const Span<uint32_t> cp_span =
      SpanFromConstPropOptInView(TestConstPropOptInView{values, 2});
  HWY_ASSERT_EQ(cp_span.size(), 2);
  cp_span[1] = 40;
  HWY_ASSERT_EQ(values[1], 40u);
  const Span<uint8_t> cp_wb =
      WritableByteSpanFromConstPropOptInView(TestConstPropOptInView{values, 2});
  HWY_ASSERT_EQ(cp_wb.size(), 2 * sizeof(uint32_t));
  const TestConstPropOptInView cp_const{values, 2};
  const Span<const uint32_t> cp_const_span(cp_const);
  HWY_ASSERT_EQ(cp_const_span.size(), 2);
  HWY_ASSERT_EQ(cp_const_span[1], 40u);

  const Span<uint32_t> mo_span =
      SpanFromMutOnlyOptInView(TestMutOnlyOptInView{values, 2});
  HWY_ASSERT_EQ(mo_span.size(), 2);
  mo_span[1] = 50;
  HWY_ASSERT_EQ(values[1], 50u);
  const Span<uint8_t> mo_wb =
      WritableByteSpanFromMutOnlyOptInView(TestMutOnlyOptInView{values, 2});
  HWY_ASSERT_EQ(mo_wb.size(), 2 * sizeof(uint32_t));

#if defined(HWY_ALIGNED_ALLOCATOR_TEST_HAVE_STRING_VIEW)
  static_assert(detail::IsView<std::string_view>(), "");
  static_assert(detail::IsKnownView<std::string_view>(), "");
  static_assert(
      std::is_constructible<Span<const char>, std::string_view>::value, "");
  static_assert(CanCallByteSpan<std::string_view>::value, "");
  const char kText[] = "abc";
  const Span<const char> sv_span = SpanFromStringView(std::string_view(kText));
  HWY_ASSERT_EQ(sv_span.size(), 3);
  HWY_ASSERT_EQ(sv_span[2], 'c');
  const Span<const uint8_t> sv_bytes =
      ByteSpanFromStringView(std::string_view(kText));
  HWY_ASSERT_EQ(sv_bytes.size(), 3);
  const Span<const char> sv_rval{std::string_view(kText)};
  HWY_ASSERT_EQ(sv_rval.size(), 3);
  HWY_ASSERT_EQ(ByteSpan(std::string_view(kText)).size(), 3);
#endif

#if defined(HWY_ALIGNED_ALLOCATOR_TEST_HAVE_SPAN)
  static_assert(detail::IsView<std::span<uint32_t>>(), "");
  static_assert(detail::IsKnownView<std::span<uint32_t>>(), "");
  static_assert(detail::IsKnownView<std::span<uint32_t, 2>>(), "");
  static_assert(
      std::is_constructible<Span<uint32_t>, std::span<uint32_t>>::value, "");
  static_assert(CanCallWritableByteSpan<std::span<uint32_t>>::value, "");
  const Span<uint32_t> std_sp = SpanFromStdSpan(std::span<uint32_t>(values, 2));
  HWY_ASSERT_EQ(std_sp.size(), 2);
  const Span<uint8_t> std_wb =
      WritableByteSpanFromStdSpan(std::span<uint32_t>(values, 2));
  HWY_ASSERT_EQ(std_wb.size(), 2 * sizeof(uint32_t));
  HWY_ASSERT_EQ(WritableByteSpan(std::span<uint32_t>(values, 2)).size(),
                2 * sizeof(uint32_t));
#endif
}

}  // namespace
}  // namespace hwy

HWY_TEST_MAIN();
