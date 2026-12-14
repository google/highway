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

#include <stdint.h>
#include <stdio.h>

#include <vector>
#include <cmath>
#include <algorithm>
#include <array>

// clang-format off
#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "hwy/contrib/algo/algo_bench.cc"
#include "hwy/foreach_target.h"  // IWYU pragma: keep

// After foreach_target
#include "hwy/contrib/algo/find-inl.h"
#include "hwy/contrib/algo/copy-inl.h"
#include "hwy/contrib/algo/is_sorted-inl.h"
#include "hwy/tests/test_util-inl.h"
#include "hwy/nanobenchmark.h"
#include "hwy/timer.h"
#include "hwy/stats.h"
// clang-format on

HWY_BEFORE_NAMESPACE();
namespace hwy {
namespace HWY_NAMESPACE {
namespace {
constexpr bool kPrintOnlySummary = true;

// disabled for faster CI runs
constexpr bool kBenchUnique = false;
constexpr bool kBenchAllUnique = false;
constexpr bool kBenchCopyIf = false;
constexpr bool kBenchMismatch = false;
constexpr bool kBenchRemoveIf = false;
constexpr bool kBenchIsSorted = false;

// in a single benchmark run, take the mean of inner_reps = min(kInnerRepsMax, max(kElemsPerInnerRep / size, 3))
// and such runs: kOuterReps
constexpr size_t kElemsPerInnerRep = 5000000;
constexpr size_t kInnerRepsMax = 1000;
constexpr size_t kOuterReps = 100;

// copied from sort
enum class BenchmarkModes {
  kDefault,
  k1M,
  k10K,
  kAllSmall,
  kSmallPow2,
  kSmallPow2Between,  // includes padding
  kPow4,
  kPow10
};
std::vector<size_t> SizesToBenchmark(BenchmarkModes mode) {
  std::vector<size_t> sizes;
  switch (mode) {
    case BenchmarkModes::kDefault:
      sizes.push_back(100);
      sizes.push_back(100 * 1000);
      break;
    case BenchmarkModes::k1M:
      sizes.push_back(1000 * 1000);
      break;
    case BenchmarkModes::k10K:
      sizes.push_back(10 * 1000);
      break;

    case BenchmarkModes::kAllSmall:
      sizes.reserve(128);
      for (size_t i = 1; i <= 128; ++i) {
        sizes.push_back(i);
      }
      break;
    case BenchmarkModes::kSmallPow2:
      for (size_t size = 2; size <= 128; size *= 2) {
        sizes.push_back(size);
      }
      break;
    case BenchmarkModes::kSmallPow2Between:
      for (size_t size = 2; size <= 128; size *= 2) {
        sizes.push_back(3 * size / 2);
      }
      break;
    case BenchmarkModes::kPow4:
      for (size_t size = 4; size <= 256 * 1024; size *= 4) {
        sizes.push_back(size);
      }
      break;
    case BenchmarkModes::kPow10:
      for (size_t size = 10; size <= 100 * 1000; size *= 10) {
        sizes.push_back(size);
      }
      break;
  }
  return sizes;
}
double SummarizeMeasurements(std::vector<double>& ns) {
  std::sort(ns.begin(), ns.end());
  double sum = 0;
  int count = 0;
  const size_t num = ns.size();
  for (size_t i = num / 4; i < num / 2; ++i) {
    sum += ns[i];
    count += 1;
  }
  return sum / count;
}

template <class Gen>
struct Ctx {
  Gen gen;
  RandomState rng;
  size_t size; // every algo function has a size field
};

struct BenchSummary {
  const char* name_ = nullptr;
  Stats stats;
  double l6_sum = 0;
  void Add(const char* name, double ns) {
    HWY_ASSERT(name_ == nullptr || name_ == name);
    name_ = name;
    stats.Notify(static_cast<float>(ns));
    l6_sum += std::pow(ns, 6);
  }
  double L6() const {
    const int64_t n = stats.Count();
    return n == 0 ? 0.0 : std::pow(l6_sum / static_cast<double>(n), 1.0 / 6);
  }
  void Print() const {
    printf("%s:\n", TargetName(DispatchedTarget()));
    printf("%-10s:    L6 norm (ns/elem): %f\n", name_, L6());
    printf("%-10s:    GeoMean (ns/elem): %f\n", name_, stats.GeometricMean());
  }
};

// A generator is a functor, all kParams variants are run. Its fields are:
// kName = the name in the output string
// PrintParam = the parameter output format
// kParams = the parameter list
// operator() = generates input. It receives Ctx, array of pointers and p - parameter

// A measured function is a functor. Its fields are:
// kBench8 = whether the function supports 8-bit values
// kName = the name in the output string
// kNumBuffers = number of buffers the function needs
// operator() = runs the function. Receives: Ctx and the array of pointers

// Benchmarks are run via BenchAllTypes(Func{}, Gen{}, size)

template <class T, class Func, class Gen>
void Bench(Func func, Gen gen, size_t size, BenchSummary& summary) {
  RandomState rng(static_cast<uint64_t>(Unpredictable1() * 42));

  const size_t inner_reps = HWY_MIN(kInnerRepsMax, HWY_MAX(kElemsPerInnerRep / size, size_t{3}));

  Ctx<Gen> ctx{gen, rng, size};

  const ScalableTag<T> d;
  const size_t N = Lanes(d);

  std::vector<std::array<AlignedPtr<T>, Func::kNumBuffers>> ptrs(inner_reps);
  std::vector<std::array<T*, Func::kNumBuffers>> aligned(inner_reps);

  for (size_t i = 0; i < inner_reps; ++i) {
    for (size_t j = 0; j < Func::kNumBuffers; ++j) {
      ptrs[i][j] = AllocateAligned<T>(size + N);
      aligned[i][j] = ptrs[i][j].get();
    }
  }
  for (size_t p : gen.kParams) {
    std::vector<double> ns;
    for (size_t rep = 0; rep < kOuterReps; ++rep) {
      for (size_t i = 0; i < inner_reps; ++i) ctx.gen(ctx, aligned[i], p);

      size_t total = 0;
      const Timestamp t0;

      for (size_t i = 0; i < inner_reps; ++i) {
        total += func(ctx, aligned[i]);
      }

      double res = SecondsSince(t0);
      PreventElision(total);
      ns.push_back(res * 1e9);
    }
    const double time = SummarizeMeasurements(ns) / static_cast<double>(inner_reps);
    if (!kPrintOnlySummary) {
      printf("%s: %9s: %12s", TargetName(DispatchedTarget()), func.kName, gen.kName);
      Gen::PrintParam(p);
      printf(":%4s %7zu", hwy::TypeName(T(), 1).c_str(), size);
      printf(" %10.1f ns, %10f GB/s\n", time, static_cast<double>(ctx.gen.ElemsProcessed(size, p)) * sizeof(T) / time);
    }
    summary.Add(func.kName, time / static_cast<double>(size));
  }
}

template <class Func, class Gen>
HWY_NOINLINE void BenchAllTypes(Func func, Gen gen, size_t size, BenchSummary& summary) {
  if constexpr (func.kBench8) {
    Bench<uint8_t>(func, gen, size, summary);
  }
  Bench<int16_t>(func, gen, size, summary);
  Bench<int32_t>(func, gen, size, summary);
  Bench<int64_t>(func, gen, size, summary);
}

// p = probability in % that two adjacent elements are equal
struct RandomRuns01 {
  static constexpr const char* kName = "random-runs";
  static void PrintParam(size_t p) {
    printf("%14zu%%", p);
  }
  static constexpr const size_t kParams[] = {0, 10, 20, 50, 80, 90, 100};
  template <class T, size_t kNumBuffers>
  void operator()(Ctx<RandomRuns01>& ctx, std::array<T*, kNumBuffers> buffers, size_t p) const {
    T prev = 0;

    for (size_t i = 0; i < ctx.size; ++i) {
      buffers[0][i] = static_cast<T>(prev = (ctx.rng() % 100 >= p) ? static_cast<T>(1 - prev) : prev);
    }
  }
  size_t ElemsProcessed(size_t n, size_t /*p*/) const {
    return n;
  }
};
// p = period with which blocks of 1 and 0 alternate
struct FixedRuns01 {
  static constexpr const char* kName = "fixed-runs";
  static void PrintParam(size_t p) {
    printf("   period =%4zu", p); // at all padding = 15, same as RandomRuns01
  }
  static constexpr const size_t kParams[] = {1, 31, 63, 127, 255, 511};
  template <class T, size_t kNumBuffers>
  void operator()(Ctx<FixedRuns01>& ctx, std::array<T*, kNumBuffers> buffers, size_t p) const {
    T prev = 0;

    for (size_t i = 0; i < ctx.size; ++i) {
      if (i % p == p - 1) prev = static_cast<T>(1 - prev);
      buffers[0][i] = prev;
    }
  }
  size_t ElemsProcessed(size_t n, size_t /*p*/) const {
    return n;
  }
};

// the first p% of the array alternates 1 and 0, and then the same element
struct AltPrefixThenConstTail {
  static void PrintParam(size_t p) {
    printf("%14zu%%", p);
  }

  static constexpr const char* kName = "alt-prefix";
  static constexpr size_t kParams[] = {25, 50, 75, 100};
  template <class T, size_t kNumBuffers>
  void operator()(Ctx<AltPrefixThenConstTail>& ctx, std::array<T*, kNumBuffers> buffers, size_t p) const {
    size_t idx = ctx.size * p / 100;
    T prev = 0;
    for (size_t i = 0; i < ctx.size; ++i) {
      prev = (i < idx) ? static_cast<T>(1 - prev) : prev;
      buffers[0][i] = prev;
    }
  }
  size_t ElemsProcessed(size_t n, size_t p) const {
    return n * p / 100;
  }
};

// p = density of ones, percentage of elements passing the predicate
struct RandomDensity01 {
  static constexpr const char* kName = "random-density";
  static void PrintParam(size_t p) {
    printf("%12zu%%", p);
  }
  static constexpr const size_t kParams[] = {0, 10, 20, 50, 80, 90, 100};
  template <class T, size_t kNumBuffers>
  void operator()(Ctx<RandomDensity01>& ctx, std::array<T*, kNumBuffers> buffers, size_t p) const {
    for (size_t i = 0; i < ctx.size; ++i) {
      buffers[0][i] = static_cast<T>(ctx.rng() % 100 < p);
    }
  }
  size_t ElemsProcessed(size_t n, size_t p) const {
    return n + n * p / 100;
  }
};

struct BenchUnique {
  static constexpr bool kBench8 = true;
  static constexpr const char* kName = "unique";
  static constexpr const size_t kNumBuffers = 1;
  template <class Gen, class T>
  size_t operator()(Ctx<Gen>& ctx, std::array<T*, kNumBuffers>& buffers) const {
    const ScalableTag<T> d;
    return Unique(d, buffers[0], ctx.size);
  }
};

struct BenchAllUnique {
  static constexpr bool kBench8 = true;
  static constexpr const char* kName = "AllUnique";
  static constexpr const size_t kNumBuffers = 1;

  template <class Gen, class T>
  size_t operator()(Ctx<Gen>& ctx, std::array<T*, kNumBuffers>& buffers) const {
    const ScalableTag<T> d;
    return AllUnique(d, buffers[0], ctx.size);
  }
};

struct BenchCopyIf {
  static constexpr bool kBench8 = false;
  static constexpr const char* kName = "CopyIf";
  static constexpr const size_t kNumBuffers = 2;

  template <class Gen, class T>
  size_t operator()(Ctx<Gen>& ctx, std::array<T*, kNumBuffers>& buffers) const {
    const ScalableTag<T> d;
    const auto is_one = [](const auto d2, const auto v) HWY_ATTR {
      return Eq(v, Set(d2, T{1}));
    };
    return static_cast<size_t>(CopyIf(d, buffers[0], ctx.size, buffers[1], is_one) - buffers[1]);
  }
};

// Fills both spans identically so Mismatch must scan the whole length.
struct IdenticalSpans {
  static constexpr const char* kName = "identical";
  static void PrintParam(size_t p) { printf("%14zu", p); }
  static constexpr const size_t kParams[] = {0};
  template <class T, size_t kNumBuffers>
  void operator()(Ctx<IdenticalSpans>& ctx, std::array<T*, kNumBuffers> buffers,
                  size_t /*p*/) const {
    for (size_t i = 0; i < ctx.size; ++i) {
      const T v = static_cast<T>(ctx.rng() & 255);
      buffers[0][i] = v;
      buffers[1][i] = v;
    }
  }
  size_t ElemsProcessed(size_t n, size_t /*p*/) const { return 2 * n; }
};

struct BenchMismatch {
  static constexpr bool kBench8 = true;
  static constexpr const char* kName = "Mismatch";
  static constexpr const size_t kNumBuffers = 2;

  template <class Gen, class T>
  size_t operator()(Ctx<Gen>& ctx, std::array<T*, kNumBuffers>& buffers) const {
    const ScalableTag<T> d;
    return Mismatch(d, buffers[0], buffers[1], ctx.size);
  }
};

struct BenchRemoveIf {
  static constexpr bool kBench8 = true;
  static constexpr const char* kName = "RemoveIf";
  static constexpr const size_t kNumBuffers = 1;

  template <class Gen, class T>
  size_t operator()(Ctx<Gen>& ctx, std::array<T*, kNumBuffers>& buffers) const {
    const ScalableTag<T> d;
    const auto is_zero = [](const auto d2, const auto v) HWY_ATTR {
      return Eq(v, Zero(d2));
    };
    return RemoveIf(d, buffers[0], ctx.size, is_zero);
  }
};

// First p% of the array is non-decreasing; if p < 100, places a descent at p%.
struct SortedPrefix {
  static constexpr const char* kName = "sorted-prefix";
  static void PrintParam(size_t p) { printf("%14zu%%", p); }
  static constexpr const size_t kParams[] = {25, 50, 75, 100};
  template <class T, size_t kNumBuffers>
  void operator()(Ctx<SortedPrefix>& ctx, std::array<T*, kNumBuffers> buffers,
                  size_t p) const {
    const size_t n = ctx.size;
    for (size_t i = 0; i < n; ++i) {
      buffers[0][i] = static_cast<T>(i * 100 / n);
    }
    if (p < 100 && n >= 2) {
      const size_t idx = HWY_MAX(size_t{1}, n * p / 100);
      if (idx < n) {
        buffers[0][idx - 1] = static_cast<T>(101);
        buffers[0][idx] = static_cast<T>(0);
      }
    }
  }
  size_t ElemsProcessed(size_t n, size_t p) const { return n * p / 100; }
};

struct BenchIsSorted {
  static constexpr bool kBench8 = true;
  static constexpr const char* kName = "IsSorted";
  static constexpr const size_t kNumBuffers = 1;

  template <class Gen, class T>
  size_t operator()(Ctx<Gen>& ctx, std::array<T*, kNumBuffers>& buffers) const {
    const ScalableTag<T> d;
    return static_cast<size_t>(IsSorted(d, buffers[0], ctx.size));
  }
};

template<typename Func, typename Gen>
void RunAllSizes(Func func, Gen gen, const std::vector<size_t>& sizes, BenchSummary& summary) {
  for (size_t size : sizes) {
    BenchAllTypes(func, gen, size, summary);
  }
}
HWY_NOINLINE void BenchAll() {
  std::vector<size_t> sizes = SizesToBenchmark(BenchmarkModes::k10K);
  if (kBenchUnique) {
    BenchSummary summary;
    RunAllSizes(BenchUnique{}, RandomRuns01{}, sizes, summary);
    RunAllSizes(BenchUnique{}, FixedRuns01{}, sizes, summary);
    summary.Print();
  }
  if (kBenchAllUnique) {
    BenchSummary summary;
    RunAllSizes(BenchAllUnique{}, AltPrefixThenConstTail{}, sizes, summary);
    summary.Print();
  }
  if (kBenchCopyIf) {
    BenchSummary summary;
    RunAllSizes(BenchCopyIf{}, RandomDensity01{}, sizes, summary);
    summary.Print();
  }
  if (kBenchMismatch) {
    BenchSummary summary;
    RunAllSizes(BenchMismatch{}, IdenticalSpans{}, sizes, summary);
    summary.Print();
  }
  if (kBenchRemoveIf) {
    BenchSummary summary;
    RunAllSizes(BenchRemoveIf{}, RandomDensity01{}, sizes, summary);
    summary.Print();
  }
  if (kBenchIsSorted) {
    BenchSummary summary;
    RunAllSizes(BenchIsSorted{}, SortedPrefix{}, sizes, summary);
    summary.Print();
  }
}
}  // namespace
// NOLINTNEXTLINE(google-readability-namespace-comments)
}  // namespace HWY_NAMESPACE
}  // namespace hwy
HWY_AFTER_NAMESPACE();

#if HWY_ONCE
namespace hwy {
HWY_BEFORE_TEST(AlgoBench);
HWY_EXPORT_AND_TEST_P(AlgoBench, BenchAll);
HWY_AFTER_TEST();
}  // namespace hwy

HWY_TEST_MAIN();
#endif  // HWY_ONCE
