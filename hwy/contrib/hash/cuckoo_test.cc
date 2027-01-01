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

// Tests for static cuckoo hashing.

#define HWY_HAVE_ORTOOLS 0  // TODO(janwas): re-enable once build issue is fixed

#include <stdint.h>
#include <stdio.h>

#ifndef HWY_DISABLED_TARGETS
#define HWY_DISABLED_TARGETS (HWY_SSE2 | HWY_SSSE3 | HWY_SSE4)
#endif  // HWY_DISABLED_TARGETS

#include "hwy/contrib/sort/vqsort.h"
#include "hwy/nanobenchmark.h"
#include "hwy/timer.h"
#if HWY_HAVE_ORTOOLS
#include "third_party/ortools/ortools/graph/min_cost_flow.h"
#endif

// clang-format off
#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "hwy/contrib/hash/cuckoo_test.cc"  // NOLINT
// clang-format on
#include "hwy/foreach_target.h"  // IWYU pragma: keep
// After foreach_target
#include "hwy/contrib/hash/cuckoo-inl.h"
#include "hwy/contrib/random/random-inl.h"
#include "hwy/highway.h"
#include "hwy/tests/test_util-inl.h"

HWY_BEFORE_NAMESPACE();
namespace hwy {
namespace HWY_NAMESPACE {
namespace {

// --------------------------------------------------------------------------
#if (HWY_TARGET == HWY_SCALAR || HWY_TARGET == HWY_EMU128) && !HWY_IDE
HWY_NOINLINE void TestAllBuildSmall() {}
HWY_NOINLINE void TestAllBuildMedium() {}
HWY_NOINLINE void TestAllQueryCorrectness() {}
HWY_NOINLINE void TestAllBatchQuery() {}
HWY_NOINLINE void TestAllBatchQueryU16() {}
HWY_NOINLINE void TestAllEpsilonSweep() {}
HWY_NOINLINE void TestAllOptimizedBuild() {}
HWY_NOINLINE void TestAllBucketSizeSweep() {}
HWY_NOINLINE void TestAllNonPow2Buckets() {}
HWY_NOINLINE void TestAllNonPow2Buckets64() {}
#if HWY_HAVE_ORTOOLS
HWY_NOINLINE void TestAllMinCostFlowComparison() {}
#endif  // HWY_HAVE_ORTOOLS
#else

// --------------------------------------------------------------------------
// Helper: generate distinct keys using a permutation.

static AlignedVector<uint32_t> GenerateKeys(size_t num_keys,
                                            uint64_t seed = 0) {
  if (num_keys >= 1000000) {
    fprintf(stderr, "GenerateKeys(%zu) starting...\n", num_keys);
  }
  AlignedVector<uint32_t> keys(num_keys);
  AesCtrEngine engine(/*deterministic=*/true);
  Triple32 perm(static_cast<uint32_t>(RngStream(engine, seed)()));
  for (size_t i = 0; i < num_keys; ++i) {
    keys[i] = perm(static_cast<uint32_t>(i));
    // Ensure no key equals the sentinel value.
    if (keys[i] == CuckooTable::kEmpty) keys[i] = 0;
  }
  if (num_keys >= 1000000) {
    fprintf(stderr, "GenerateKeys(%zu) finished.\n", num_keys);
  }
  return keys;
}

// --------------------------------------------------------------------------
// Test: small build (100 keys)

namespace {
void TestKeys(size_t num_keys) {
  const auto& keys = GenerateKeys(num_keys);

  CuckooBuildArgs args;
  args.epsilon = 0.25;
  args.max_attempts = 100;
  args.algo = CuckooBuildAlgo::kHopcroftKarp;

  CuckooBuildStats stats;
  const double t0 = platform::Now();
  auto table = CuckooBuild(CuckooTraits<>{}, Span(keys), args, &stats);
  const double elapsed = platform::Now() - t0;

  HWY_ASSERT_M(stats.success, "Build failed for 100 keys");
  HWY_ASSERT_M(!table.IsEmpty(), "Table should not be empty");

  fprintf(stderr, "  Build(%zu keys): %.2f ms, attempt=%u, primary=%u/%zu\n",
          num_keys, elapsed * 1e3, stats.global_seed, stats.num_primary,
          num_keys);
}
}  // namespace

HWY_NOINLINE void TestAllBuildSmall() {
  fprintf(stderr, "=== TestBuildSmall ===\n");
  TestKeys(100);
}

// --------------------------------------------------------------------------
// Test: medium build (10000 keys)

HWY_NOINLINE void TestAllBuildMedium() {
  fprintf(stderr, "=== TestBuildMedium ===\n");
  TestKeys(10000);
}

// --------------------------------------------------------------------------
// Test: query correctness — every inserted key is found

HWY_NOINLINE void TestAllQueryCorrectness() {
  fprintf(stderr, "=== TestQueryCorrectness ===\n");
  const size_t num_keys = 5000;
  const auto& keys = GenerateKeys(num_keys);

  auto table = CuckooBuild(CuckooTraits<>{}, Span(keys));
  HWY_ASSERT_M(!table.IsEmpty(), "Build failed");

  // Every inserted key must be found.
  for (size_t i = 0; i < num_keys; ++i) {
    HWY_ASSERT_M(table.QueryOne(keys[i]), "QueryOne missed a key");
  }

  // A key that was not inserted should (very likely) not be found.
  // Use a different permutation to generate non-member keys.
  auto non_keys = GenerateKeys(1000, /*seed=*/999);
  for (size_t i = 0; i < 1000; ++i) {
    // Skip if this key happens to be in the original set.
    bool is_member = false;
    for (size_t j = 0; j < num_keys; ++j) {
      if (non_keys[i] == keys[j]) {
        is_member = true;
        break;
      }
    }
    HWY_ASSERT(is_member || !table.QueryOne(non_keys[i]));
  }
}

// --------------------------------------------------------------------------
// Test: batch query matches single query

HWY_NOINLINE void TestAllBatchQuery() {
  fprintf(stderr, "=== TestBatchQuery ===\n");
  const size_t num_keys = 2000;
  const auto& keys = GenerateKeys(num_keys);

  auto table = CuckooBuild(CuckooTraits<>{}, Span(keys));
  HWY_ASSERT_M(!table.IsEmpty(), "Build failed");

  const ScalableTag<uint32_t> du32;
  HWY_LANES_CONSTEXPR size_t N = Lanes(du32);

  // All member keys must be found.
  size_t i = 0;
  for (; i + N <= num_keys; i += N) {
    auto not_found = table.QueryBatch(du32, keys.data() + i);
    HWY_ASSERT_M(AllFalse(du32, not_found), "Batch query missed a key");
    not_found = table.QueryBatch<true>(du32, keys.data() + i);
    HWY_ASSERT_M(AllFalse(du32, not_found),
                 "Batch query missed a key (precompute secondary)");
  }

  for (; i < num_keys; ++i) {
    HWY_ASSERT_M(table.QueryOne(keys[i]), "Batch query missed a key (tail)");
  }

  // Non-member keys must not produce false positives.
  AlignedVector<uint32_t> non_keys(RoundUpTo(N, N));
  for (size_t j = 0; j < non_keys.size(); ++j) {
    non_keys[j] = num_keys + 1000 + static_cast<uint32_t>(j);
  }
  const auto not_found = table.QueryBatch<true>(du32, non_keys.data());
  HWY_ASSERT_M(AllTrue(du32, not_found),
               "QueryBatch<true> false positive on non-key");

  fprintf(stderr, "  OK: batch query matches single query for %zu keys\n",
          num_keys);
}

// --------------------------------------------------------------------------
// Test: U16 fingerprint batch query

template <bool kPow2>
void RunBatchQueryU16(const AlignedVector<uint32_t>& keys, uint32_t num_keys) {
  CuckooTraits<WeakTwoMul, /*kBucketSize=*/16, /*kMinBuckets=*/1, kPow2> traits;
  auto table = CuckooBuild(traits, Span(keys));
  HWY_ASSERT_M(!table.IsEmpty(), "Build failed");

  // Skip if not enough buckets for U16 scheme.
  if (table.GetConfig().NumBuckets() < CuckooTable::kMinBucketsU16) {
    fprintf(stderr,
            "  SKIPPED (pow2=%d): num_buckets=%zu < 2^18 (need more keys)\n",
            static_cast<int>(kPow2), table.GetConfig().NumBuckets());
    return;
  }

  // Build the U16 fingerprint table.
  table.BuildU16Slots();
  HWY_ASSERT_M(table.HasU16Slots(), "U16 slots not built");

  const ScalableTag<uint32_t> du32;
  HWY_LANES_CONSTEXPR size_t N = Lanes(du32);

  // All member keys must be found (no false negatives).
  size_t i = 0;
  for (; i + N <= num_keys; i += N) {
    auto not_found = table.QueryBatchU16(du32, keys.data() + i);
    HWY_ASSERT_M(AllFalse(du32, not_found),
                 "QueryBatchU16 missed a member key");
    not_found = table.template QueryBatchU16<true>(du32, keys.data() + i);
    HWY_ASSERT_M(AllFalse(du32, not_found),
                 "QueryBatchU16<true> missed a member key");
  }

  // Check tail with scalar QueryOneU16.
  for (; i < num_keys; ++i) {
    HWY_ASSERT_M(table.QueryOneU16(keys[i]),
                 "QueryOneU16 missed a member key (tail)");
  }

  fprintf(stderr,
          "  OK: U16 batch query (pow2=%d) found all %u member keys (no false "
          "negatives), num_buckets=%zu\n",
          static_cast<int>(kPow2), num_keys, table.GetConfig().NumBuckets());
}

HWY_NOINLINE void TestAllBatchQueryU16() {
  fprintf(stderr, "=== TestBatchQueryU16 ===\n");
  // U16 fingerprints require >= 2^18 buckets. With epsilon=0.25 and
  // kBucketSize=16, we need ~3.4M keys to reach 2^18 buckets.
  const uint32_t num_keys = static_cast<uint32_t>(AdjustedReps(100'000));
  const auto& keys = GenerateKeys(num_keys);

  RunBatchQueryU16<true>(keys, num_keys);
  RunBatchQueryU16<false>(keys, num_keys);
}

// --------------------------------------------------------------------------
// Test: epsilon sweep

HWY_NOINLINE void TestAllEpsilonSweep() {
  fprintf(stderr, "=== TestEpsilonSweep ===\n");
  const size_t num_keys = HWY_IS_DEBUG_BUILD ? 1000 : 5000;

  const auto& keys = GenerateKeys(num_keys);

  for (double eps : {0.05, 0.10, 0.25, 0.50}) {
    CuckooBuildStats stats;
    CuckooBuildArgs args;
    args.epsilon = eps;
    args.max_attempts = 200;
    args.algo = CuckooBuildAlgo::kHopcroftKarp;
    auto table = CuckooBuild(CuckooTraits<>{}, Span(keys), args, &stats);
    (void)table;

    if (stats.success) {
      fprintf(stderr, "  eps=%.2f: OK, attempt=%u, primary=%u/%zu (%.1f%%)\n",
              eps, stats.global_seed, stats.num_primary, num_keys,
              100.0 * stats.num_primary / num_keys);
    } else {
      fprintf(stderr, "  eps=%.2f: FAILED after %u attempts\n", eps,
              stats.attempts);
    }
  }
}

// --------------------------------------------------------------------------
// Test: maximize primary placement build vs non-maximized secondary placement
// build

HWY_NOINLINE void TestAllOptimizedBuild() {
  fprintf(stderr, "=== TestOptimizedBuild ===\n");
  const size_t num_keys = AdjustedReps(10'000);
  const auto& keys = GenerateKeys(num_keys);

  CuckooBuildArgs args;
  args.max_attempts = 200;

  for (double eps : {0.05, 0.10, 0.25, 0.50}) {
    CuckooBuildStats stats_basic, stats_opt, stats_lsa;
    args.epsilon = eps;

    const CuckooTraits<> traits;
    args.algo = CuckooBuildAlgo::kHopcroftKarp;
    auto table_basic = CuckooBuild(traits, Span(keys), args, &stats_basic);
    args.algo = CuckooBuildAlgo::kMinCost;
    auto table_opt = CuckooBuild(traits, Span(keys), args, &stats_opt);
    args.algo = CuckooBuildAlgo::kLocalSearch;
    auto table_lsa = CuckooBuild(traits, Span(keys), args, &stats_lsa);

    if (stats_basic.success && stats_opt.success && stats_lsa.success) {
      // Optimized should have at least as many keys in primary.
      HWY_ASSERT(stats_opt.num_primary >= stats_basic.num_primary);

      // Verify query correctness of basic table.
      for (size_t i = 0; i < num_keys; ++i) {
        HWY_ASSERT_M(table_basic.QueryOne(keys[i]),
                     "Hopcroft-Karp table lost a key");
      }

      // Verify query correctness of optimized table.
      for (size_t i = 0; i < num_keys; ++i) {
        HWY_ASSERT_M(table_opt.QueryOne(keys[i]), "Optimized table lost a key");
      }

      for (size_t i = 0; i < num_keys; ++i) {
        HWY_ASSERT_M(table_lsa.QueryOne(keys[i]), "LSA table lost a key");
      }

      fprintf(stderr,
              "  eps=%.2f: basic=%u/%zu (%.1f%%), optimized=%u/%zu (%.1f%%), "
              "lsa=%u/%zu (%.1f%%)\n",
              eps, stats_basic.num_primary, num_keys,
              100.0 * static_cast<double>(stats_basic.num_primary) /
                  static_cast<double>(num_keys),
              stats_opt.num_primary, num_keys,
              100.0 * static_cast<double>(stats_opt.num_primary) /
                  static_cast<double>(num_keys),
              stats_lsa.num_primary, num_keys,
              100.0 * static_cast<double>(stats_lsa.num_primary) /
                  static_cast<double>(num_keys));
    } else {
      fprintf(stderr,
              " Some tables failed to build for num_keys=%zu and eps=%.2f: "
              "basic=%d, opt=%d, lsa=%d: FAILED\n",
              num_keys, eps, stats_basic.success, stats_opt.success,
              stats_lsa.success);
    }
  }
}

// --------------------------------------------------------------------------
// Test: sweep over bucket sizes and key counts, report primary/secondary stats

template <uint32_t kBucketSize>
void TestBucketSize() {
  const size_t key_counts[] = {224'000};
  const CuckooTraits<WeakTwoMul, kBucketSize> traits;
  CuckooBuildArgs args;
  args.max_attempts = 200;
  args.epsilon = 1.0;

  for (size_t num_keys : key_counts) {
    const auto& keys = GenerateKeys(num_keys);
    for (CuckooBuildAlgo algo :
         {CuckooBuildAlgo::kHopcroftKarp, CuckooBuildAlgo::kLocalSearch,
          CuckooBuildAlgo::kMinCost}) {
      CuckooBuildStats stats;
      args.algo = algo;
      auto table = CuckooBuild(traits, Span(keys), args, &stats);

      if (!stats.success) {
        fprintf(stderr,
                "  bucket_size=%u, keys=%zu: FAILED after %u attempts\n",
                kBucketSize, num_keys, stats.attempts);
        continue;
      }

      const uint32_t num_secondary =
          static_cast<uint32_t>(num_keys) - stats.num_primary;
      fprintf(stderr,
              "  bucket_size=%u, keys=%zu: primary=%u (%.1f%%), "
              "secondary=%u (%.1f%%), buckets=%zu\n",
              kBucketSize, num_keys, stats.num_primary,
              100.0 * stats.num_primary / num_keys, num_secondary,
              100.0 * num_secondary / num_keys, table.GetConfig().NumBuckets());

      // Verify query correctness for every key.
      for (size_t i = 0; i < num_keys; ++i) {
        HWY_ASSERT_M(table.QueryOne(keys[i]),
                     "BucketSizeSweep: QueryOne missed a key");
      }
    }
  }
}

HWY_NOINLINE void TestAllBucketSizeSweep() {
  fprintf(stderr, "=== TestBucketSizeSweep ===\n");
  TestBucketSize<1>();
  TestBucketSize<2>();
  TestBucketSize<4>();
  TestBucketSize<8>();
  TestBucketSize<16>();
  TestBucketSize<32>();
}

HWY_NOINLINE void TestAllNonPow2Buckets() {
  fprintf(stderr, "=== TestNonPow2Buckets ===\n");
  const size_t num_keys = 2000;
  const auto& keys = GenerateKeys(num_keys);

  using Traits = CuckooTraits<WeakTwoMul, /*kBucketSize=*/16, /*kMinBuckets=*/1,
                              /*kPow2=*/false>;

  for (CuckooBuildAlgo algo :
       {CuckooBuildAlgo::kHopcroftKarp, CuckooBuildAlgo::kLocalSearch,
        CuckooBuildAlgo::kMinCost}) {
    CuckooBuildStats stats;
    CuckooBuildArgs args;
    args.max_attempts = 200;
    args.algo = algo;
    auto table = CuckooBuild(Traits(), Span(keys), args, &stats);
    HWY_ASSERT(stats.success);
    // With num_keys=2000 and eps=0.25, raw_slots=2501, min_buckets=157 which
    // is not a power of 2.
    HWY_ASSERT_M(table.GetConfig().NumBuckets() == 157,
                 "Expected non-pow2 bucket count 157");

    for (size_t i = 0; i < num_keys; ++i) {
      HWY_ASSERT_M(table.QueryOne(keys[i]), "QueryOne failed on non-pow2");
    }

    // Verify SIMD batch query on non-pow2.
    const ScalableTag<uint32_t> d;
    HWY_LANES_CONSTEXPR size_t N = Lanes(d);
    for (size_t i = 0; i + N <= num_keys; i += N) {
      const auto not_found = table.QueryBatch(d, keys.data() + i);
      HWY_ASSERT_M(AllFalse(d, not_found),
                   "QueryBatch failed on non-pow2 table");
    }
  }
}

HWY_NOINLINE void TestAllNonPow2Buckets64() {
  fprintf(stderr, "=== TestNonPow2Buckets64 ===\n");
  const size_t num_keys = 1000;
  AlignedVector<uint64_t> keys(num_keys);
  AesCtrEngine engine(/*deterministic=*/true);
  Moremur perm(RngStream(engine, 42)());
  for (size_t i = 0; i < num_keys; ++i) {
    keys[i] = perm(static_cast<uint64_t>(i));
    if (keys[i] == CuckooTableT<CuckooTraits<Moremur>>::kEmpty) keys[i] = 0;
  }

  using Traits = CuckooTraits<Moremur, /*kBucketSize=*/8, /*kMinBuckets=*/1,
                              /*kPow2=*/false>;
  CuckooBuildStats stats;
  CuckooBuildArgs args;
  args.max_attempts = 200;
  args.algo = CuckooBuildAlgo::kHopcroftKarp;
  auto table = CuckooBuild(
      Traits(), Span<const uint64_t>(keys.data(), keys.size()), args, &stats);
  HWY_ASSERT(stats.success);
  // With num_keys=1000, eps=0.25, kBucketSize=8: raw_slots=1251,
  // min_buckets=157 (odd, non-power-of-2).
  HWY_ASSERT_M(table.GetConfig().NumBuckets() == 157,
               "Expected non-pow2 bucket count 157");

  const ScalableTag<uint64_t> d;
  HWY_LANES_CONSTEXPR size_t N = Lanes(d);
  HWY_ALIGN uint64_t pri_slots[MaxLanes(d)];
  HWY_ALIGN uint64_t sec_slots[MaxLanes(d)];
  HWY_ALIGN uint64_t pri_hashes[MaxLanes(d)];
  HWY_ALIGN uint64_t cfg_bkts[MaxLanes(d)];

  for (size_t i = 0; i + N <= num_keys; i += N) {
    const auto vkeys = LoadU(d, keys.data() + i);
    Vec<decltype(d)> b_pri, b_sec, h_pri;
    table.LookupSlotsAndHash(d, vkeys, b_pri, b_sec, h_pri);
    Store(b_pri, d, pri_slots);
    Store(b_sec, d, sec_slots);
    Store(h_pri, d, pri_hashes);
    Store(table.GetConfig().BucketFromHash(d, h_pri), d, cfg_bkts);

    for (size_t lane = 0; lane < N; ++lane) {
      const uint64_t key = keys[i + lane];
      HWY_ASSERT_M(table.QueryOne(key), "QueryOne failed on 64-bit non-pow2");

      uint64_t s_h_pri, s_h_sec;
      size_t s_pri, s_sec;
      table.LookupOneSlot(key, s_h_pri, s_h_sec, s_pri, s_sec);
      HWY_ASSERT_EQ(s_h_pri, pri_hashes[lane]);
      HWY_ASSERT_EQ(static_cast<uint64_t>(s_pri), pri_slots[lane]);
      HWY_ASSERT_EQ(static_cast<uint64_t>(s_sec), sec_slots[lane]);
      HWY_ASSERT_EQ(cfg_bkts[lane] * Traits::kBucketSize, pri_slots[lane]);
      HWY_ASSERT_EQ(static_cast<uint64_t>(table.BucketIdxFromHash1(s_h_pri) *
                                          Traits::kBucketSize),
                    static_cast<uint64_t>(s_pri));
      HWY_ASSERT_EQ(static_cast<uint64_t>(table.BucketIdxFromHash1(s_h_sec) *
                                          Traits::kBucketSize),
                    static_cast<uint64_t>(s_sec));
      HWY_ASSERT_M(
          table.QueryBucket(key, static_cast<uint32_t>(pri_slots[lane])) ||
              table.QueryBucket(key, static_cast<uint32_t>(sec_slots[lane])),
          "LookupSlotsAndHash missed a 64-bit key on non-pow2 table");
    }
  }
}

// copybara:strip_begin
#if HWY_HAVE_ORTOOLS
// --------------------------------------------------------------------------
// Test: comparison against SimpleMinCostFlow

HWY_NOINLINE void TestAllMinCostFlowComparison() {
  fprintf(stderr, "=== TestMinCostFlowComparison ===\n");
  const size_t key_counts[] = {AdjustedReps(AdjustedReps(10'000)),
                               AdjustedReps(AdjustedReps(100'000)),
                               AdjustedReps(AdjustedReps(500'000))};
  const double epsilons[] = {0.01};
  const bool verify_min_cost_flow = true;

  for (size_t num_keys : key_counts) {
    const auto& keys = GenerateKeys(num_keys);
    for (double eps : epsilons) {
      CuckooBuildStats stats;
      CuckooBuildArgs args;
      args.epsilon = eps;
      args.max_attempts = 200;
      args.algo = CuckooBuildAlgo::kMinCost;
      CuckooTraits<> traits;
      stats.collect_path_cost_stats = true;
      auto t_cuckoo_start = platform::Now();
      auto table = CuckooBuild(traits, Span(keys), args, &stats);
      (void)table;
      auto t_cuckoo_end = platform::Now();
      double cuckoo_ms = (t_cuckoo_end - t_cuckoo_start) * 1000;
      fprintf(stderr, "  CuckooBuild full runtime: %.2f ms\n", cuckoo_ms);

      if (!stats.success) {
        fprintf(stderr, "  keys=%zu, eps=%.2f: matching failed\n", num_keys,
                eps);
        continue;
      }

      uint32_t optimal_primary = stats.num_primary;
      if (verify_min_cost_flow) {
        const double t0 = platform::Now();
        CuckooConfig config(num_keys, eps);
        const uint32_t num_buckets = config.NumBuckets();

        AesCtrEngine engine(/*deterministic=*/true);
        WeakTwoMul h1(static_cast<uint32_t>(
            RngStream(engine, stats.global_seed * 2)()));
        WeakTwoMul h2(static_cast<uint32_t>(
            RngStream(engine, stats.global_seed * 2 + 1)()));

        ::operations_research::SimpleMinCostFlow min_cost_flow;

        const int32_t source = 0;
        const int32_t sink = 1;
        const int32_t key_base = 2;
        const int32_t bucket_base = 2 + static_cast<int32_t>(num_keys);

        min_cost_flow.SetNodeSupply(source, num_keys);
        min_cost_flow.SetNodeSupply(sink, -static_cast<int64_t>(num_keys));

        for (size_t i = 0; i < num_keys; ++i) {
          const int32_t key_node = key_base + static_cast<int32_t>(i);
          min_cost_flow.AddArcWithCapacityAndUnitCost(source, key_node, 1, 0);

          const uint32_t b1 = h1(keys[i]) % num_buckets;
          const uint32_t b2 = h2(keys[i]) % num_buckets;

          min_cost_flow.AddArcWithCapacityAndUnitCost(
              key_node, bucket_base + static_cast<int32_t>(b1), 1, 0);
          min_cost_flow.AddArcWithCapacityAndUnitCost(
              key_node, bucket_base + static_cast<int32_t>(b2), 1, 1);
        }

        for (uint32_t b = 0; b < num_buckets; ++b) {
          min_cost_flow.AddArcWithCapacityAndUnitCost(
              bucket_base + static_cast<int32_t>(b), sink,
              CuckooTraits<>::kBucketSize, 0);
        }

        const double t1 = platform::Now();
        HWY_ASSERT(min_cost_flow.Solve() ==
                   ::operations_research::SimpleMinCostFlow::OPTIMAL);
        const double t2 = platform::Now();

        const double setup_ms = (t1 - t0) * 1E3;
        const double solve_ms = (t2 - t1) * 1E3;
        fprintf(stderr,
                "  SimpleMinCostFlow setup: %.2f ms, Solve: %.2f ms (Total: "
                "%.2f ms)\n",
                setup_ms, solve_ms, setup_ms + solve_ms);

        const uint32_t optimal_secondary =
            static_cast<uint32_t>(min_cost_flow.OptimalCost());
        optimal_primary = num_keys - optimal_secondary;
      }

      fprintf(stderr,
              "  keys=%zu, eps=%.2f: CuckooBuilder primary=%u, "
              "OR-Tools optimal=%u, greedy unassigned=%u\n",
              num_keys, eps, stats.num_primary, optimal_primary,
              stats.num_unmatched_after_greedy);

      fprintf(stderr, "    Paths per path cost: ");
      for (size_t g = 0; g < stats.paths_per_path_cost.size(); ++g) {
        if (stats.paths_per_path_cost[g] > 0) {
          fprintf(stderr, "[g=%zu: %u] ", g, stats.paths_per_path_cost[g]);
        }
      }
      fprintf(stderr, "\n");

      if (verify_min_cost_flow) {
        HWY_ASSERT_M(stats.num_primary == optimal_primary,
                     "CuckooBuilder did not reach min-cost optimal solution");
      }
    }
  }
}
#endif  // HWY_HAVE_ORTOOLS
// copybara:strip_end

#endif  // HWY_TARGET != HWY_SCALAR && HWY_TARGET != HWY_EMU128

}  // namespace
}  // namespace HWY_NAMESPACE
}  // namespace hwy
HWY_AFTER_NAMESPACE();

#if HWY_ONCE
namespace hwy {
HWY_BEFORE_TEST(CuckooTest);
HWY_EXPORT_AND_TEST_BEST_P(CuckooTest, TestAllBuildSmall);
HWY_EXPORT_AND_TEST_BEST_P(CuckooTest, TestAllBuildMedium);
HWY_EXPORT_AND_TEST_BEST_P(CuckooTest, TestAllQueryCorrectness);
HWY_EXPORT_AND_TEST_BEST_P(CuckooTest, TestAllBatchQuery);
HWY_EXPORT_AND_TEST_BEST_P(CuckooTest, TestAllBatchQueryU16);
HWY_EXPORT_AND_TEST_BEST_P(CuckooTest, TestAllEpsilonSweep);
HWY_EXPORT_AND_TEST_BEST_P(CuckooTest, TestAllOptimizedBuild);
HWY_EXPORT_AND_TEST_BEST_P(CuckooTest, TestAllBucketSizeSweep);
HWY_EXPORT_AND_TEST_BEST_P(CuckooTest, TestAllNonPow2Buckets);
HWY_EXPORT_AND_TEST_BEST_P(CuckooTest, TestAllNonPow2Buckets64);
#if HWY_HAVE_ORTOOLS
HWY_EXPORT_AND_TEST_BEST_P(CuckooTest, TestAllMinCostFlowComparison);
#endif
HWY_AFTER_TEST();
}  // namespace hwy
HWY_TEST_MAIN();
#endif  // HWY_ONCE
