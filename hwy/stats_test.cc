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

#include "hwy/stats.h"

#include <stddef.h>
#include <stdint.h>

#include <cmath>

#include "hwy/base.h"
#include "hwy/tests/hwy_gtest.h"
#include "hwy/tests/test_util-inl.h"

namespace hwy {
namespace {

template <typename BinT>
void TestBinsAssimilate() {
  Bins<4, BinT> total;
  Bins<4, BinT> part;
  total.Notify(0);
  part.Notify(1);
  part.Notify(1);
  part.IncrementBy(3, 5);
  total.Assimilate(part);
  HWY_ASSERT_EQ(BinT{1}, total.Bin(0));
  HWY_ASSERT_EQ(BinT{2}, total.Bin(1));
  HWY_ASSERT_EQ(BinT{0}, total.Bin(2));
  HWY_ASSERT_EQ(BinT{5}, total.Bin(3));
  HWY_ASSERT_EQ(size_t{3}, total.NumNonzero());
  total.Print("TestBinsAssimilate");
}

TEST(StatsTest, TestBinsAssimilateU32) { TestBinsAssimilate<uint32_t>(); }
TEST(StatsTest, TestBinsAssimilateU64) { TestBinsAssimilate<uint64_t>(); }

TEST(StatsTest, TestBinsIncrementByU64) {
  Bins<2, uint64_t> bins;
  const uint64_t count = (uint64_t{1} << 32) + 3;
  bins.IncrementBy(1, count);
  HWY_ASSERT_EQ(count, bins.Bin(1));
  HWY_ASSERT_EQ(uint64_t{0}, bins.Bin(0));
}

void AssertClose(double expected, double actual) {
  HWY_ASSERT(ScalarAbs(expected - actual) <= 1E-6 * ScalarAbs(expected));
}

TEST(StatsTest, TestStatsScaleInvariance) {
  // Express the same durations in microseconds and seconds.
  for (float scale : {1.0f, 1E-6f}) {
    Stats stats;
    for (float x : {1.0f, 1.0f, 1.0f, 5.0f}) stats.Notify(scale * x);
    AssertClose(2.0 / std::sqrt(3.0), stats.SampleSkewness());
    AssertClose(7.0 / 3.0, stats.SampleKurtosis());
  }
}

TEST(StatsTest, TestStatsConstantAfterAssimilate) {
  Stats stats;
  for (int i = 0; i < 48; ++i) stats.Notify(1.0f);
  Stats one;
  one.Notify(1.0f);
  // Rounding 49 * (1 / 49) can perturb the mean before the next sample.
  stats.Assimilate(one);
  stats.Notify(1.0f);
  AssertClose(0.0, stats.SampleSkewness());
  AssertClose(0.0, stats.SampleKurtosis());
}

TEST(StatsTest, TestStatsLargeCount) {
  Stats expected;
  for (float x : {1.0f, 2.0f, 2.0f, 9.0f}) expected.Notify(x);
  AssertClose(241.0625, expected.Mu4());
  Stats large = expected;
  for (int i = 0; i < 31; ++i) {
    const Stats copy = large;
    large.Assimilate(copy);
  }
  HWY_ASSERT_EQ(int64_t{1} << 33, large.Count());

  AssertClose(expected.SampleVariance(), large.SampleVariance());
  AssertClose(expected.SampleVariance(), large.Variance());
  AssertClose(expected.SampleSkewness(), large.SampleSkewness());
  AssertClose(expected.SampleKurtosis(), large.SampleKurtosis());
  AssertClose(expected.Mu2(), large.Mu2());
  AssertClose(expected.Mu3(), large.Mu3());
  AssertClose(expected.Mu4(), large.Mu4());

  // Adding an outlier via Notify matches Assimilate.
  Stats outlier;
  outlier.Notify(1E4f);
  Stats merged = large;
  merged.Assimilate(outlier);
  large.Notify(1E4f);
  AssertClose(merged.SampleKurtosis(), large.SampleKurtosis());
}

}  // namespace
}  // namespace hwy

HWY_TEST_MAIN();
