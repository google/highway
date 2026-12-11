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

#include <stdint.h>
#include <stdio.h>

#include <cfloat>  // FLT_MAX
#include <cmath>   // std::abs

// For faster tests. Not using AES, hence NEON_WITHOUT_AES is sufficient.
// SVE is mostly superseded by SVE2.
#ifndef HWY_DISABLED_TARGETS
#define HWY_DISABLED_TARGETS (HWY_NEON | HWY_SVE)
#endif  // HWY_DISABLED_TARGETS

#include "hwy/base.h"

// clang-format off
#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "hwy/contrib/math/math_test.cc"
#include "hwy/foreach_target.h"  // IWYU pragma: keep
#include "hwy/highway.h"
#include "hwy/contrib/math/math-inl.h"
#include "hwy/contrib/math/math_test-inl.h"
// clang-format on

HWY_BEFORE_NAMESPACE();
namespace hwy {
namespace HWY_NAMESPACE {
namespace {

template <typename T>
T CbrtRefDouble(T x) {
  return static_cast<T>(std::cbrt(static_cast<double>(x)));
}

template <typename T>
T ErfRefDouble(T x) {
  return static_cast<T>(std::erf(static_cast<double>(x)));
}

template <typename T>
T TgammaRefDouble(T x) {
  return static_cast<T>(std::tgamma(static_cast<double>(x)));
}

// clang-format off
// Use double-precision reference for f32 Erf so platform erff implementations
// with 1-ULP error do not cause false failures against the 1-ULP bound.
DEFINE_MATH_TEST(Erf,
  ErfRefDouble, CallErf, -FLT_MAX,   +FLT_MAX,    1,
  std::erf,     CallErf, -DBL_MAX,   +DBL_MAX,    4)
DEFINE_MATH_TEST(Exp,
  std::exp,   CallExp,   -FLT_MAX,   +104.0f,     1,
  std::exp,   CallExp,   -DBL_MAX,   +104.0,      1)
DEFINE_MATH_TEST(Exp2,
  std::exp2,  CallExp2,  -FLT_MAX,   +128.0f,     2,
  std::exp2,  CallExp2,  -DBL_MAX,   +128.0,      2)
DEFINE_MATH_TEST(Expm1,
  std::expm1, CallExpm1, -FLT_MAX,   +104.0f,     4,
  std::expm1, CallExpm1, -DBL_MAX,   +104.0,      4)
DEFINE_MATH_TEST(Log,
  std::log,   CallLog,   +FLT_MIN,   +FLT_MAX,    1,
  std::log,   CallLog,   +DBL_MIN,   +DBL_MAX,    1)
DEFINE_MATH_TEST(Log10,
  std::log10, CallLog10, +FLT_MIN,   +FLT_MAX,    2,
  std::log10, CallLog10, +DBL_MIN,   +DBL_MAX,    2)
DEFINE_MATH_TEST(Log1p,
  std::log1p, CallLog1p, +0.0f,      +FLT_MAX,    3,  // NEON is 3 instead of 2
  std::log1p, CallLog1p, +0.0,       +DBL_MAX,    2)
DEFINE_MATH_TEST(Log2,
  std::log2,  CallLog2,  +FLT_MIN,   +FLT_MAX,    2,
  std::log2,  CallLog2,  +DBL_MIN,   +DBL_MAX,    2)
// Use double-precision reference for f32 Cbrt: MSVC UCRT cbrtf can differ by
// 1 ULP from correctly rounded, which adds to Highway's 1 ULP and reports 2.
DEFINE_MATH_TEST(Cbrt,
  CbrtRefDouble, CallCbrt, -FLT_MAX, +FLT_MAX, 1,
  std::cbrt,     CallCbrt, -DBL_MAX, +DBL_MAX, 6)
// Use double-precision reference for f32 Tgamma: glibc 2.27 tgammaf has up to
// 5-6 ULP error, which adds to Highway's error and exceeds the 6 ULP limit.
DEFINE_MATH_TEST(Tgamma,
  TgammaRefDouble, CallTgamma, +0.5f, +35.0f,  6,
  std::tgamma,     CallTgamma, +0.5,  +171.6,  8)
DEFINE_MATH_TEST(LogGamma,
  std::lgamma, CallLogGamma, FLT_TRUE_MIN, +FLT_MAX,  8,
  std::lgamma, CallLogGamma, DBL_TRUE_MIN, +DBL_MAX,   10)
DEFINE_MATH_TEST(LogGammaOverflow,
  std::lgamma, CallLogGamma, +4.0e36f, +4.1e36f,  6,
  std::lgamma, CallLogGamma, +2.55e305, +2.57e305,  10)
// clang-format on

struct TestPow {
  template <class D>
  static HWY_INLINE void CheckPowResult(const D d, const TFromD<D> expected,
                                        const TFromD<D> actual,
                                        const TFromD<D> a, const TFromD<D> b,
                                        uint64_t& max_ulp,
                                        const uint64_t max_error_ulp) {
    using T = TFromD<D>;

    const auto ulp = hwy::detail::
