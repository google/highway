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

// Floating-point decomposition / manipulation, i.e. the <cmath> functions that
// take a float apart or rebuild it from its exponent and significand rather
// than compute a transcendental: ilogb, logb, modf, nextafter, fmod. These are
// exact (0 ULP) and operate on the IEEE-754 representation, so they need no
// polynomial and are defined for float32 and float64. For scalbn, use
// MulByPow2.

// Include guard (still compiled once per target)
#if defined(HIGHWAY_HWY_CONTRIB_MATH_FLOAT_MANIP_INL_H_) == \
    defined(HWY_TARGET_TOGGLE)  // NOLINT
#ifdef HIGHWAY_HWY_CONTRIB_MATH_FLOAT_MANIP_INL_H_
#undef HIGHWAY_HWY_CONTRIB_MATH_FLOAT_MANIP_INL_H_
#else
#define HIGHWAY_HWY_CONTRIB_MATH_FLOAT_MANIP_INL_H_
#endif

#include <stddef.h>
#include <stdint.h>

#include "hwy/highway.h"

HWY_BEFORE_NAMESPACE();
namespace hwy {
namespace HWY_NAMESPACE {

namespace detail {

// Splits |x| into the returned m in [1, 2) and e, such that |x| = m * 2^e.
// Valid for any non-zero finite x including subnormals. For x in {0, inf, NaN},
// e is unspecified (caller must mask) but m is still in [1, 2).
template <class D, HWY_IF_FLOAT3264_D(D)>
HWY_INLINE VFromD<D> SplitExponent(D d, VFromD<D> x,
                                   VFromD<RebindToSigned<D>>& e) {
  using T = TFromD<D>;
  const RebindToUnsigned<D> du;
  const RebindToSigned<D> di;
  using TU = TFromD<decltype(du)>;
  constexpr int kMantBits = MantissaBits<T>();

  const VFromD<D> ax = Abs(x);
  // Subnormals have a biased exponent of 0; scaling by 2^kMantBits makes them
  // normal (the multiply is exact) and we undo the bias shift afterwards.
  const MFromD<decltype(du)> is_sub =
      Lt(BitCast(du, ax), Set(du, TU{1} << kMantBits));
  const VFromD<D> scaled =
      IfThenElse(RebindMask(d, is_sub),
                 MulByPow2(ax, Set(di, TFromD<decltype(di)>{kMantBits})), ax);

  const VFromD<decltype(di)> biased = BitCast(di, GetBiasedExponent(scaled));
  const VFromD<decltype(di)> kBias =
      Set(di, static_cast<TFromD<decltype(di)>>(MaxExponentField<T>() >> 1));
  e = Sub(biased, kBias);
  e = IfThenElse(RebindMask(di, is_sub),
                 Sub(e, Set(di, TFromD<decltype(di)>{kMantBits})), e);
  return BitCast(d, OrAnd(BitCast(du, Set(d, T{1})), BitCast(du, scaled),
                          Set(du, MantissaMask<T>())));
}

// floor(log2(|x|)) as a signed-integer lane, valid for any non-zero finite x
// including subnormals. Undefined (caller must mask) for x in {0, inf, NaN}.
template <class D, HWY_IF_FLOAT3264_D(D)>
HWY_INLINE VFromD<RebindToSigned<D>> RawExponent(D d, VFromD<D> x) {
  VFromD<RebindToSigned<D>> e;
  (void)SplitExponent(d, x, e);
  return e;
}

}  // namespace detail

// std::ldexp / std::scalbn (x * 2^exp with a signed-integer exponent) are
// already covered by MulByPow2 in the core ops.

// ------------------------------ Ilogb

// std::ilogb(x): the unbiased base-2 exponent of |x| as a signed-integer lane
// (int32 for float32, int64 for float64), i.e. floor(log2(|x|)). Special cases
// match glibc: ilogb(+/-0) and ilogb(NaN) return the minimum lane value,
// ilogb(+/-inf) returns the maximum lane value.
template <class D, HWY_IF_FLOAT3264_D(D)>
HWY_INLINE VFromD<RebindToSigned<D>> Ilogb(D d, VFromD<D> x) {
  const RebindToSigned<D> di;
  using TI = TFromD<decltype(di)>;

  VFromD<decltype(di)> e = detail::RawExponent(d, x);
  // 0 and NaN both map to the minimum lane value.
  e = IfThenElse(RebindMask(di, Or(Eq(Abs(x), Zero(d)), IsNaN(x))),
                 Set(di, LimitsMin<TI>()), e);
  e = IfThenElse(RebindMask(di, IsInf(x)), Set(di, LimitsMax<TI>()), e);
  return e;
}

// ------------------------------ Logb

// std::logb(x): floor(log2(|x|)) as a floating-point value of the same type.
// logb(+/-0) == -inf, logb(+/-inf) == +inf, logb(NaN) == NaN.
template <class D, HWY_IF_FLOAT3264_D(D)>
HWY_INLINE VFromD<D> Logb(D d, VFromD<D> x) {
  VFromD<D> e = ConvertTo(d, detail::RawExponent(d, x));
  e = IfThenElse(Eq(Abs(x), Zero(d)), Neg(Inf(d)), e);
  e = IfThenElse(IsInf(x), Inf(d), e);
  e = IfThenElse(IsNaN(x), NaN(d), e);
  return e;
}

// ------------------------------ Modf

// std::modf(x, &int_part): splits x into its integer part (truncated toward
// zero, written to `int_part`) and the returned fractional part. Both carry the
// sign of x, including for +/-0. modf(+/-inf) writes +/-inf and returns +/-0.
template <class D, HWY_IF_FLOAT3264_D(D)>
HWY_INLINE VFromD<D> Modf(D d, VFromD<D> x, VFromD<D>& int_part) {
  // Trunc keeps +/-inf and NaN unchanged, and preserves the sign of a zero,
  // which modf must for both outputs.
  const VFromD<D> ip = Trunc(x);
  VFromD<D> frac = Sub(x, ip);
  // inf - inf is NaN; the fractional part of +/-inf is defined as +/-0.
  frac = IfThenElse(IsInf(x), Zero(d), frac);
  // Give a zero fractional part the sign of x (C requires "same sign as x").
  frac = CopySign(frac, x);
  int_part = ip;
  return frac;
}

// ------------------------------ NextAfter

// std::nextafter(from, to): the representable value adjacent to `from` in the
// direction of `to` (== std::nexttoward for float32/float64). Returns `to` when
// from == to (including +-0), NaN if either input is NaN. Stepping past the
// largest finite magnitude yields +/-inf; stepping below the smallest
// subnormal yields +/-0 with the sign of `from`.
template <class D, HWY_IF_FLOAT3264_D(D)>
HWY_INLINE VFromD<D> NextAfter(D d, VFromD<D> from, VFromD<D> to) {
  using T = TFromD<D>;
  const RebindToUnsigned<D> du;
  using TU = TFromD<decltype(du)>;

  const VFromD<decltype(du)> kSign = Set(du, SignMask<T>());
  const VFromD<decltype(du)> bits = BitCast(du, from);
  const VFromD<decltype(du)> magn = AndNot(kSign, bits);  // |from| as bits
  const VFromD<decltype(du)> sbit = And(bits, kSign);

  // Magnitude grows when `to` is farther from zero than `from` on from's side.
  const MFromD<D> up = Or(And(Ge(from, Zero(d)), Gt(to, from)),
                          And(Le(from, Zero(d)), Lt(to, from)));
  const VFromD<decltype(du)> stepped = IfThenElse(
      RebindMask(du, up), Add(magn, Set(du, TU{1})), Sub(magn, Set(du, TU{1})));
  VFromD<D> result = BitCast(d, Or(stepped, sbit));

  // from == 0: the neighbour is the smallest subnormal with the sign of `to`.
  const VFromD<D> tiny =
      BitCast(d, Or(Set(du, TU{1}), And(BitCast(du, to), kSign)));
  result = IfThenElse(Eq(from, Zero(d)), tiny, result);

  result = IfThenElse(Eq(from, to), to, result);
  result = IfThenElse(IsEitherNaN(from, to), NaN(d), result);
  return result;
}

// ------------------------------ Fmod

namespace detail {

// Without FMA, products are only exact if the mantissas are split in half. This
// also tolerates the approximate Div on Armv7.
HWY_INLINE_VAR constexpr bool kFmodSplit = !HWY_NATIVE_FMA || HWY_ARCH_ARM_V7;

template <typename T>
constexpr int FmodLoBits() {
  return (MantissaBits<T>() + 2) / 2;
}

// Clears the lower half of the mantissa, rounding toward zero.
template <class D, HWY_IF_FLOAT3264_D(D)>
HWY_INLINE VFromD<D> UpperHalfOfMantissa(D d, VFromD<D> v) {
  using TU = MakeUnsigned<TFromD<D>>;
  const RebindToUnsigned<D> du;
  constexpr int kLoBits = FmodLoBits<TFromD<D>>();
  return BitCast(d, AndNot(Set(du, (TU{1} << kLoBits) - 1), BitCast(du, v)));
}

// Returns r - q * y without rounding error, for integer q close to r / y. If
// kFmodSplit, q is first truncated to the upper half of its mantissa.
template <class D, HWY_IF_FLOAT3264_D(D)>
HWY_INLINE VFromD<D> FmodReduce(D d, VFromD<D> r, VFromD<D> q, VFromD<D> y) {
  if constexpr (kFmodSplit) {
    const VFromD<D> q_hi = UpperHalfOfMantissa(d, q);
    const VFromD<D> y_hi = UpperHalfOfMantissa(d, y);
    return NegMulAdd(q_hi, Sub(y, y_hi), NegMulAdd(q_hi, y_hi, r));
  } else {
    (void)d;
    return NegMulAdd(q, y, r);
  }
}

// Returns r minus a multiple of y. This is in (-y, y) if |r / y| is less than
// 2^MantissaBits (2^11 or 2^25 if kFmodSplit), otherwise it may be larger, but
// much less than |r|. Not finite if r / y is not. Exact because the remainder
// of a correctly rounded, then possibly truncated quotient is representable.
template <class D, HWY_IF_FLOAT3264_D(D)>
HWY_INLINE VFromD<D> FmodStep(D d, VFromD<D> r, VFromD<D> y) {
  // Qualified because RVV has an unrelated detail::Trunc.
  return FmodReduce(d, r, hwy::HWY_NAMESPACE::Trunc(Div(r, y)), y);
}

// Returns fmod(x, y) for x and y that are non-negative or NaN.
//
// Long division: each iteration appends up to `kShift` bits of the exponent
// difference to the remainder, then reduces it. The worst case is 14 iterations
// for float32 and 43 for float64 (26 and 84 if kFmodSplit).
template <class D, HWY_IF_FLOAT3264_D(D)>
HWY_INLINE VFromD<D> FmodLongDivision(D d, VFromD<D> x, VFromD<D> y) {
  using T = TFromD<D>;
  const RebindToSigned<D> di;
  using TI = TFromD<decltype(di)>;
  using VI = VFromD<decltype(di)>;
  constexpr int kMantBits = MantissaBits<T>();

  // Both are false if either argument is NaN.
  const MFromD<D> is_valid = MaskedGt(Lt(x, Inf(d)), y, Zero(d));
  const MFromD<D> is_less = Lt(x, y);

  VI exp_x, exp_y;
  VFromD<D> r = SplitExponent(d, x, exp_x);
  const VFromD<D> mant_y = SplitExponent(d, y, exp_y);
  const VFromD<D> inv = Div(Set(d, T{1}), mant_y);
  // Zero in lanes whose result does not depend on `r`, so that they do not
  // cause extra iterations.
  VI shift = MaskedSub(RebindMask(di, AndNot(is_less, is_valid)), exp_x, exp_y);

  // `r` and `mant_y` are integer multiples of 2^-kMantBits. Initially
  // r < 2 * mant_y, hence |r * 2^kShift / mant_y| < 2^(kMantBits - 2) and the
  // error of `q` is at most 0.5 from Round plus 0.25 from the inexact factor.
  // The new |r| is thus at most 0.75 * mant_y, and also such a multiple, hence
  // representable.
  constexpr int kShift = kMantBits - (kFmodSplit ? FmodLoBits<T>() : 3);
  const VI max_shift = Set(di, TI{kShift});
  const VI one_bits = BitCast(di, Set(d, T{1}));

  do {
    const VI k = Min(shift, max_shift);
    shift = Sub(shift, k);
    const VFromD<D> pow2_k = BitCast(d, Add(one_bits, ShiftLeft<kMantBits>(k)));
    // `inv * pow2_k` does not depend on `r`, which shortens the dependency
    // chain between iterations.
    const VFromD<D> q = Round(Mul(r, Mul(inv, pow2_k)));
    r = FmodReduce(d, Mul(r, pow2_k), q, mant_y);
  } while (!AllTrue(di, Eq(shift, Zero(di))));

  // Before MulByPow2 because Armv7 would flush a small negative `r` to zero.
  r = MaskedAddOr(r, Lt(r, Zero(d)), r, mant_y);
  r = IfThenElse(is_less, x, MulByPow2(r, exp_y));
  return IfThenElse(is_valid, r, NaN(d));
}

// As above, but takes `r` from the first FmodStep and the result may be too
// small by y. Not inlined because it is large and rarely called.
template <class D, class V = VFromD<D>, HWY_IF_FLOAT3264_D(D)>
HWY_NOINLINE V FmodSlow(D d, VecArg<V> r, VecArg<V> x, VecArg<V> y) {
  // More steps are cheaper than long division unless there are many.
  V remainder = r;
  if (AllTrue(d, IsFinite(remainder))) {
    for (int i = 0; i < 2; ++i) {
      remainder = FmodStep(d, remainder, y);
      if (AllTrue(d, Lt(Abs(remainder), y))) return remainder;
    }
  }
  return FmodLongDivision(d, x, y);
}

}  // namespace detail

// std::fmod(x, y): the exact remainder x - n * y, where n is x / y truncated
// toward zero. The result has the sign of x, including for +/-0. NaN if x is
// +/-inf, y is +/-0, or either is NaN. fmod(x, +/-inf) == x for finite x.
//
// The cost is that of a Div plus a few other ops if, in all lanes, x is finite,
// y is neither zero nor infinite, and |x / y| < 2^MantissaBits (without FMA,
// 2^11 for float32 and 2^25 for float64). Otherwise, and always on Armv7, it
// increases with the logarithm of the largest |x / y|.
template <class D, HWY_IF_FLOAT3264_D(D)>
HWY_INLINE VFromD<D> Fmod(D d, VFromD<D> x, VFromD<D> y) {
  const VFromD<D> ax = Abs(x);
  const VFromD<D> ay = Abs(y);
  if constexpr (HWY_ARCH_ARM_V7) {
    // FmodStep requires a correctly rounded Div.
    return CopySignToAbs(detail::FmodLongDivision(d, ax, ay), x);
  } else {
    VFromD<D> r = detail::FmodStep(d, ax, ay);
    // Lt is also false for NaN, which arises from special cases and overflow.
    if (HWY_UNLIKELY(!AllTrue(d, Lt(Abs(r), ay)))) {
      r = detail::FmodSlow(d, r, ax, ay);
    }
    // The quotient may have been rounded up to the next integer.
    r = MaskedAddOr(r, Lt(r, Zero(d)), r, ay);
    return CopySignToAbs(r, x);
  }
}

// NOLINTNEXTLINE(google-readability-namespace-comments)
}  // namespace HWY_NAMESPACE
}  // namespace hwy
HWY_AFTER_NAMESPACE();

#endif  // NOLINT
