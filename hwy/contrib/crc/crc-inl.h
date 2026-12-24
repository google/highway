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

// Portable SIMD CRC-64/XZ (resolves the "Add CRC example" op_wishlist item).
//
// The bulk of the message is reduced with carryless-multiply folding (Highway's
// CLMulLower/CLMulUpper), which every target provides - natively via
// PCLMULQDQ / PMULL / vpmsumd, or through the portable emulation. It uses only
// a fixed 16-byte block held in named locals, so it works on fixed and scalable
// SIMD alike; only HWY_SCALAR (1 lane, no 16-byte block) falls back to the
// bit-at-a-time path. A single source runs everywhere and returns the standard
// check value.
//
// Reference: V. Gopal et al., "Fast CRC Computation for Generic Polynomials
// Using PCLMULQDQ Instruction" (Intel, 2009).

// Include guard (still compiled once per target)
#if defined(HIGHWAY_HWY_CONTRIB_CRC_CRC_INL_H_) == defined(HWY_TARGET_TOGGLE)
#ifdef HIGHWAY_HWY_CONTRIB_CRC_CRC_INL_H_
#undef HIGHWAY_HWY_CONTRIB_CRC_CRC_INL_H_
#else
#define HIGHWAY_HWY_CONTRIB_CRC_CRC_INL_H_
#endif

#include <stddef.h>
#include <stdint.h>

#include "hwy/highway.h"

HWY_BEFORE_NAMESPACE();
namespace hwy {
namespace HWY_NAMESPACE {
namespace crc {

// CRC-64/XZ (a.k.a. CRC-64/GO-ECMA): reflected, poly 0x42F0E1EBA9EA3693,
// init and xor-out all-ones. check("123456789") == 0x995DC9BBDF1939FA.
namespace detail {

// Reflected polynomial (bit i holds the coefficient of x^(63-i)); the x^64 term
// is implicit.
constexpr uint64_t kPolyReflected = 0xC96C5795D7870F42ull;

// Reflected form of x^(n + 63) mod P: start from the reflected x^63 (bit 0) and
// apply one reflected CRC step (multiply the remainder by x, reduce) n times.
constexpr uint64_t RefXn63(unsigned n) {
  uint64_t r = 1ull;
  for (unsigned i = 0; i < n; ++i) {
    r = (r >> 1) ^ (kPolyReflected & (uint64_t{0} - (r & 1)));
  }
  return r;
}

// One byte of the reflected CRC, LSB-first.
HWY_INLINE uint64_t Byte(uint64_t crc, uint8_t byte) {
  crc ^= byte;
  for (int i = 0; i < 8; ++i) {
    crc = (crc >> 1) ^ (kPolyReflected & (uint64_t{0} - (crc & 1)));
  }
  return crc;
}

// Bit-at-a-time reflected CRC on a "raw" state (no init / xor-out applied).
HWY_INLINE uint64_t Bitwise(uint64_t crc, const uint8_t* data, size_t size) {
  for (size_t i = 0; i < size; ++i) crc = Byte(crc, data[i]);
  return crc;
}

struct Crc64Table {
  uint64_t entries[256];
};

HWY_INLINE constexpr Crc64Table MakeCrc64Table() {
  Crc64Table t{};
  for (uint64_t i = 0; i < 256; ++i) {
    uint64_t c = i;
    for (int b = 0; b < 8; ++b) {
      c = (c >> 1) ^ ((c & 1) ? kPolyReflected : 0);
    }
    t.entries[i] = c;
  }
  return t;
}

HWY_INLINE uint64_t TableFinalize(uint64_t state, const uint8_t* data,
                                  size_t size) {
  static constexpr Crc64Table kTable = MakeCrc64Table();
  for (size_t i = 0; i < size; ++i) {
    state = kTable.entries[(state ^ data[i]) & 0xFF] ^ (state >> 8);
  }
  return state;
}

#if HWY_TARGET != HWY_SCALAR

// Folds >= 16 bytes with 4x-unrolled CLMUL (or 512-bit VPCLMULQDQ on AVX3_DL+),
// then finishes with a 256-entry bytewise table. `state` is the raw running CRC
// (prev ^ xorout); it is folded in at the position of data[0].
HWY_INLINE uint64_t Fold(uint64_t state, const uint8_t* data, size_t size) {
  const Full128<uint64_t> d64;
  const Full128<uint8_t> d8;
  using V = VFromD<decltype(d64)>;

  // Fold-by-16. data[0..7] land in the low lane and are the more significant
  // half of the reflected polynomial, so the low lane is multiplied by
  // x^192 mod P and the high lane by x^128 mod P. CLMul on bit-reflected inputs
  // yields reflect(a*b*x), so the exponents drop by one to 191 and 127
  // (RefXn63 offsets 128 and 64).
  constexpr uint64_t k16_lo = RefXn63(128);
  constexpr uint64_t k16_hi = RefXn63(64);
  constexpr uint64_t k64_lo = RefXn63(512);
  constexpr uint64_t k64_hi = RefXn63(448);
  const V k16 = Dup128VecFromValues(d64, k16_lo, k16_hi);

  V acc0 = BitCast(d64, LoadU(d8, data));
#if HWY_IS_BIG_ENDIAN
  acc0 = ReverseLaneBytes(acc0);
#endif
  acc0 = Xor(acc0, Dup128VecFromValues(d64, state, 0));

  size_t pos = 16;

#if HWY_TARGET <= HWY_AVX3_DL
  if (size >= 256) {
    const Full512<uint64_t> d512;
    const Full512<uint8_t> d8_512;
    constexpr uint64_t k256_lo = RefXn63(2048);
    constexpr uint64_t k256_hi = RefXn63(1984);
    const auto k256 = Dup128VecFromValues(d512, k256_lo, k256_hi);
    const auto k64_512 = Dup128VecFromValues(d512, k64_lo, k64_hi);

    auto v0 = BitCast(d512, LoadU(d8_512, data));
    v0 = Xor(v0, InsertBlock<0>(Zero(d512), Dup128VecFromValues(d64, state, 0)));
    auto v1 = BitCast(d512, LoadU(d8_512, data + 64));
    auto v2 = BitCast(d512, LoadU(d8_512, data + 128));
    auto v3 = BitCast(d512, LoadU(d8_512, data + 192));
    pos = 256;
    for (; pos + 256 <= size; pos += 256) {
      const auto n0 = BitCast(d512, LoadU(d8_512, data + pos + 0));
      const auto n1 = BitCast(d512, LoadU(d8_512, data + pos + 64));
      const auto n2 = BitCast(d512, LoadU(d8_512, data + pos + 128));
      const auto n3 = BitCast(d512, LoadU(d8_512, data + pos + 192));
      v0 = Xor3(CLMulLower(v0, k256), CLMulUpper(v0, k256), n0);
      v1 = Xor3(CLMulLower(v1, k256), CLMulUpper(v1, k256), n1);
      v2 = Xor3(CLMulLower(v2, k256), CLMulUpper(v2, k256), n2);
      v3 = Xor3(CLMulLower(v3, k256), CLMulUpper(v3, k256), n3);
    }
    v0 = Xor3(CLMulLower(v0, k64_512), CLMulUpper(v0, k64_512), v1);
    v0 = Xor3(CLMulLower(v0, k64_512), CLMulUpper(v0, k64_512), v2);
    v0 = Xor3(CLMulLower(v0, k64_512), CLMulUpper(v0, k64_512), v3);
    for (; pos + 64 <= size; pos += 64) {
      const auto n = BitCast(d512, LoadU(d8_512, data + pos));
      v0 = Xor3(CLMulLower(v0, k64_512), CLMulUpper(v0, k64_512), n);
    }
    const Full256<uint64_t> d256;
    const auto lo256 = LowerHalf(d256, v0);
    const auto hi256 = UpperHalf(d256, v0);
    acc0 = LowerHalf(d64, lo256);
    acc0 = Xor3(CLMulLower(acc0, k16), CLMulUpper(acc0, k16),
                UpperHalf(d64, lo256));
    acc0 = Xor3(CLMulLower(acc0, k16), CLMulUpper(acc0, k16),
                LowerHalf(d64, hi256));
    acc0 = Xor3(CLMulLower(acc0, k16), CLMulUpper(acc0, k16),
                UpperHalf(d64, hi256));
  } else
#endif  // HWY_TARGET <= HWY_AVX3_DL
  if (size >= 64) {
    const V k64 = Dup128VecFromValues(d64, k64_lo, k64_hi);
    V acc1 = BitCast(d64, LoadU(d8, data + 16));
    V acc2 = BitCast(d64, LoadU(d8, data + 32));
    V acc3 = BitCast(d64, LoadU(d8, data + 48));
#if HWY_IS_BIG_ENDIAN
    acc1 = ReverseLaneBytes(acc1);
    acc2 = ReverseLaneBytes(acc2);
    acc3 = ReverseLaneBytes(acc3);
#endif
    pos = 64;
    for (; pos + 64 <= size; pos += 64) {
      V n0 = BitCast(d64, LoadU(d8, data + pos + 0));
      V n1 = BitCast(d64, LoadU(d8, data + pos + 16));
      V n2 = BitCast(d64, LoadU(d8, data + pos + 32));
      V n3 = BitCast(d64, LoadU(d8, data + pos + 48));
#if HWY_IS_BIG_ENDIAN
      n0 = ReverseLaneBytes(n0);
      n1 = ReverseLaneBytes(n1);
      n2 = ReverseLaneBytes(n2);
      n3 = ReverseLaneBytes(n3);
#endif
      acc0 = Xor3(CLMulLower(acc0, k64), CLMulUpper(acc0, k64), n0);
      acc1 = Xor3(CLMulLower(acc1, k64), CLMulUpper(acc1, k64), n1);
      acc2 = Xor3(CLMulLower(acc2, k64), CLMulUpper(acc2, k64), n2);
      acc3 = Xor3(CLMulLower(acc3, k64), CLMulUpper(acc3, k64), n3);
    }
    acc0 = Xor3(CLMulLower(acc0, k16), CLMulUpper(acc0, k16), acc1);
    acc0 = Xor3(CLMulLower(acc0, k16), CLMulUpper(acc0, k16), acc2);
    acc0 = Xor3(CLMulLower(acc0, k16), CLMulUpper(acc0, k16), acc3);
  }

  for (; pos + 16 <= size; pos += 16) {
    V next = BitCast(d64, LoadU(d8, data + pos));
#if HWY_IS_BIG_ENDIAN
    next = ReverseLaneBytes(next);
#endif
    acc0 = Xor3(CLMulLower(acc0, k16), CLMulUpper(acc0, k16), next);
  }

  // acc0 (reflected, 128-bit) is now congruent to the processed prefix mod P.
#if HWY_IS_BIG_ENDIAN
  acc0 = ReverseLaneBytes(acc0);
#endif
  uint8_t bytes[16];
  StoreU(BitCast(d8, acc0), d8, bytes);
  uint64_t crc = TableFinalize(0, bytes, 16);
  return TableFinalize(crc, data + pos, size - pos);
}

#endif  // HWY_TARGET != HWY_SCALAR

}  // namespace detail

// Streaming CRC-64/XZ. Pass 0 for `prev` to start; feed the previous return
// value back to continue over more data. Bit-identical on every target.
HWY_INLINE uint64_t Crc64Xz(const uint8_t* data, size_t size,
                            uint64_t prev = 0) {
  uint64_t state = ~prev;  // undo xor-out (init == xor-out == ~0)

#if HWY_TARGET != HWY_SCALAR
  if (size >= 16) {
    state = detail::Fold(state, data, size);
  } else {
    state = detail::TableFinalize(state, data, size);
  }
#else
  state = detail::TableFinalize(state, data, size);
#endif

  return ~state;
}

}  // namespace crc
}  // namespace HWY_NAMESPACE
}  // namespace hwy
HWY_AFTER_NAMESPACE();

#endif  // include guard
