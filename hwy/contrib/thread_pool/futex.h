// Copyright 2024 Google LLC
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

#ifndef HIGHWAY_HWY_CONTRIB_THREAD_POOL_FUTEX_H_
#define HIGHWAY_HWY_CONTRIB_THREAD_POOL_FUTEX_H_

// Keyed event (futex): kernel queue of blocked threads, identified by the
// address of an atomic u32. `BlockUntilDifferent` and `WakeAll` are
// process-private (do NOT use with shared-memory mappings); `FutexWaitOnce`,
// `FutexWaitUntilOnce`, `FutexWake`, and `FutexSwapOnce` accept
// `FutexScope::kShared` for cross-process shared memory (Linux).
//
// Futex equivalents: https://outerproduct.net/futex-dictionary.html; we
// support Linux/Emscripten/FreeBSD/OpenBSD/Apple/Windows and C++20
// std::atomic::wait, plus a NanoSleep fallback.

#include <stdint.h>
#include <time.h>

#include <algorithm>  // std::clamp
#include <atomic>
#include <climits>  // INT_MAX, LONG_MAX, LONG_MIN

#include "hwy/base.h"

#if HWY_OS_APPLE
#include <AvailabilityMacros.h>
// __ulock* were added in OS X 10.12 (Sierra, 2016).
#if MAC_OS_X_VERSION_MAX_ALLOWED < 101200 && !defined(HWY_DISABLE_FUTEX)
#define HWY_DISABLE_FUTEX
#endif
#endif  // HWY_OS_APPLE

#if HWY_OS_WIN
// Need to include <windows.h> on Windows, even if HWY_DISABLE_FUTEX is defined,
// since hwy::NanoSleep uses Windows API's that are defined in windows.h.
#ifndef NOMINMAX
#define NOMINMAX
#endif  // NOMINMAX
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif  // WIN32_LEAN_AND_MEAN
#include <windows.h>
#endif

#if HWY_ARCH_WASM
#include <emscripten/threading.h>
#include <math.h>  // INFINITY

#elif HWY_OS_LINUX
#include <errno.h>        // IWYU pragma: keep
#include <linux/futex.h>  // FUTEX_*
#include <pthread.h>
#include <sys/syscall.h>  // SYS_*
#include <unistd.h>
// Android may not declare these:
#ifndef SYS_futex
#ifdef __NR_futex
#define SYS_futex __NR_futex
#elif defined(SYS_futex_time64)  // 32-bit with 64-bit time_t (e.g. riscv32)
#define SYS_futex SYS_futex_time64
#define HWY_FUTEX_USES_TIME64 1
#elif defined(__NR_futex_time64)
#define SYS_futex __NR_futex_time64
#define HWY_FUTEX_USES_TIME64 1
#endif
#endif  // SYS_futex
#ifndef HWY_FUTEX_USES_TIME64
#if defined(SYS_futex_time64) && (SYS_futex == SYS_futex_time64)
#define HWY_FUTEX_USES_TIME64 1
#elif defined(__NR_futex_time64) && (SYS_futex == __NR_futex_time64)
#define HWY_FUTEX_USES_TIME64 1
#else
#define HWY_FUTEX_USES_TIME64 0
#endif
#endif  // HWY_FUTEX_USES_TIME64
#ifndef FUTEX_PRIVATE_FLAG
#define FUTEX_PRIVATE_FLAG 128
#endif
#ifndef FUTEX_WAIT_PRIVATE
#define FUTEX_WAIT_PRIVATE (FUTEX_WAIT | FUTEX_PRIVATE_FLAG)
#endif
#ifndef FUTEX_WAKE_PRIVATE
#define FUTEX_WAKE_PRIVATE (FUTEX_WAKE | FUTEX_PRIVATE_FLAG)
#endif
#ifndef FUTEX_WAIT_BITSET
#define FUTEX_WAIT_BITSET 9
#endif
#ifndef FUTEX_WAIT_BITSET_PRIVATE
#define FUTEX_WAIT_BITSET_PRIVATE (FUTEX_WAIT_BITSET | FUTEX_PRIVATE_FLAG)
#endif
#ifndef FUTEX_CLOCK_REALTIME
#define FUTEX_CLOCK_REALTIME 256
#endif
#ifndef FUTEX_BITSET_MATCH_ANY
#define FUTEX_BITSET_MATCH_ANY 0xffffffffU
#endif

#elif HWY_OS_FREEBSD && !defined(HWY_DISABLE_FUTEX)
#include <errno.h>
#include <sys/types.h>
#include <sys/umtx.h>

#elif HWY_OS_OPENBSD && !defined(HWY_DISABLE_FUTEX)
#include <sys/futex.h>
#include <sys/time.h>

#elif HWY_OS_APPLE && !defined(HWY_DISABLE_FUTEX)
// These are private APIs, so add an opt-out.
extern "C" {
int __ulock_wait(uint32_t op, void* address, uint64_t val, uint32_t max_us);
int __ulock_wake(uint32_t op, void* address, uint64_t zero);
}  // extern "C"
#define UL_COMPARE_AND_WAIT 1
#define ULF_WAKE_ALL 0x00000100

#elif HWY_OS_WIN && !defined(HWY_DISABLE_FUTEX)
// WakeByAddressAll requires Windows 8, so add an opt-out.
#if HWY_COMPILER_MSVC || HWY_COMPILER_CLANGCL
#pragma comment(lib, "synchronization.lib")
#endif

#elif HWY_CXX_LANG < 202002L  // NOT C++20, which has native support
#define HWY_FUTEX_SLEEP
#endif

namespace hwy {

// Attempts to pause for the specified nanoseconds, though the resolution is
// closer to 0.1 microseconds. Returns false if no wait happened. Thread-safe.
static inline bool NanoSleep(uint64_t ns) {
#if HWY_OS_WIN
  static thread_local HANDLE hTimer = nullptr;
  if (HWY_UNLIKELY(hTimer == nullptr)) {
    // Must be manual reset: auto-reset would immediately signal after the next
    // SetWaitableTimer.
    hTimer = CreateWaitableTimer(nullptr, TRUE, nullptr);
    if (hTimer == nullptr) return false;
  }

  // Negative means relative, in units of 100 ns.
  LARGE_INTEGER time;
  time.QuadPart = -static_cast<LONGLONG>(ns / 100);
  const LONG period = 0;  // signal once
  if (!SetWaitableTimer(hTimer, &time, period, nullptr, nullptr, FALSE)) {
    return false;
  }

  (void)WaitForSingleObject(hTimer, INFINITE);
  return true;
#else
  timespec duration;
  duration.tv_sec = static_cast<time_t>(ns / 1000000000);
  duration.tv_nsec = static_cast<decltype(duration.tv_nsec)>(ns % 1000000000);
  timespec remainder;
  // Repeat if interrupted by a signal. Note that the remainder may be rounded
  // up, which could cause an infinite loop if continually interrupted. Using
  // clock_nanosleep would work, but we'd have to get the current time. We
  // assume durations are short, and instead just cap the number of retries.
  for (int rep = 0; rep < 3; ++rep) {
    if (nanosleep(&duration, &remainder) == 0 || errno != EINTR) break;
    duration = remainder;
  }
  return true;
#endif
}

#if HWY_OS_LINUX && !HWY_ARCH_WASM
namespace detail {

// Low-level Linux SYS_futex wrappers returning >= 0 on success or -errno on
// error. Uses inlined raw syscalls on LP64 x86_64 and AArch64 (outside
// sanitizers) to avoid glibc syscall(3) call/variadic/TLS-errno overhead and
// preserve caller errno; falls back to libc syscall() elsewhere and under
// sanitizers.
#if !HWY_IS_SANITIZER && (defined(__GNUC__) || defined(__clang__)) && \
    !defined(__ILP32__) && defined(__x86_64__)
HWY_INLINE intptr_t FutexSyscall3(intptr_t a1, intptr_t a2, intptr_t a3) {
  intptr_t ret = SYS_futex;
  __asm__ volatile("syscall"
                   : "+a"(ret)
                   : "D"(a1), "S"(a2), "d"(a3)
                   : "rcx", "r11", "memory");
  return ret;
}

HWY_INLINE intptr_t FutexSyscall4(intptr_t a1, intptr_t a2, intptr_t a3,
                                  intptr_t a4) {
  intptr_t ret = SYS_futex;
  register intptr_t r10 __asm__("r10") = a4;
  __asm__ volatile("syscall"
                   : "+a"(ret)
                   : "D"(a1), "S"(a2), "d"(a3), "r"(r10)
                   : "rcx", "r11", "memory");
  return ret;
}

HWY_INLINE intptr_t FutexSyscall6(intptr_t a1, intptr_t a2, intptr_t a3,
                                  intptr_t a4, intptr_t a5, intptr_t a6) {
  intptr_t ret = SYS_futex;
  register intptr_t r10 __asm__("r10") = a4;
  register intptr_t r8 __asm__("r8") = a5;
  register intptr_t r9 __asm__("r9") = a6;
  __asm__ volatile("syscall"
                   : "+a"(ret)
                   : "D"(a1), "S"(a2), "d"(a3), "r"(r10), "r"(r8), "r"(r9)
                   : "rcx", "r11", "memory");
  return ret;
}
#elif !HWY_IS_SANITIZER && (defined(__GNUC__) || defined(__clang__)) && \
    !defined(__ILP32__) && defined(__aarch64__)
HWY_INLINE intptr_t FutexSyscall3(intptr_t a1, intptr_t a2, intptr_t a3) {
  register intptr_t x8 __asm__("x8") = SYS_futex;
  register intptr_t x0 __asm__("x0") = a1;
  register intptr_t x1 __asm__("x1") = a2;
  register intptr_t x2 __asm__("x2") = a3;
  __asm__ volatile("svc #0"
                   : "+r"(x0)
                   : "r"(x8), "r"(x1), "r"(x2)
                   : "memory", "cc");
  return x0;
}

HWY_INLINE intptr_t FutexSyscall4(intptr_t a1, intptr_t a2, intptr_t a3,
                                  intptr_t a4) {
  register intptr_t x8 __asm__("x8") = SYS_futex;
  register intptr_t x0 __asm__("x0") = a1;
  register intptr_t x1 __asm__("x1") = a2;
  register intptr_t x2 __asm__("x2") = a3;
  register intptr_t x3 __asm__("x3") = a4;
  __asm__ volatile("svc #0"
                   : "+r"(x0)
                   : "r"(x8), "r"(x1), "r"(x2), "r"(x3)
                   : "memory", "cc");
  return x0;
}

HWY_INLINE intptr_t FutexSyscall6(intptr_t a1, intptr_t a2, intptr_t a3,
                                  intptr_t a4, intptr_t a5, intptr_t a6) {
  register intptr_t x8 __asm__("x8") = SYS_futex;
  register intptr_t x0 __asm__("x0") = a1;
  register intptr_t x1 __asm__("x1") = a2;
  register intptr_t x2 __asm__("x2") = a3;
  register intptr_t x3 __asm__("x3") = a4;
  register intptr_t x4 __asm__("x4") = a5;
  register intptr_t x5 __asm__("x5") = a6;
  __asm__ volatile("svc #0"
                   : "+r"(x0)
                   : "r"(x8), "r"(x1), "r"(x2), "r"(x3), "r"(x4), "r"(x5)
                   : "memory", "cc");
  return x0;
}
#else
HWY_INLINE intptr_t FutexSyscall3(intptr_t a1, intptr_t a2, intptr_t a3) {
  const long ret =  // NOLINT(runtime/int)
      syscall(SYS_futex, a1, a2, a3, static_cast<intptr_t>(0),
              static_cast<intptr_t>(0), static_cast<intptr_t>(0));
  return HWY_UNLIKELY(ret < 0) ? -static_cast<intptr_t>(errno)
                               : static_cast<intptr_t>(ret);
}

HWY_INLINE intptr_t FutexSyscall4(intptr_t a1, intptr_t a2, intptr_t a3,
                                  intptr_t a4) {
  const long ret =  // NOLINT(runtime/int)
      syscall(SYS_futex, a1, a2, a3, a4, static_cast<intptr_t>(0),
              static_cast<intptr_t>(0));
  return HWY_UNLIKELY(ret < 0) ? -static_cast<intptr_t>(errno)
                               : static_cast<intptr_t>(ret);
}

HWY_INLINE intptr_t FutexSyscall6(intptr_t a1, intptr_t a2, intptr_t a3,
                                  intptr_t a4, intptr_t a5, intptr_t a6) {
  const long ret =  // NOLINT(runtime/int)
      syscall(SYS_futex, a1, a2, a3, a4, a5, a6);
  return HWY_UNLIKELY(ret < 0) ? -static_cast<intptr_t>(errno)
                               : static_cast<intptr_t>(ret);
}
#endif

}  // namespace detail
#endif  // HWY_OS_LINUX && !HWY_ARCH_WASM

// Waits until `current != prev` and returns the new value. May return
// immediately if `current` already changed, or after blocking and waking.
static inline uint32_t BlockUntilDifferent(
    const uint32_t prev, const std::atomic<uint32_t>& current) {
  const auto acq = std::memory_order_acquire;

#if HWY_ARCH_WASM
  // It is always safe to cast to void.
  volatile void* address =
      const_cast<volatile void*>(static_cast<const volatile void*>(&current));
  const double max_ms = INFINITY;
  for (;;) {
    const uint32_t next = current.load(acq);
    if (next != prev) return next;
    const int ret = emscripten_futex_wait(address, prev, max_ms);
    HWY_DASSERT(ret >= 0);
    (void)ret;
  }

#elif HWY_OS_LINUX
  // Safe to cast because std::atomic is a standard layout type.
  const intptr_t address = reinterpret_cast<intptr_t>(&current);
  // _PRIVATE requires this only be used in the same process, and avoids
  // virtual->physical lookups and atomic reference counting.
  const int op = FUTEX_WAIT_PRIVATE;
  const intptr_t val = static_cast<intptr_t>(static_cast<uintptr_t>(prev));
  for (;;) {
    const uint32_t next = current.load(acq);
    if (next != prev) return next;
    // timeout=0 (null): wait indefinitely; may still return -EINTR if
    // interrupted by a signal handler installed without SA_RESTART.
    const intptr_t ret = detail::FutexSyscall4(address, op, val, 0);
    HWY_DASSERT(ret == 0 || ret == -EAGAIN || ret == -EINTR);
    (void)ret;
  }

#elif HWY_OS_FREEBSD && !defined(HWY_DISABLE_FUTEX)
  // _umtx_op with UMTX_OP_WAIT_UINT_PRIVATE: process-private futex on FreeBSD.
  void* address = const_cast<void*>(static_cast<const void*>(&current));
  for (;;) {
    const uint32_t next = current.load(acq);
    if (next != prev) return next;
    const int ret = _umtx_op(address, UMTX_OP_WAIT_UINT_PRIVATE,
                             static_cast<u_long>(prev), nullptr, nullptr);
    if (ret == -1) {
      HWY_DASSERT(errno == EAGAIN || errno == EINTR);
    }
  }

#elif HWY_OS_OPENBSD && !defined(HWY_DISABLE_FUTEX)
  // Safe to cast because std::atomic is a standard layout type.
  volatile uint32_t* address = const_cast<volatile uint32_t*>(
      reinterpret_cast<const volatile uint32_t*>(&current));
  // _PRIVATE requires this only be used in the same process, and avoids
  // virtual->physical lookups.
  const int op = FUTEX_WAIT_PRIVATE;
  for (;;) {
    const uint32_t next = current.load(acq);
    if (next != prev) return next;
    // timeout=nullptr means wait indefinitely.
    const int ret =
        futex(address, op, static_cast<int>(prev), nullptr, nullptr);
    if (ret == -1) {
      HWY_DASSERT(errno == EAGAIN || errno == EINTR || errno == ECANCELED);
    }
  }

#elif HWY_OS_WIN && !defined(HWY_DISABLE_FUTEX)
  // It is always safe to cast to void.
  volatile void* address =
      const_cast<volatile void*>(static_cast<const volatile void*>(&current));
  // API is not const-correct, but only loads from the pointer.
  PVOID pprev = const_cast<void*>(static_cast<const void*>(&prev));
  const DWORD max_ms = INFINITE;
  for (;;) {
    const uint32_t next = current.load(acq);
    if (next != prev) return next;
    const BOOL ok = WaitOnAddress(address, pprev, sizeof(prev), max_ms);
    HWY_DASSERT(ok);
    (void)ok;
  }

#elif HWY_OS_APPLE && !defined(HWY_DISABLE_FUTEX)
  // It is always safe to cast to void.
  void* address = const_cast<void*>(static_cast<const void*>(&current));
  for (;;) {
    const uint32_t next = current.load(acq);
    if (next != prev) return next;
    __ulock_wait(UL_COMPARE_AND_WAIT, address, prev, 0);
  }

#elif defined(HWY_FUTEX_SLEEP)
  for (;;) {
    const uint32_t next = current.load(acq);
    if (next != prev) return next;
    NanoSleep(2000);
  }

#elif HWY_CXX_LANG >= 202002L
  current.wait(prev, acq);  // No spurious wakeup.
  const uint32_t next = current.load(acq);
  HWY_DASSERT(next != prev);
  return next;

#else
#error "Logic error, should have reached HWY_FUTEX_SLEEP"
#endif  // HWY_OS_*
}  // BlockUntilDifferent

// Wakes all threads, if any, that are waiting because they called
// `BlockUntilDifferent` with the same `current`.
static inline void WakeAll(std::atomic<uint32_t>& current) {
#if HWY_ARCH_WASM
  // It is always safe to cast to void.
  volatile void* address = static_cast<volatile void*>(&current);
  const int max_to_wake = INT_MAX;  // actually signed
  const int ret = emscripten_futex_wake(address, max_to_wake);
  HWY_DASSERT(ret >= 0);
  (void)ret;

#elif HWY_OS_LINUX
  // Safe to cast because std::atomic is a standard layout type.
  const intptr_t address = reinterpret_cast<intptr_t>(&current);
  const int max_to_wake = INT_MAX;  // actually signed
  const intptr_t ret =
      detail::FutexSyscall3(address, FUTEX_WAKE_PRIVATE, max_to_wake);
  HWY_DASSERT(ret >= 0);  // number woken
  (void)ret;

#elif HWY_OS_FREEBSD && !defined(HWY_DISABLE_FUTEX)
  void* address = static_cast<void*>(&current);
  const int ret =
      _umtx_op(address, UMTX_OP_WAKE_PRIVATE, INT_MAX, nullptr, nullptr);
  HWY_DASSERT(ret >= 0);
  (void)ret;

#elif HWY_OS_OPENBSD && !defined(HWY_DISABLE_FUTEX)
  // Safe to cast because std::atomic is a standard layout type.
  volatile uint32_t* address = reinterpret_cast<volatile uint32_t*>(&current);
  const int max_to_wake = INT_MAX;  // actually signed
  const int ret =
      futex(address, FUTEX_WAKE_PRIVATE, max_to_wake, nullptr, nullptr);
  HWY_DASSERT(ret >= 0);  // number woken
  (void)ret;

#elif HWY_OS_WIN && !defined(HWY_DISABLE_FUTEX)
  // It is always safe to cast to void.
  void* address = static_cast<void*>(&current);
  WakeByAddressAll(address);

#elif HWY_OS_APPLE && !defined(HWY_DISABLE_FUTEX)
  // It is always safe to cast to void.
  void* address = static_cast<void*>(&current);
  __ulock_wake(UL_COMPARE_AND_WAIT | ULF_WAKE_ALL, address, 0);

#elif defined(HWY_FUTEX_SLEEP)
  // NanoSleep loop does not require wakeup.
  (void)current;
#elif HWY_CXX_LANG >= 202002L
  current.notify_all();

#else
#error "Logic error, should have reached HWY_FUTEX_SLEEP"
#endif
}  // WakeAll

// Scope of a futex address: process-private (faster, same address space only)
// or shared across processes (e.g., memfd / MAP_SHARED).
enum class FutexScope : uint8_t { kPrivate, kShared };

// Clock domain for absolute futex deadlines (`FutexWaitUntilOnce`).
enum class FutexClock : uint8_t {
  kMonotonic,  // CLOCK_MONOTONIC (immune to wall-clock adjustments)
  kRealtime,   // CLOCK_REALTIME (FUTEX_CLOCK_REALTIME)
};

// Outcome of a single `FutexWaitOnce`, `FutexWaitUntilOnce`, or `FutexSwapOnce`
// syscall.
enum class FutexWaitStatus : uint8_t {
  kChanged,      // Woken or word != expected (EAGAIN); caller must re-check.
  kTimedOut,     // Timeout / deadline expired (ETIMEDOUT).
  kInterrupted,  // Interrupted by signal (EINTR).
  kUnsupported,  // Operation not supported on this OS/kernel (ENOSYS).
  kError,        // Unexpected OS error.
};

#if HWY_OS_LINUX
namespace detail {
#if HWY_FUTEX_USES_TIME64 || (defined(__x86_64__) && defined(__ILP32__))
using FutexTimespec = struct timespec;

static inline const FutexTimespec* ToFutexTimespec(
    const struct timespec* userspace_ts, FutexTimespec* /*futex_ts*/) {
  return userspace_ts;
}
#else
// Matches the Linux SYS_futex kernel ABI (old_timespec32 on 32-bit, timespec
// on 64-bit), even when userspace uses 64-bit time_t (glibc _TIME_BITS=64 or
// musl >= 1.2).
struct FutexTimespec {
  long tv_sec;   // NOLINT(runtime/int)
  long tv_nsec;  // NOLINT(runtime/int)
};

enum class FutexTimeConv : uint8_t { kDirect, kNarrow };

template <FutexTimeConv>
struct FutexTimeSec {
  template <typename T>
  static long Convert(T sec) {      // NOLINT(runtime/int)
    return static_cast<long>(sec);  // NOLINT(runtime/int)
  }
};

template <>
struct FutexTimeSec<FutexTimeConv::kNarrow> {
  template <typename T>
  static long Convert(T sec) {  // NOLINT(runtime/int)
    return static_cast<long>(   // NOLINT(runtime/int)
        std::clamp(sec, static_cast<T>(LONG_MIN), static_cast<T>(LONG_MAX)));
  }
};

static inline const FutexTimespec* ToFutexTimespec(
    const struct timespec* userspace_ts, FutexTimespec* futex_ts) {
  if (userspace_ts == nullptr) return nullptr;
  constexpr FutexTimeConv kConv =
      sizeof(userspace_ts->tv_sec) > sizeof(futex_ts->tv_sec)
          ? FutexTimeConv::kNarrow
          : FutexTimeConv::kDirect;
  futex_ts->tv_sec = FutexTimeSec<kConv>::Convert(userspace_ts->tv_sec);
  if (userspace_ts->tv_nsec < 0 || userspace_ts->tv_nsec >= 1000000000) {
    // Preserve invalid tv_nsec without truncation wrapping into valid range.
    futex_ts->tv_nsec = -1;
  } else {
    futex_ts->tv_nsec =
        static_cast<long>(userspace_ts->tv_nsec);  // NOLINT(runtime/int)
  }
  return futex_ts;
}
#endif
#undef HWY_FUTEX_USES_TIME64

static inline FutexWaitStatus FutexRetToWaitStatus(intptr_t ret) {
  if (ret == 0 || ret == -EAGAIN) return FutexWaitStatus::kChanged;
  if (ret == -ETIMEDOUT) return FutexWaitStatus::kTimedOut;
  if (ret == -EINTR) return FutexWaitStatus::kInterrupted;
  if (ret == -ENOSYS) return FutexWaitStatus::kUnsupported;
  return FutexWaitStatus::kError;
}
}  // namespace detail
#endif  // HWY_OS_LINUX

// Returns the Linux futex operation number for an atomic wake+wait swap in
// `scope`, or 0 when unavailable in this build.
static inline int FutexSwapOp(FutexScope scope) {
  int op = 0;
  (void)scope;
  // Placeholder for internal futex swap op. Do not remove.
  return op;
}

// Probes once whether the running kernel supports `FutexSwapOnce` for `scope`.
// Uses a mismatched expected value on a local word with no waiters, so it can
// neither block nor wake any thread.
static inline bool ProbeFutexSwap(FutexScope scope) {
#if HWY_OS_LINUX
  const int op = FutexSwapOp(scope);
  if (op == 0) return false;
  std::atomic<uint32_t> dummy{0};
  const intptr_t addr = reinterpret_cast<intptr_t>(&dummy);
  return detail::FutexSyscall6(addr, op, 1, 0, addr, 0) == -EAGAIN;
#else
  (void)scope;
  return false;
#endif
}

// Performs a single futex wait on `current == expected` in `scope`, with an
// optional relative `rel_timeout` (nullptr = no timeout). Does not loop on
// spurious wakeups or EINTR; callers must re-check their condition.
static inline FutexWaitStatus FutexWaitOnce(
    const std::atomic<uint32_t>& current, uint32_t expected, FutexScope scope,
    const struct timespec* rel_timeout = nullptr) {
  if (current.load(std::memory_order_acquire) != expected) {
    return FutexWaitStatus::kChanged;
  }
#if HWY_OS_LINUX
  const intptr_t addr = reinterpret_cast<intptr_t>(&current);
  const int op =
      scope == FutexScope::kPrivate ? FUTEX_WAIT_PRIVATE : FUTEX_WAIT;
  const intptr_t val = static_cast<intptr_t>(static_cast<uintptr_t>(expected));
  detail::FutexTimespec ts;
  const intptr_t ts_ptr =
      reinterpret_cast<intptr_t>(detail::ToFutexTimespec(rel_timeout, &ts));
  return detail::FutexRetToWaitStatus(
      detail::FutexSyscall4(addr, op, val, ts_ptr));
#else
  (void)scope;
  (void)rel_timeout;
  return FutexWaitStatus::kUnsupported;
#endif
}

// Performs a single futex wait on `current == expected` in `scope`, with an
// optional absolute deadline `abs_deadline` in `clock` (nullptr = no timeout).
// Uses `FUTEX_WAIT_BITSET` (`FUTEX_BITSET_MATCH_ANY`) on Linux so retrying on
// `kInterrupted` (EINTR) or spurious wakeups does not drift or re-read the
// clock. Defaults to `FutexClock::kMonotonic` so wall-clock adjustments cannot
// affect deadlines. Note: `FutexSwapOnce` only supports relative timeouts.
static inline FutexWaitStatus FutexWaitUntilOnce(
    const std::atomic<uint32_t>& current, uint32_t expected, FutexScope scope,
    const struct timespec* abs_deadline,
    FutexClock clock = FutexClock::kMonotonic) {
  if (current.load(std::memory_order_acquire) != expected) {
    return FutexWaitStatus::kChanged;
  }
#if HWY_OS_LINUX
  const intptr_t addr = reinterpret_cast<intptr_t>(&current);
  const intptr_t val = static_cast<intptr_t>(static_cast<uintptr_t>(expected));
  if (abs_deadline == nullptr) {
    const int op =
        scope == FutexScope::kPrivate ? FUTEX_WAIT_PRIVATE : FUTEX_WAIT;
    return detail::FutexRetToWaitStatus(
        detail::FutexSyscall4(addr, op, val, 0));
  }
  int op = scope == FutexScope::kPrivate ? FUTEX_WAIT_BITSET_PRIVATE
                                         : FUTEX_WAIT_BITSET;
  if (clock == FutexClock::kRealtime) op |= FUTEX_CLOCK_REALTIME;
  detail::FutexTimespec ts;
  const intptr_t ts_ptr =
      reinterpret_cast<intptr_t>(detail::ToFutexTimespec(abs_deadline, &ts));
  const intptr_t mask = static_cast<intptr_t>(
      static_cast<uintptr_t>(uint32_t{FUTEX_BITSET_MATCH_ANY}));
  return detail::FutexRetToWaitStatus(
      detail::FutexSyscall6(addr, op, val, ts_ptr, 0, mask));
#else
  (void)scope;
  (void)abs_deadline;
  (void)clock;
  return FutexWaitStatus::kUnsupported;
#endif
}

// Wakes up to `max_to_wake` threads waiting on `current` in `scope`.
// Returns the number of woken threads (>= 0), or < 0 on failure / unsupported
// OS (-errno on Linux).
static inline int FutexWake(std::atomic<uint32_t>& current, FutexScope scope,
                            int max_to_wake = 1) {
#if HWY_OS_LINUX
  if (max_to_wake == 0) return 0;
  if (max_to_wake < 0) return -EINVAL;
  const intptr_t addr = reinterpret_cast<intptr_t>(&current);
  const int op =
      scope == FutexScope::kPrivate ? FUTEX_WAKE_PRIVATE : FUTEX_WAKE;
  return static_cast<int>(detail::FutexSyscall3(addr, op, max_to_wake));
#else
  (void)current;
  (void)scope;
  (void)max_to_wake;
  return -1;
#endif
}

// Atomically wakes one waiter on `wake_word` and waits on `wait_word ==
// expected` in `scope` with an optional relative `rel_timeout` (absolute
// deadlines are not supported by the swap syscall). Always invokes the swap
// syscall (never silently falls back to wake+wait, and never skips waking
// `wake_word` even if `wait_word != expected`).
static inline FutexWaitStatus FutexSwapOnce(
    const std::atomic<uint32_t>& wait_word, uint32_t expected,
    std::atomic<uint32_t>& wake_word, FutexScope scope,
    const struct timespec* rel_timeout = nullptr) {
#if HWY_OS_LINUX
  const int op = FutexSwapOp(scope);
  if (op == 0) return FutexWaitStatus::kUnsupported;
  const intptr_t wait_addr = reinterpret_cast<intptr_t>(&wait_word);
  const intptr_t wake_addr = reinterpret_cast<intptr_t>(&wake_word);
  const intptr_t val = static_cast<intptr_t>(static_cast<uintptr_t>(expected));
  detail::FutexTimespec ts;
  const intptr_t ts_ptr =
      reinterpret_cast<intptr_t>(detail::ToFutexTimespec(rel_timeout, &ts));
  return detail::FutexRetToWaitStatus(
      detail::FutexSyscall6(wait_addr, op, val, ts_ptr, wake_addr, 0));
#else
  (void)wait_word;
  (void)expected;
  (void)wake_word;
  (void)scope;
  (void)rel_timeout;
  return FutexWaitStatus::kUnsupported;
#endif
}

}  // namespace hwy

#endif  // HIGHWAY_HWY_CONTRIB_THREAD_POOL_FUTEX_H_
