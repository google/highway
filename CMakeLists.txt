# Copyright 2019 Google LLC
# Copyright 2024 Arm Limited and/or its affiliates <open-source-office@arm.com>
# SPDX-License-Identifier: Apache-2.0
# SPDX-License-Identifier: BSD-3-Clause
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

cmake_minimum_required(VERSION 3.10)

# Set PIE flags for POSITION_INDEPENDENT_CODE targets, added in 3.14.
if(POLICY CMP0083)
  cmake_policy(SET CMP0083 NEW)
endif()

# Workaround for 3.19 raising error 'IMPORTED_LOCATION not set for imported
# target "GTest::gtest_main"'.
if(POLICY CMP0111)
  cmake_policy(SET CMP0111 OLD)
endif()

# Starting with GCC-13, we want to make sure to remove gnu extension (ie.
# explicit -std=c++17 instead of implicit `gnu++17`)
# Without this cmake property, CMAKE_CXX_EXTENSIONS=OFF was not properly
# considered
if(POLICY CMP0128)
  cmake_policy(SET CMP0128 NEW)
endif()

project(hwy VERSION 1.4.0)  # Keep in sync with base_c.h version
# `hwy` is lowercase to handle find_package() in Config mode:
set(namespace "${PROJECT_NAME}::")

# Directly define the ABI version from the cmake project() version values:
set(LIBRARY_VERSION "${hwy_VERSION}")
set(LIBRARY_SOVERSION ${hwy_VERSION_MAJOR})

set(CMAKE_CXX_EXTENSIONS OFF)

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")
# Search for Atomics implementation:
find_package(Atomics REQUIRED)

# Enabled PIE binaries by default if supported.
include(CheckPIESupported OPTIONAL RESULT_VARIABLE CHECK_PIE_SUPPORTED)
if(CHECK_PIE_SUPPORTED)
  check_pie_supported(LANGUAGES CXX)
  if(CMAKE_CXX_LINK_PIE_SUPPORTED)
    set(CMAKE_POSITION_INDEPENDENT_CODE TRUE)
  endif()
endif()

include(GNUInstallDirs)

if (NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE RelWithDebInfo)
endif()

# The following is only required with GCC < 6.1.0 or CLANG < 16.0
set(HWY_CMAKE_ARM7 OFF CACHE BOOL "Set copts for Armv7 with NEON (requires vfpv4)?")

# This must be set on 32-bit x86 with GCC < 13.1, otherwise math_test will be
# skipped. For GCC 13.1+, you can also build with -fexcess-precision=standard.
set(HWY_CMAKE_SSE2 OFF CACHE BOOL "Set SSE2 as baseline for 32-bit x86?")

# Currently this will compile the entire codebase with `-march=rv<XLEN>gcv1p0`,
# unless -march is already present in CMAKE_C_FLAGS or CMAKE_CXX_FLAGS:
set(HWY_CMAKE_RVV ON CACHE BOOL "Set copts for RISCV with RVV?")

# Unconditionally adding -Werror risks breaking the build when new warnings
# arise due to compiler/platform changes. Enable this in CI/tests.
set(HWY_WARNINGS_ARE_ERRORS OFF CACHE BOOL "Add -Werror flag?")

# Experimental support for header-only builds
set(HWY_CMAKE_HEADER_ONLY OFF CACHE BOOL "Change to header-only?")

set(HWY_ENABLE_CONTRIB ON CACHE BOOL "Include contrib/")
set(HWY_ENABLE_EXAMPLES ON CACHE BOOL "Build examples")
set(HWY_ENABLE_INSTALL ON CACHE BOOL "Install library")
set(HWY_ENABLE_IO ON CACHE BOOL "Build the hwy_io file I/O library")
set(HWY_ENABLE_TESTS ON CACHE BOOL "Enable HWY tests")

# CMake 3.21 introduces PROJECT_IS_TOP_LEVEL / <PROJECT-NAME>_IS_TOP_LEVEL
if(NOT DEFINED PROJECT_IS_TOP_LEVEL OR NOT DEFINED ${PROJECT_NAME}_IS_TOP_LEVEL)
  set(PROJECT_IS_TOP_LEVEL ${CMAKE_SOURCE_DIR} STREQUAL ${CMAKE_CURRENT_SOURCE_DIR})
  set(${PROJECT_NAME}_IS_TOP_LEVEL ${PROJECT_IS_TOP_LEVEL})
endif()

set(HWY_ENABLE_LIST_TARGETS ${PROJECT_IS_TOP_LEVEL} CACHE BOOL "Build hwy_list_targets")

if (MSVC)
set(HWY_TEST_STANDALONE ON CACHE BOOL "Disable use of googletest")
else()
set(HWY_TEST_STANDALONE OFF CACHE BOOL "Disable use of googletest")
endif()

if (NOT DEFINED CMAKE_CXX_STANDARD)
  if ("cxx_std_17" IN_LIST CMAKE_CXX_COMPILE_FEATURES)
    set(HWY_CXX_STD_TGT_COMPILE_FEATURE cxx_std_17)
  else()
    message(WARNING "cxx_std_17 not found in CMAKE_CXX_COMPILE_FEATURES but vqsort requires C++17")
    set(HWY_CXX_STD_TGT_COMPILE_FEATURE cxx_std_14)
  endif()
else()
  if (CMAKE_CXX_STANDARD GREATER_EQUAL 17 AND CMAKE_CXX_STANDARD LESS 98)
    set(HWY_CXX_STD_TGT_COMPILE_FEATURE cxx_std_17)
  else()
    message(WARNING "CMAKE_CXX_STANDARD < 17 but vqsort requires C++17")
    set(HWY_CXX_STD_TGT_COMPILE_FEATURE cxx_std_14)
  endif()
endif()

include(CheckCXXSourceCompiles)
check_cxx_source_compiles(
   "int main() {
      #if !defined(__EMSCRIPTEN__)
      static_assert(false, \"__EMSCRIPTEN__ is not defined\");
      #endif
      return 0;
    }"
  HWY_EMSCRIPTEN
)

check_cxx_source_compiles(
   "int main() {
      #if !defined(__riscv)
      static_assert(false, \"__riscv is not defined\");
      #endif
      return 0;
    }"
  HWY_RISCV
)

if (WIN32)
  set (ORIG_CMAKE_REQUIRED_LIBRARIES ${CMAKE_REQUIRED_LIBRARIES})
  set (CMAKE_REQUIRED_LIBRARIES synchronization)
  check_cxx_source_compiles(
    "#ifndef NOMINMAX
     #define NOMINMAX
     #endif

     #include <windows.h>

     int main() {
       unsigned val1 = 0u;
       unsigned val2 = 1u;
       WaitOnAddress(&val1, &val2, sizeof(unsigned), 1);
       WakeByAddressAll(&val1);
       WakeByAddressSingle(&val1);
       return 0;
     }"
  HWY_HAVE_WIN32_SYNCHRONIZATION_LIB)
  set (CMAKE_REQUIRED_LIBRARIES ${ORIG_CMAKE_REQUIRED_LIBRARIES})
else()
  set (HWY_HAVE_WIN32_SYNCHRONIZATION_LIB OFF)
endif ()

if (HWY_HAVE_WIN32_SYNCHRONIZATION_LIB OR NOT WIN32)
  set (HWY_DISABLE_FUTEX OFF CACHE BOOL "Disable futex for thread_pool")
else()
  # Force HWY_DISABLE_FUTEX to ON if compiling for Win32 and
  # libsynchronization.a or synchronization.lib is not available
  set (HWY_DISABLE_FUTEX ON CACHE BOOL "Disable futex for thread_pool" FORCE)
endif()

find_package(Threads)

if (NOT Threads_FOUND AND HWY_ENABLE_CONTRIB)
  message(FATAL_ERROR "Threads must be available if HWY_ENABLE_CONTRIB is ON")
endif()

if(Threads_FOUND)
  if(THREADS_HAVE_PTHREAD_ARG)
    set(HWY_THREAD_FLAGS "-pthread")
  else()
    set(HWY_THREAD_FLAGS "")
  endif()

  if(CMAKE_THREAD_LIBS_INIT)
    set(HWY_THREAD_LIBS ${CMAKE_THREAD_LIBS_INIT})
  else()
    set(HWY_THREAD_LIBS "")
  endif()
else()
  set(HWY_THREAD_FLAGS "")
  set(HWY_THREAD_LIBS "")
endif()

if (HWY_RISCV OR CMAKE_CXX_COMPILER_ARCHITECTURE_ID MATCHES "RISCV32|RISCV64|RISCV128" OR CMAKE_SYSTEM_PROCESSOR MATCHES "riscv32|riscv64|riscv128")
  include(CheckCSourceCompiles)
  check_c_source_compiles("
  #if __riscv_xlen == 64
  int main() { return 0; }
  #else
  #error Not RISCV-64
  #endif
  " IS_RISCV_XLEN_64)

  check_c_source_compiles("
  #if __riscv_xlen == 32
  int main() { return 0; }
  #else
  #error Not RISCV-32
  #endif
  " IS_RISCV_XLEN_32)

  if(IS_RISCV_XLEN_32)
    set(RISCV_XLEN 32)
  elseif(IS_RISCV_XLEN_64)
    set(RISCV_XLEN 64)
  else()
    message(WARNING "Unable to determine RISC-V XLEN")
  endif()
endif()

if (HWY_ENABLE_CONTRIB)
# Glob all the traits so we don't need to modify this file when adding
# additional special cases.
file(GLOB HWY_CONTRIB_SOURCES "hwy/contrib/sort/vqsort_*.cc"
                              "hwy/contrib/sort/vqargsort_*.cc")
list(APPEND HWY_CONTRIB_SOURCES
    hwy/contrib/base64/base64-inl.h
    hwy/contrib/bit_pack/bit_pack-inl.h
    hwy/contrib/coder/range_coder.cc
    hwy/contrib/coder/range_coder.h
    hwy/contrib/coder/range_coder-inl.h
    hwy/contrib/crc/crc-inl.h
    hwy/contrib/dot/dot-inl.h
    hwy/contrib/iguana/ans.cc
    hwy/contrib/iguana/ans.h
    hwy/contrib/iguana/ans_detail.h
    hwy/contrib/iguana/ans-inl.h
    hwy/contrib/iguana/iguana.cc
    hwy/contrib/iguana/iguana.h
    hwy/contrib/iguana/iguana_detail.h
    hwy/contrib/iguana/iguana-inl.h
    hwy/contrib/hash/hash-inl.h
    hwy/contrib/hash/highwayhash-inl.h
    hwy/contrib/hash/lemac.h
    hwy/contrib/hash/lemac-inl.h
    hwy/contrib/hash/phast.cc
    hwy/contrib/hash/phast.h
    hwy/contrib/hash/phast-inl.h
    hwy/contrib/hash/shardmul.cc
    hwy/contrib/hash/shardmul.h
    hwy/contrib/hash/shardmul-inl.h
    hwy/contrib/hash/cuckoo2x2.cc
    hwy/contrib/hash/cuckoo2x2.h
    hwy/contrib/hash/cuckoo2x2-inl.h
    hwy/contrib/image/image.cc
    hwy/contrib/image/image.h
    hwy/contrib/math/f16_math-inl.h
    hwy/contrib/math/fast_math-inl.h
    hwy/contrib/intdiv/intdiv-inl.h
    hwy/contrib/math/fp_arith-inl.h
    hwy/contrib/math/float_manip-inl.h
    hwy/contrib/math/math-inl.h
    hwy/contrib/matvec/matvec-inl.h
    hwy/contrib/random/random-inl.h
    hwy/contrib/sort/order.h
    hwy/contrib/sort/shared-inl.h
    hwy/contrib/sort/sorting_networks-inl.h
    hwy/contrib/sort/traits-inl.h
    hwy/contrib/sort/traits128-inl.h
    hwy/contrib/sort/vqargsort-inl.h
    hwy/contrib/sort/vqargsort.cc
    hwy/contrib/sort/vqargsort.h
    hwy/contrib/sort/vqsort-inl.h
    hwy/contrib/sort/vqsort.cc
    hwy/contrib/sort/vqsort.h
    hwy/contrib/thread_pool/futex.h
    hwy/contrib/thread_pool/spin.h
    hwy/contrib/thread_pool/thread_pool.cc
    hwy/contrib/thread_pool/thread_pool.h
    hwy/contrib/thread_pool/topology.cc
    hwy/contrib/thread_pool/topology.h
    hwy/contrib/algo/copy-inl.h
    hwy/contrib/algo/count-inl.h
    hwy/contrib/algo/find-inl.h
    hwy/contrib/algo/is_sorted-inl.h
    hwy/contrib/algo/minmax-inl.h
    hwy/contrib/algo/transform-inl.h
    hwy/contrib/unroller/unroller-inl.h
)
endif()  # HWY_ENABLE_CONTRIB

set(HWY_SOURCES
    hwy/abort.h
    hwy/aligned_allocator.h
    hwy/auto_tune.h
    hwy/base.h
    hwy/base_c.h
    hwy/bit_set.h
    hwy/cache_control.h
    hwy/detect_compiler_arch.h  # private
    hwy/detect_targets.h  # private
    hwy/detect_targets_impl.h
    hwy/foreach_target.h
    hwy/highway_export.h
    hwy/highway.h
    hwy/nanobenchmark.h
    hwy/ops/arm_neon-inl.h
    hwy/ops/arm_sve-inl.h
    hwy/ops/emu128-inl.h
    hwy/ops/generic_ops-inl.h
    hwy/ops/inside-inl.h
    hwy/ops/loongarch_lsx-inl.h
    hwy/ops/loongarch_lasx-inl.h
    hwy/ops/ppc_vsx-inl.h
    hwy/ops/rvv-inl.h
    hwy/ops/scalar-inl.h
    hwy/ops/set_macros-inl.h
    hwy/ops/shared-inl.h
    hwy/ops/wasm_128-inl.h
    hwy/ops/wasm_256-inl.h
    hwy/ops/x86_128-inl.h
    hwy/ops/x86_256-inl.h
    hwy/ops/x86_512-inl.h
    hwy/ops/x86_avx3-inl.h
    hwy/per_target.h
    hwy/print-inl.h
    hwy/print.h
    hwy/profiler.h
    hwy/robust_statistics.h
    hwy/stats.h
    hwy/status.h
    hwy/targets.h
    hwy/timer-inl.h
    hwy/timer.h
    hwy/os_rng.h
    hwy/x86_cpuid.h
)

if (NOT HWY_CMAKE_HEADER_ONLY)
  list(APPEND HWY_SOURCES
    hwy/abort.cc
    hwy/aligned_allocator.cc
    hwy/nanobenchmark.cc
    hwy/os_rng.cc
    hwy/per_target.cc
    hwy/print.cc
    hwy/profiler.cc
    hwy/stats.cc
    hwy/targets.cc
    hwy/timer.cc
  )
endif()

# Separate library so that users of core hwy do not pull in file I/O.
set(HWY_IO_SOURCES
    hwy/io/file.cc
    hwy/io/file.h
    hwy/io/file_system.cc
    hwy/io/file_system.h
    hwy/io/file_util.cc
    hwy/io/file_util.h
    hwy/io/file_view.cc
    hwy/io/file_view.h
    hwy/io/io_batch.cc
    hwy/io/io_batch.h
    hwy/io/io_internal.h
    hwy/io/io_span.h
    hwy/io/memory_file.cc
    hwy/io/memory_file.h
    hwy/io/path.cc
    hwy/io/path.h
    hwy/io/posix_file.cc
    hwy/io/stream_file.cc
    hwy/io/stream_file.h
    hwy/io/windows_file.cc
)

set(HWY_TEST_SOURCES
    hwy/tests/hwy_gtest.h
    hwy/tests/test_util-inl.h
    hwy/tests/test_util.cc
    hwy/tests/test_util.h
)

if (MSVC)
  set(HWY_FLAGS
    # fix build error C1128 in blockwise*_test & arithmetic_test
    /bigobj

    # Warnings
    /W4
    # Disable some W4 warnings.  Enable them individually after they are cleaned up.
    /wd4100
    /wd4127
    /wd4324
    /wd4456
    /wd4701
    /wd4702
    /wd4723

    # CMake automatically adds exception handling flags.  Remove them.
    /GR-
    /EHs-c-
    # Disable exceptions in STL code.
    -D_HAS_EXCEPTIONS=0
  )

  # This adds extra warnings for the clang-cl compiler on Windows.
  # This is the same as the sections in the else part.
  # These could be refactored.
  if (${CMAKE_CXX_COMPILER_ID} MATCHES "Clang")
    list(APPEND HWY_FLAGS
      # These are not included in Wall nor Wextra:
      -Wconversion
      -Wsign-conversion
      -Wvla
      -Wnon-virtual-dtor

      -Wfloat-overflow-conversion
      -Wfloat-zero-conversion
      -Wfor-loop-analysis
      -Wgnu-redeclared-enum
      -Winfinite-recursion
      -Wself-assign
      -Wstring-conversion
      -Wtautological-overlap-compare
      -Wthread-safety-analysis
      -Wundefined-func-template
    )
  endif()

  if (HWY_WARNINGS_ARE_ERRORS)
    list(APPEND HWY_FLAGS /WX)
  endif()
else()
  set(HWY_FLAGS
    # Avoid changing binaries based on the current time and date.
    -Wno-builtin-macro-redefined
    -D__DATE__="redacted"
    -D__TIMESTAMP__="redacted"
    -D__TIME__="redacted"

    # Optimizations
    -fmerge-all-constants

    # Warnings
    -Wall
    -Wextra
    # These are not included in Wall nor Wextra:
    -Wconversion
    -Wsign-conversion
    -Wvla
    -Wnon-virtual-dtor
    -Wcast-align # see -Wcast-align=strict on x86
  )

  if(${CMAKE_CXX_COMPILER_ID} MATCHES "Clang")
    list(APPEND HWY_FLAGS
      -Wfloat-overflow-conversion
      -Wfloat-zero-conversion
      -Wfor-loop-analysis
      -Wgnu-redeclared-enum
      -Winfinite-recursion
      -Wself-assign
      -Wstring-conversion
      -Wtautological-overlap-compare
      -Wthread-safety-analysis
      -Wundefined-func-template

      -fno-cxx-exceptions
      -fno-slp-vectorize
      -fno-vectorize

      # Use color in messages
      -fdiagnostics-show-option -fcolor-diagnostics
    )
    if (CMAKE_CXX_COMPILER_VERSION VERSION_GREATER_EQUAL 6.0)
      list(APPEND HWY_FLAGS -Wc++2a-extensions)
    endif()
  endif()

  if (WIN32)
    if(${CMAKE_CXX_COMPILER_ID} MATCHES "Clang")
      list(APPEND HWY_FLAGS
        -Wno-global-constructors
        -Wno-language-extension-token
        -Wno-used-but-marked-unused
        -Wno-shadow-field-in-constructor
        -Wno-unused-member-function
        -Wno-unused-template
        -Wno-c++98-compat-pedantic
        -Wno-used-but-marked-unused
        -Wno-zero-as-null-pointer-constant
      )
    endif()

    list(APPEND HWY_FLAGS
      -Wno-cast-align
      -Wno-double-promotion
      -Wno-float-equal
      -Wno-format-nonliteral
      -Wno-shadow
      -Wno-sign-conversion
    )
  else()
    list(APPEND HWY_FLAGS
      -fmath-errno
      -fno-exceptions
    )
  endif()  # WIN32

  # Workaround for excess precision, see #1488.
  if (HWY_CMAKE_SSE2)
    list(APPEND HWY_FLAGS -msse2 -mfpmath=sse)
  endif()

  # Suppress STL iterator warnings. Supported by GCC 4.4.7 and newer, which
  # predates the C++14 (and C++17 for VQSort) we require.
  if (${CMAKE_CXX_COMPILER_ID} MATCHES "GNU")
    list(APPEND HWY_FLAGS -Wno-psabi)
  endif()
  # Clang supports this flag from 11.0.
  if (${CMAKE_CXX_COMPILER_ID} MATCHES "Clang")
    if (CMAKE_CXX_COMPILER_VERSION VERSION_GREATER_EQUAL 11.0)
      list(APPEND HWY_FLAGS -Wno-psabi)
    endif()
  endif()

  if (HWY_CMAKE_ARM7)
    list(APPEND HWY_FLAGS
      -march=armv7-a
      -mfpu=neon-vfpv4
      -mfloat-abi=hard  # must match the toolchain specified as CXX=
      -DHWY_HAVE_SCALAR_F16_TYPE=0  # See #2625
      -DHWY_ARM_HAVE_FP16=0
    )
    if(${CMAKE_CXX_COMPILER_ID} MATCHES "GNU")
      # using GCC
      list(APPEND HWY_FLAGS
        -mfp16-format=ieee  # required for vcvt_f32_f16
      )
    endif()
  endif()  # HWY_CMAKE_ARM7

  if(HWY_RISCV)
    # Add the gcv compiler flag so that RVV is available as a baseline target.
    # Without this, Clang 19+ can still use RVV via runtime dispatch.
    # User provided -march
    string(TOUPPER "${CMAKE_BUILD_TYPE}" HWY_BUILD_TYPE_UPPER)
    string(CONCAT HWY_USER_FLAGS
      "${CMAKE_C_FLAGS} ${CMAKE_CXX_FLAGS} "
      "${CMAKE_C_FLAGS_${HWY_BUILD_TYPE_UPPER}} "
      "${CMAKE_CXX_FLAGS_${HWY_BUILD_TYPE_UPPER}}")
    if(HWY_CMAKE_RVV AND NOT HWY_USER_FLAGS MATCHES "-march=")
      if(RISCV_XLEN EQUAL 64)
        list(APPEND HWY_FLAGS -march=rv64gcv1p0)
        add_link_options(-march=rv64gcv1p0)
      elseif(RISCV_XLEN EQUAL 32)
        list(APPEND HWY_FLAGS -march=rv32gcv1p0)
        add_link_options(-march=rv32gcv1p0)
      endif()
      if(${CMAKE_CXX_COMPILER_ID} MATCHES "Clang")
        list(APPEND HWY_FLAGS -menable-experimental-extensions)
      endif()
    endif()
  endif()

  if (HWY_WARNINGS_ARE_ERRORS)
    list(APPEND HWY_FLAGS -Werror)
  endif()

  # Prevent "wasm-ld: error: --shared-memory is disallowed by targets.cc.o
  # because it was not compiled with 'atomics' or 'bulk-memory' features."
  if (HWY_EMSCRIPTEN)
    list(APPEND HWY_FLAGS -matomics)
  endif()

endif()  # !MSVC

if (HWY_DISABLE_FUTEX)
  list(APPEND HWY_FLAGS -DHWY_DISABLE_FUTEX)
endif()

if (HWY_CMAKE_HEADER_ONLY)
  list(APPEND HWY_FLAGS -DHWY_HEADER_ONLY)
endif()

include(CheckIncludeFile)
check_include_file(sys/auxv.h  HAVE_SYS_AUXV_H)
check_include_file(asm/hwcap.h HAVE_ASM_HWCAP_H)

include(CheckSymbolExists)
check_symbol_exists(elf_aux_info sys/auxv.h HAVE_ELF_AUX_INFO)

# By default prefer STATIC build (legacy behavior)
option(BUILD_SHARED_LIBS "Build shared libraries" OFF)
option(HWY_FORCE_STATIC_LIBS "Ignore BUILD_SHARED_LIBS" OFF)
# only expose shared/static options to advanced users:
mark_as_advanced(BUILD_SHARED_LIBS)
mark_as_advanced(HWY_FORCE_STATIC_LIBS)
# Define visibility settings globally:
set(CMAKE_CXX_VISIBILITY_PRESET hidden)
set(CMAKE_VISIBILITY_INLINES_HIDDEN 1)

# Copy-cat "add_library" logic + add override.
set(HWY_LIBRARY_TYPE "SHARED")
if (NOT BUILD_SHARED_LIBS OR HWY_FORCE_STATIC_LIBS)
  set(HWY_LIBRARY_TYPE "STATIC")
endif()

# This preprocessor define will drive the build, also used in the *.pc files:
if("${HWY_LIBRARY_TYPE}" STREQUAL "SHARED")
  set(DLLEXPORT_TO_DEFINE "HWY_SHARED_DEFINE")
else()
  set(DLLEXPORT_TO_DEFINE "HWY_STATIC_DEFINE")
endif()

add_library(hwy ${HWY_LIBRARY_TYPE} ${HWY_SOURCES})
if(NOT HAVE_SYS_AUXV_H)
  target_compile_definitions(hwy PUBLIC TOOLCHAIN_MISS_SYS_AUXV_H)
endif()
if(NOT HAVE_ASM_HWCAP_H)
  target_compile_definitions(hwy PUBLIC TOOLCHAIN_MISS_ASM_HWCAP_H)
endif()
if(HAVE_ELF_AUX_INFO)
  target_compile_definitions(hwy PUBLIC HWY_HAVE_ELF_AUX_INFO)
endif()
target_compile_definitions(hwy PUBLIC "${DLLEXPORT_TO_DEFINE}")
target_compile_options(hwy PRIVATE ${HWY_FLAGS})
set_property(TARGET hwy PROPERTY POSITION_INDEPENDENT_CODE ON)
set_target_properties(hwy PROPERTIES VERSION ${LIBRARY_VERSION} SOVERSION ${LIBRARY_SOVERSION})
target_include_directories(hwy PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_LIST_DIR}>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)
target_compile_features(hwy PUBLIC cxx_std_14)
if (NOT HWY_CXX_STD_TGT_COMPILE_FEATURE STREQUAL "cxx_std_14")
  target_compile_features(hwy PRIVATE ${HWY_CXX_STD_TGT_COMPILE_FEATURE})
endif()
set_target_properties(hwy PROPERTIES
  LINK_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/hwy/hwy.version)
# For GCC __atomic_store_8, see #887
target_link_libraries(hwy PRIVATE ${ATOMICS_LIBRARIES})
# Version scripts are not supported by MSVC/Clang, Apple ld, or illumos/Solaris
# link-editor, and are safe to skip (we use DLLEXPORT annotations).
set(HWY_USE_VERSION_SCRIPT FALSE)
if(UNIX AND NOT APPLE AND NOT CMAKE_SYSTEM_NAME STREQUAL "SunOS")
  include(CheckLinkerFlag OPTIONAL RESULT_VARIABLE CHECK_LINKER_FLAG_SUPPORTED)
  if(CHECK_LINKER_FLAG_SUPPORTED)
    check_linker_flag(CXX "-Wl,--version-script=${CMAKE_CURRENT_SOURCE_DIR}/hwy/hwy.version" HWY_USE_VERSION_SCRIPT)
  else()
    set(HWY_USE_VERSION_SCRIPT TRUE)
  endif()
endif()

if(HWY_USE_VERSION_SCRIPT)
  set_property(TARGET hwy APPEND_STRING PROPERTY
    LINK_FLAGS " -Wl,--version-script=${CMAKE_CURRENT_SOURCE_DIR}/hwy/hwy.version")
endif()

# hwy_io is a compiled library and depends on aligned_allocator.cc, which is
# omitted from hwy when HWY_CMAKE_HEADER_ONLY is enabled.
if (HWY_ENABLE_IO AND NOT HWY_CMAKE_HEADER_ONLY)
add_library(hwy_io ${HWY_LIBRARY_TYPE} ${HWY_IO_SOURCES})
target_link_libraries(hwy_io PUBLIC hwy PRIVATE ${ATOMICS_LIBRARIES})
target_compile_options(hwy_io PRIVATE ${HWY_FLAGS})
set_property(TARGET hwy_io PROPERTY POSITION_INDEPENDENT_CODE ON)
set_target_properties(hwy_io PROPERTIES VERSION ${LIBRARY_VERSION} SOVERSION ${LIBRARY_SOVERSION})
target_include_directories(hwy_io PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_LIST_DIR}>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)
target_compile_features(hwy_io PUBLIC cxx_std_14)
if (NOT HWY_CXX_STD_TGT_COMPILE_FEATURE STREQUAL "cxx_std_14")
  target_compile_features(hwy_io PRIVATE ${HWY_CXX_STD_TGT_COMPILE_FEATURE})
endif()
set_target_properties(hwy_io PROPERTIES
  LINK_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/hwy/hwy.version)
# not supported by MSVC/Clang, Apple ld, or illumos/Solaris; safe to skip (we use DLLEXPORT annotations)
if(HWY_USE_VERSION_SCRIPT)
  set_property(TARGET hwy_io APPEND_STRING PROPERTY
    LINK_FLAGS " -Wl,--version-script=${CMAKE_CURRENT_SOURCE_DIR}/hwy/hwy.version")
endif()
endif()  # HWY_ENABLE_IO

if (HWY_ENABLE_CONTRIB)
add_library(hwy_contrib ${HWY_LIBRARY_TYPE} ${HWY_CONTRIB_SOURCES})
target_link_libraries(hwy_contrib PUBLIC hwy)
target_compile_options(hwy_contrib PRIVATE ${HWY_FLAGS} ${HWY_THREAD_FLAGS})
set_property(TARGET hwy_contrib PROPERTY POSITION_INDEPENDENT_CODE ON)
set_target_properties(hwy_contrib PROPERTIES VERSION ${LIBRARY_VERSION} SOVERSION ${LIBRARY_SOVERSION})
target_include_directories(hwy_contrib PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_LIST_DIR}>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)
target_compile_features(hwy_contrib PUBLIC cxx_std_14)
if (NOT HWY_CXX_STD_TGT_COMPILE_FEATURE STREQUAL "cxx_std_14")
  target_compile_features(hwy_contrib PRIVATE ${HWY_CXX_STD_TGT_COMPILE_FEATURE})
endif()
set_target_properties(hwy_contrib PROPERTIES
  LINK_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/hwy/hwy.version)
# For GCC __atomic_store_8, see #887
target_link_libraries(hwy_contrib PRIVATE ${ATOMICS_LIBRARIES})

# Avoid linker errors if libpthread needs to be linked
target_link_libraries(hwy_contrib PRIVATE ${HWY_THREAD_LIBS})

if (WIN32 AND NOT MSVC AND NOT HWY_DISABLE_FUTEX)
target_link_libraries(hwy_contrib PUBLIC synchronization)
endif()

# not supported by MSVC/Clang, Apple ld, or illumos/Solaris; safe to skip (we use DLLEXPORT annotations)
if(HWY_USE_VERSION_SCRIPT)
  set_property(TARGET hwy_contrib APPEND_STRING PROPERTY
    LINK_FLAGS " -Wl,--version-script=${CMAKE_CURRENT_SOURCE_DIR}/hwy/hwy.version")
endif()
endif()  # HWY_ENABLE_CONTRIB

if (HWY_ENABLE_TESTS)
add_library(hwy_test ${HWY_LIBRARY_TYPE} ${HWY_TEST_SOURCES})
target_link_libraries(hwy_test PUBLIC hwy)
target_compile_options(hwy_test PRIVATE ${HWY_FLAGS})
set_property(TARGET hwy_test PROPERTY POSITION_INDEPENDENT_CODE ON)
set_target_properties(hwy_test PROPERTIES VERSION ${LIBRARY_VERSION} SOVERSION ${LIBRARY_SOVERSION})
target_include_directories(hwy_test PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_LIST_DIR}>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)
target_compile_features(hwy_test PUBLIC cxx_std_14)
if (NOT HWY_CXX_STD_TGT_COMPILE_FEATURE STREQUAL "cxx_std_14")
  target_compile_features(hwy_test PRIVATE ${HWY_CXX_STD_TGT_COMPILE_FEATURE})
endif()
set_target_properties(hwy_test PROPERTIES
  LINK_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/hwy/hwy.version)
# not supported by MSVC/Clang, Apple ld, or illumos/Solaris; safe to skip (we use DLLEXPORT annotations)
if(HWY_USE_VERSION_SCRIPT)
  set_property(TARGET hwy_test APPEND_STRING PROPERTY
    LINK_FLAGS " -Wl,--version-script=${CMAKE_CURRENT_SOURCE_DIR}/hwy/hwy.version")
endif()
endif()  # HWY_ENABLE_TESTS

if (HWY_ENABLE_LIST_TARGETS)
# -------------------------------------------------------- hwy_list_targets
# Generate a tool to print the compiled-in targets as defined by the current
# flags. This tool will print to stderr at build time, after building hwy.
add_executable(hwy_list_targets hwy/tests/list_targets.cc)
target_compile_options(hwy_list_targets PRIVATE ${HWY_FLAGS})
target_compile_features(hwy_list_targets PRIVATE ${HWY_CXX_STD_TGT_COMPILE_FEATURE})
target_link_libraries(hwy_list_targets PRIVATE hwy)
target_include_directories(hwy_list_targets PRIVATE
  $<TARGET_PROPERTY:hwy,INCLUDE_DIRECTORIES>)
# TARGET_FILE always returns the path to executable
# Naked target also not always could be run (due to the lack of '.\' prefix)
# Thus effective command to run should contain the full path
# and emulator prefix (if any).
if (NOT CMAKE_CROSSCOMPILING OR CMAKE_CROSSCOMPILING_EMULATOR)
add_custom_command(TARGET hwy_list_targets POST_BUILD
    COMMAND ${CMAKE_CROSSCOMPILING_EMULATOR} $<TARGET_FILE:hwy_list_targets> || (exit 0))
endif()
endif()  # CMAKE_SOURCE_DIR STREQUAL PROJECT_SOURCE_DIR

# --------------------------------------------------------
# Allow skipping the following sections for projects that do not need them:
# tests, examples, benchmarks and installation.

# -------------------------------------------------------- install library
if (HWY_ENABLE_INSTALL)

install(TARGETS hwy EXPORT hwy_targets
  LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}"
  ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}"
  RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}")
# Install all the headers keeping the relative path to the current directory
# when installing them.
foreach (source ${HWY_SOURCES})
  if ("${source}" MATCHES "\.h$")
    get_filename_component(dirname "${source}" DIRECTORY)
    install(FILES "${source}"
        DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/${dirname}")
  endif()
endforeach()

if (HWY_ENABLE_IO AND NOT HWY_CMAKE_HEADER_ONLY)
install(TARGETS hwy_io EXPORT hwy_targets
  LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}"
  ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}"
  RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}")
install(FILES
  hwy/io/file.h
  hwy/io/file_system.h
  hwy/io/file_util.h
  hwy/io/file_view.h
  hwy/io/io_batch.h
  hwy/io/io_span.h
  hwy/io/memory_file.h
  hwy/io/path.h
  hwy/io/stream_file.h
  DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/hwy/io")
endif()  # HWY_ENABLE_IO

if (HWY_ENABLE_CONTRIB)
install(TARGETS hwy_contrib EXPORT hwy_targets
  LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}"
  ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}"
  RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}")
# Install all the headers keeping the relative path to the current directory
# when installing them.
foreach (source ${HWY_CONTRIB_SOURCES})
  if ("${source}" MATCHES "\.h$")
    get_filename_component(dirname "${source}" DIRECTORY)
    install(FILES "${source}"
        DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/${dirname}")
  endif()
endforeach()
endif()  # HWY_ENABLE_CONTRIB

if (HWY_ENABLE_TESTS)
install(TARGETS hwy_test EXPORT hwy_targets
  LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}"
  ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}"
  RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}")
# Install all the headers keeping the relative path to the current directory
# when installing them.
foreach (source ${HWY_TEST_SOURCES})
  if ("${source}" MATCHES "\.h$")
    get_filename_component(dirname "${source}" DIRECTORY)
    install(FILES "${source}"
        DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/${dirname}")
  endif()
endforeach()
endif()  # HWY_ENABLE_TESTS

# Add a pkg-config file for libhwy and the contrib/test libraries.
set(HWY_LIBRARY_VERSION "${CMAKE_PROJECT_VERSION}")
set(HWY_PC_FILES libhwy.pc)

if (HWY_DISABLE_FUTEX)
  set(HWY_PC_DISABLE_FUTEX_CFLAGS "-DHWY_DISABLE_FUTEX")
else()
  set(HWY_PC_DISABLE_FUTEX_CFLAGS "")
endif()

if (WIN32 AND NOT MSVC AND NOT HWY_DISABLE_FUTEX)
  set(HWY_PC_WIN32_SYNCHRONIZATION_LIBS "-lsynchronization")
else()
  set(HWY_PC_WIN32_SYNCHRONIZATION_LIBS "")
endif()

if (HWY_ENABLE_IO AND NOT HWY_CMAKE_HEADER_ONLY)
list(APPEND HWY_PC_FILES libhwy-io.pc)
endif()  # HWY_ENABLE_IO
if (HWY_ENABLE_CONTRIB)
list(APPEND HWY_PC_FILES libhwy-contrib.pc)
endif()  # HWY_ENABLE_CONTRIB
if (HWY_ENABLE_TESTS)

if (HWY_TEST_STANDALONE)
  set(HWY_PC_HWY_TEST_REQUIRES "")
  set(HWY_PC_HWY_TEST_CFLAGS "-DHWY_TEST_STANDALONE=1")
else()
  set(HWY_PC_HWY_TEST_REQUIRES "gtest")
  set(HWY_PC_HWY_TEST_CFLAGS "")
endif()

list(APPEND HWY_PC_FILES libhwy-test.pc)
endif()  # HWY_ENABLE_TESTS
foreach (pc ${HWY_PC_FILES})
  configure_file("${CMAKE_CURRENT_SOURCE_DIR}/${pc}.in" "${pc}" @ONLY)
  install(FILES "${CMAKE_CURRENT_BINARY_DIR}/${pc}"
      DESTINATION "${CMAKE_INSTALL_LIBDIR}/pkgconfig")
endforeach()

endif()  # HWY_ENABLE_INSTALL
# -------------------------------------------------------- Examples
if (HWY_ENABLE_EXAMPLES)

# Avoids mismatch between GTest's static CRT and our dynamic.
set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)

# Programming exercise with integrated benchmark
add_executable(hwy_benchmark hwy/examples/benchmark.cc)
target_sources(hwy_benchmark PRIVATE
    hwy/nanobenchmark.h)
# Try adding one of -DHWY_COMPILE_ONLY_SCALAR, -DHWY_COMPILE_ONLY_EMU128 or
# -DHWY_COMPILE_ONLY_STATIC to observe the difference in targets printed.
target_compile_options(hwy_benchmark PRIVATE ${HWY_FLAGS})
target_compile_features(hwy_benchmark PRIVATE ${HWY_CXX_STD_TGT_COMPILE_FEATURE})
target_link_libraries(hwy_benchmark PRIVATE hwy)
target_link_libraries(hwy_benchmark PRIVATE ${ATOMICS_LIBRARIES})
set_target_properties(hwy_benchmark
    PROPERTIES RUNTIME_OUTPUT_DIRECTORY "examples/")

# Profiler demo
if (HWY_ENABLE_CONTRIB)
add_executable(hwy_profiler_example hwy/examples/profiler_example.cc)
target_sources(hwy_profiler_example PRIVATE
    hwy/profiler.h)
target_compile_options(hwy_profiler_example PRIVATE ${HWY_FLAGS} ${HWY_THREAD_FLAGS})
target_compile_features(hwy_profiler_example PRIVATE ${HWY_CXX_STD_TGT_COMPILE_FEATURE})
target_link_libraries(hwy_profiler_example PRIVATE hwy hwy_contrib)
target_link_libraries(hwy_profiler_example PRIVATE ${ATOMICS_LIBRARIES})
target_link_libraries(hwy_profiler_example PRIVATE ${HWY_THREAD_LIBS})
set_target_properties(hwy_profiler_example
    PROPERTIES RUNTIME_OUTPUT_DIRECTORY "examples/")
endif()  # HWY_ENABLE_CONTRIB

# Simple array sum example
add_executable(sum_array_simple hwy/examples/sum_array_simple.cc)
target_compile_options(sum_array_simple PRIVATE ${HWY_FLAGS})
target_compile_features(sum_array_simple PRIVATE ${HWY_CXX_STD_TGT_COMPILE_FEATURE})
target_link_libraries(sum_array_simple PRIVATE hwy)
target_link_libraries(sum_array_simple PRIVATE ${ATOMICS_LIBRARIES})
set_target_properties(sum_array_simple
    PROPERTIES RUNTIME_OUTPUT_DIRECTORY "examples/")

# Advanced array sum example
add_executable(sum_array_advanced hwy/examples/sum_array_advanced.cc)
target_compile_options(sum_array_advanced PRIVATE ${HWY_FLAGS})
target_compile_features(sum_array_advanced PRIVATE ${HWY_CXX_STD_TGT_COMPILE_FEATURE})
target_link_libraries(sum_array_advanced PRIVATE hwy)
target_link_libraries(sum_array_advanced PRIVATE ${ATOMICS_LIBRARIES})
set_target_properties(sum_array_advanced
    PROPERTIES RUNTIME_OUTPUT_DIRECTORY "examples/")

# Advanced dot product with unrolling example
add_executable(dot_product_unroll hwy/examples/dot_product_unroll.cc)
target_compile_options(dot_product_unroll PRIVATE ${HWY_FLAGS})
target_compile_features(dot_product_unroll PRIVATE ${HWY_CXX_STD_TGT_COMPILE_FEATURE})
target_link_libraries(dot_product_unroll PRIVATE hwy)
target_link_libraries(dot_product_unroll PRIVATE ${ATOMICS_LIBRARIES})
set_target_properties(dot_product_unroll
    PROPERTIES RUNTIME_OUTPUT_DIRECTORY "examples/")

# Mixed precision dot product
add_executable(dot_product_mixed_precision hwy/examples/dot_product_mixed_precision.cc)
target_compile_options(dot_product_mixed_precision PRIVATE ${HWY_FLAGS})
target_compile_features(dot_product_mixed_precision PRIVATE ${HWY_CXX_STD_TGT_COMPILE_FEATURE})
target_link_libraries(dot_product_mixed_precision PRIVATE hwy)
target_link_libraries(dot_product_mixed_precision PRIVATE ${ATOMICS_LIBRARIES})
set_target_properties(dot_product_mixed_precision
    PROPERTIES RUNTIME_OUTPUT_DIRECTORY "examples/")

# Stream triad example
if (HWY_ENABLE_CONTRIB)
add_executable(stream_triad hwy/examples/stream_triad.cc)
target_compile_options(stream_triad PRIVATE ${HWY_FLAGS} ${HWY_THREAD_FLAGS})
target_compile_features(stream_triad PRIVATE ${HWY_CXX_STD_TGT_COMPILE_FEATURE})
target_link_libraries(stream_triad PRIVATE hwy hwy_contrib)
target_link_libraries(stream_triad PRIVATE ${ATOMICS_LIBRARIES})
target_link_libraries(stream_triad PRIVATE ${HWY_THREAD_LIBS})
set_target_properties(stream_triad
    PROPERTIES RUNTIME_OUTPUT_DIRECTORY "examples/")
endif() # HWY_ENABLE_CONTRIB

# Mandelbrot
add_executable(mandelbrot hwy/examples/mandelbrot.cc)
target_compile_options(mandelbrot PRIVATE ${HWY_FLAGS})
target_compile_features(mandelbrot PRIVATE ${HWY_CXX_STD_TGT_COMPILE_FEATURE})
target_link_libraries(mandelbrot PRIVATE hwy)
target_link_libraries(mandelbrot PRIVATE ${ATOMICS_LIBRARIES})
set_target_properties(mandelbrot
    PROPERTIES RUNTIME_OUTPUT_DIRECTORY "examples/")

# AES capture the flag example
add_executable(ctf_aes hwy/examples/ctf_aes.cc)
target_compile_options(ctf_aes PRIVATE ${HWY_FLAGS})
target_compile_features(ctf_aes PRIVATE ${HWY_CXX_STD_TGT_COMPILE_FEATURE})
target_link_libraries(ctf_aes PRIVATE hwy)
target_link_libraries(ctf_aes PRIVATE ${ATOMICS_LIBRARIES})
set_target_properties(ctf_aes
    PROPERTIES RUNTIME_OUTPUT_DIRECTORY "examples/")

# Mask and logic ASCII art example
add_executable(masks_and_logic hwy/examples/masks_and_logic.cc)
target_compile_options(masks_and_logic PRIVATE ${HWY_FLAGS})
target_compile_features(masks_and_logic PRIVATE ${HWY_CXX_STD_TGT_COMPILE_FEATURE})
target_link_libraries(masks_and_logic PRIVATE hwy)
target_link_libraries(masks_and_logic PRIVATE ${ATOMICS_LIBRARIES})
set_target_properties(masks_and_logic
    PROPERTIES RUNTIME_OUTPUT_DIRECTORY "examples/")

# Baker mix permutation example
add_executable(baker_mix hwy/examples/baker_mix.cc)
target_compile_options(baker_mix PRIVATE ${HWY_FLAGS})
target_compile_features(baker_mix PRIVATE ${HWY_CXX_STD_TGT_COMPILE_FEATURE})
target_link_libraries(baker_mix PRIVATE hwy)
target_link_libraries(baker_mix PRIVATE ${ATOMICS_LIBRARIES})
set_target_properties(baker_mix
    PROPERTIES RUNTIME_OUTPUT_DIRECTORY "examples/")

# Matrix transpose using scatter/gather example
add_executable(matrix_transpose_scatter_gather hwy/examples/matrix_transpose_scatter_gather.cc)
target_compile_options(matrix_transpose_scatter_gather PRIVATE ${HWY_FLAGS})
target_compile_features(matrix_transpose_scatter_gather PRIVATE ${HWY_CXX_STD_TGT_COMPILE_FEATURE})
target_link_libraries(matrix_transpose_scatter_gather PRIVATE hwy)
target_link_libraries(matrix_transpose_scatter_gather PRIVATE ${ATOMICS_LIBRARIES})
set_target_properties(matrix_transpose_scatter_gather
    PROPERTIES RUNTIME_OUTPUT_DIRECTORY "examples/")

# Float magnitude based compaction
add_executable(float_distribution hwy/examples/float_distribution.cc)
target_compile_options(float_distribution PRIVATE ${HWY_FLAGS})
target_compile_features(float_distribution PRIVATE ${HWY_CXX_STD_TGT_COMPILE_FEATURE})
target_link_libraries(float_distribution PRIVATE hwy)
target_link_libraries(float_distribution PRIVATE ${ATOMICS_LIBRARIES})
set_target_properties(float_distribution
    PROPERTIES RUNTIME_OUTPUT_DIRECTORY "examples/")

# Game of life example
add_executable(game_of_life hwy/examples/game_of_life.cc)
target_compile_options(game_of_life PRIVATE ${HWY_FLAGS})
target_compile_features(game_of_life PRIVATE ${HWY_CXX_STD_TGT_COMPILE_FEATURE})
target_link_libraries(game_of_life PRIVATE hwy)
target_link_libraries(game_of_life PRIVATE ${ATOMICS_LIBRARIES})
set_target_properties(game_of_life
    PROPERTIES RUNTIME_OUTPUT_DIRECTORY "examples/")
endif()  # HWY_ENABLE_EXAMPLES

# -------------------------------------------------------- Tests

if(HWY_ENABLE_TESTS)
include(CTest)

if(BUILD_TESTING)
enable_testing()
include(GoogleTest)

set(HWY_SYSTEM_GTEST OFF CACHE BOOL "Use pre-installed googletest?")

if(NOT HWY_TEST_STANDALONE)
if(HWY_SYSTEM_GTEST)
find_package(GTest REQUIRED)
else()
# Download and unpack googletest at configure time
configure_file(CMakeLists.txt.in googletest-download/CMakeLists.txt)
execute_process(COMMAND ${CMAKE_COMMAND} -G "${CMAKE_GENERATOR}" .
  RESULT_VARIABLE result
  WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/googletest-download )
if(result)
  message(FATAL_ERROR "CMake step for googletest failed: ${result}")
endif()
execute_process(COMMAND ${CMAKE_COMMAND} --build .
  RESULT_VARIABLE result
  WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/googletest-download )
if(result)
  message(FATAL_ERROR "Build step for googletest failed: ${result}")
endif()

# Prevent overriding the parent project's compiler/linker
# settings on Windows
set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)

# Add googletest directly to our build. This defines
# the gtest and gtest_main targets.
add_subdirectory(${CMAKE_CURRENT_BINARY_DIR}/googletest-src
                 ${CMAKE_CURRENT_BINARY_DIR}/googletest-build
                 EXCLUDE_FROM_ALL)
endif()  # HWY_SYSTEM_GTEST
endif()  # HWY_TEST_STANDALONE

set(HWY_TEST_FILES
  hwy/abort_test.cc
  hwy/aligned_allocator_test.cc
  hwy/auto_tune_test.cc
  hwy/base_test.cc
  hwy/bit_set_test.cc
  hwy/highway_test.cc
  hwy/nanobenchmark_test.cc
  hwy/perf_counters_test.cc
  hwy/stats_test.cc
  hwy/targets_test.cc
  hwy/examples/skeleton_test.cc
  hwy/tests/arithmetic_test.cc
  hwy/tests/bit_permute_test.cc
  hwy/tests/blockwise_combine_test.cc
  hwy/tests/blockwise_shift_test.cc
  hwy/tests/blockwise_test.cc
  hwy/tests/cast_test.cc
  hwy/tests/combine_test.cc
  hwy/tests/compare_128_test.cc
  hwy/tests/compare_test.cc
  hwy/tests/complex_arithmetic_test.cc
  hwy/tests/compress_test.cc
  hwy/tests/concat_test.cc
  hwy/tests/convert_fast_math_test.cc
  hwy/tests/convert_test.cc
  hwy/tests/count_test.cc
  hwy/tests/crypto_test.cc
  hwy/tests/demote_test.cc
  hwy/tests/div_test.cc
  hwy/tests/dup128_vec_test.cc
  hwy/tests/expand_test.cc
  hwy/tests/float_test.cc
  hwy/tests/fma_test.cc
  hwy/tests/foreach_vec_test.cc
  hwy/tests/if_test.cc
  hwy/tests/in_range_float_to_int_conv_test.cc
  hwy/tests/interleaved_test.cc
  hwy/tests/logical_test.cc
  hwy/tests/mask_combine_test.cc
  hwy/tests/mask_convert_test.cc
  hwy/tests/mask_mem_test.cc
  hwy/tests/mask_set_test.cc
  hwy/tests/mask_slide_test.cc
  hwy/tests/mask_test.cc
  hwy/tests/masked_arithmetic_test.cc
  hwy/tests/masked_compare_test.cc
  hwy/tests/masked_minmax_test.cc
  hwy/tests/matmul_op_test.cc
  hwy/tests/memory_test.cc
  hwy/tests/minmax_magnitude_test.cc
  hwy/tests/minmax_number_test.cc
  hwy/tests/minmax_test.cc
  hwy/tests/minmax128_test.cc
  hwy/tests/mul_by_pow2_test.cc
  hwy/tests/mul_pairwise_test.cc
  hwy/tests/mul_test.cc
  hwy/tests/neg_test.cc
  hwy/tests/reduction_test.cc
  hwy/tests/resize_test.cc
  hwy/tests/reverse_test.cc
  hwy/tests/rotate_test.cc
  hwy/tests/saturated_test.cc
  hwy/tests/shift_test.cc
  hwy/tests/shuffle4_test.cc
  hwy/tests/sign_test.cc
  hwy/tests/slide_up_down_test.cc
  hwy/tests/sums_abs_diff_test.cc
  hwy/tests/swizzle_block_test.cc
  hwy/tests/swizzle_test.cc
  hwy/tests/table_test.cc
  hwy/tests/test_util_test.cc
  hwy/tests/truncate_test.cc
  hwy/tests/tuple_test.cc
  hwy/tests/widen_mul_test.cc
)

set(HWY_TEST_LIBS hwy hwy_test)

if (HWY_ENABLE_IO AND NOT HWY_CMAKE_HEADER_ONLY)
list(APPEND HWY_TEST_FILES
  hwy/io/file_system_test.cc
  hwy/io/file_test.cc
  hwy/io/file_util_test.cc
  hwy/io/file_view_test.cc
  hwy/io/io_batch_test.cc
  hwy/io/memory_file_test.cc
  hwy/io/path_test.cc
  hwy/io/stream_file_test.cc
)
endif()  # HWY_ENABLE_IO

if (HWY_ENABLE_CONTRIB)
list(APPEND HWY_TEST_LIBS hwy_contrib)

list(APPEND HWY_TEST_FILES
  hwy/contrib/base64/base64_test.cc
  hwy/contrib/algo/algo_bench.cc
  hwy/contrib/algo/copy_test.cc
  hwy/contrib/algo/count_value_test.cc
  hwy/contrib/algo/find_test.cc
  hwy/contrib/algo/is_sorted_test.cc
  hwy/contrib/algo/minmax_value_test.cc
  hwy/contrib/algo/transform_test.cc
  hwy/contrib/bit_pack/bit_pack_test.cc
  hwy/contrib/coder/range_coder_test.cc
  hwy/contrib/crc/crc_test.cc
  hwy/contrib/dot/dot_test.cc
  hwy/contrib/iguana/ans_test.cc
  hwy/contrib/iguana/iguana_test.cc
  hwy/contrib/hash/cuckoo2x2_test.cc
  hwy/contrib/hash/hash_test.cc
  hwy/contrib/hash/highwayhash_test.cc
  hwy/contrib/hash/lemac_test.cc
  hwy/contrib/hash/phast_test.cc
  hwy/contrib/hash/shardmul_test.cc
  hwy/contrib/image/image_test.cc
  hwy/contrib/intdiv/intdiv_test.cc
  hwy/contrib/math/f16_math_test.cc
  hwy/contrib/math/fast_math_test.cc
  hwy/contrib/math/float_manip_test.cc
  hwy/contrib/math/math_hyper_test.cc
  hwy/contrib/math/math_tan_test.cc
  hwy/contrib/math/math_test.cc
  hwy/contrib/math/math_trig_test.cc
  hwy/contrib/matvec/matvec_test.cc
  hwy/contrib/random/random_test.cc
  hwy/contrib/sort/argsort_test.cc
  hwy/contrib/sort/bench_sort.cc
  hwy/contrib/sort/sort_test.cc
  hwy/contrib/sort/sort_unit_test.cc
  hwy/contrib/thread_pool/spin_test.cc
  hwy/contrib/thread_pool/thread_pool_test.cc
  hwy/contrib/thread_pool/topology_test.cc
  hwy/contrib/unroller/unroller_test.cc
)
endif()  # HWY_ENABLE_CONTRIB

if(HWY_TEST_STANDALONE)
  set(HWY_GTEST_LIBS "")
else()
  if(HWY_SYSTEM_GTEST)
    if (CMAKE_VERSION VERSION_LESS 3.20)
      set(HWY_GTEST_LIBS GTest::GTest GTest::Main)
    else()
      set(HWY_GTEST_LIBS GTest::gtest GTest::gtest_main)
    endif()
  else()
    set(HWY_GTEST_LIBS gtest gtest_main)
  endif()
endif()  # HWY_TEST_STANDALONE

file(MAKE_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/tests)
foreach (TESTFILE IN LISTS HWY_TEST_FILES)
  # The TESTNAME is the name without the extension or directory.
  get_filename_component(TESTNAME ${TESTFILE} NAME_WE)
  add_executable(${TESTNAME} ${TESTFILE})
  target_compile_options(${TESTNAME} PRIVATE ${HWY_FLAGS} ${HWY_THREAD_FLAGS})
  if(TESTNAME STREQUAL "convert_fast_math_test")
    if(MSVC)
      target_compile_options(${TESTNAME} PRIVATE /fp:fast)
    elseif(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
      target_compile_options(${TESTNAME} PRIVATE -ffast-math)
    endif()
  endif()
  # Test all targets, not just the best/baseline. This changes the default
  # policy to all-attainable; note that setting -DHWY_COMPILE_* directly can
  # cause compile errors because only one may be set, and other CMakeLists.txt
  # that include us may set them.
  target_compile_options(${TESTNAME} PRIVATE -DHWY_IS_TEST=1)
  if(HWY_TEST_STANDALONE)
    target_compile_options(${TESTNAME} PRIVATE -DHWY_TEST_STANDALONE=1)
  endif()
  target_compile_features(${TESTNAME} PRIVATE ${HWY_CXX_STD_TGT_COMPILE_FEATURE})

  set(HWY_TARGET_TEST_LIBS ${HWY_TEST_LIBS})
  # Avoid relinking these tests when an unused static library changes.
  if(NOT BUILD_SHARED_LIBS AND
     "${HWY_TEST_LIBS}" STREQUAL "hwy;hwy_test;hwy_contrib" AND
     "${HWY_GTEST_LIBS}" STREQUAL "gtest;gtest_main")
    set(HWY_TESTS_WITHOUT_HWY_CONTRIB
      abort_test algo_bench aligned_allocator_test arithmetic_test
      base64_test base_test bit_pack_test bit_permute_test
      bit_set_test blockwise_combine_test blockwise_shift_test blockwise_test
      cast_test combine_test compare_128_test compare_test
      complex_arithmetic_test compress_test concat_test convert_test
      copy_test count_test count_value_test crc_test
      crypto_test demote_test div_test dot_test
      dup128_vec_test expand_test f16_math_test fast_math_test
      find_test float_manip_test float_test fma_test
      foreach_vec_test highway_test highwayhash_test if_test
      in_range_float_to_int_conv_test intdiv_test interleaved_test is_sorted_test
      lemac_test logical_test mask_combine_test mask_convert_test
      mask_mem_test mask_set_test mask_slide_test mask_test
      masked_arithmetic_test masked_compare_test masked_minmax_test math_hyper_test
      math_tan_test math_test math_trig_test matmul_op_test
      memory_test minmax128_test minmax_magnitude_test minmax_number_test
      minmax_test minmax_value_test mul_by_pow2_test mul_pairwise_test
      mul_test nanobenchmark_test neg_test perf_counters_test
      random_test reduction_test resize_test reverse_test
      rotate_test saturated_test shift_test shuffle4_test
      sign_test skeleton_test slide_up_down_test stats_test
      sums_abs_diff_test swizzle_block_test swizzle_test table_test
      targets_test test_util_test transform_test truncate_test
      tuple_test unroller_test widen_mul_test
    )
    if(TESTNAME IN_LIST HWY_TESTS_WITHOUT_HWY_CONTRIB)
      list(REMOVE_ITEM HWY_TARGET_TEST_LIBS hwy_contrib)
    endif()
    set(HWY_TESTS_WITHOUT_HWY_TEST
      ans_test bench_sort cuckoo2x2_test
      abort_test algo_bench bit_pack_test bit_set_test
      dot_test fast_math_test foreach_vec_test hash_test
      iguana_test is_sorted_test math_hyper_test math_trig_test
      matvec_test nanobenchmark_test perf_counters_test random_test
      range_coder_test sort_test spin_test topology_test
    )
    if(TESTNAME IN_LIST HWY_TESTS_WITHOUT_HWY_TEST)
      list(REMOVE_ITEM HWY_TARGET_TEST_LIBS hwy_test)
    endif()
  endif()
  set(HWY_IO_TESTS
    file_system_test file_test file_util_test file_view_test
    io_batch_test memory_file_test path_test stream_file_test
  )
  if(TESTNAME IN_LIST HWY_IO_TESTS)
    list(APPEND HWY_TARGET_TEST_LIBS hwy_io)
    if(NOT HWY_ENABLE_CONTRIB)
      target_compile_definitions(${TESTNAME} PRIVATE HWY_IO_TEST_NO_CONTRIB=1)
    endif()
  endif()
  target_link_libraries(${TESTNAME} PRIVATE ${HWY_TARGET_TEST_LIBS} ${HWY_GTEST_LIBS})
  # For GCC __atomic_store_8, see #887
  target_link_libraries(${TESTNAME} PRIVATE ${ATOMICS_LIBRARIES})

  # Avoid linker errors if libpthread needs to be linked
  target_link_libraries(${TESTNAME} PRIVATE ${HWY_THREAD_LIBS})

  # Output test targets in the test directory.
  set_target_properties(${TESTNAME} PROPERTIES RUNTIME_OUTPUT_DIRECTORY "tests")

  if (HWY_EMSCRIPTEN)
    set_target_properties(${TESTNAME} PROPERTIES LINK_FLAGS "-s SINGLE_FILE=1")
  endif()

  set(HWY_TEST_PROPERTIES)
  if(TESTNAME STREQUAL "targets_test")
    # force ifunc resolve during program init
    list(APPEND HWY_TEST_PROPERTIES ENVIRONMENT "LD_BIND_NOW=1")
  endif()

  if(${CMAKE_VERSION} VERSION_LESS "3.10.3")
    gtest_discover_tests(${TESTNAME} TIMEOUT 60
      PROPERTIES ${HWY_TEST_PROPERTIES})
  else ()
    gtest_discover_tests(${TESTNAME} DISCOVERY_TIMEOUT 60
      PROPERTIES ${HWY_TEST_PROPERTIES})
  endif ()
endforeach ()

# The skeleton test uses the skeleton library code.
target_sources(skeleton_test PRIVATE hwy/examples/skeleton.cc)
target_compile_definitions(skeleton_test PRIVATE hwy_EXPORTS)

# perf_counters code is only used by its test.
target_sources(perf_counters_test PRIVATE hwy/perf_counters.cc)
target_compile_definitions(perf_counters_test PRIVATE hwy_EXPORTS)

# Verifies that base_c.h compiles as C.
add_executable(base_c_test hwy/base_c_test.c)
target_include_directories(base_c_test PRIVATE ${CMAKE_CURRENT_LIST_DIR})
target_compile_definitions(base_c_test PRIVATE "${DLLEXPORT_TO_DEFINE}")
set(HWY_C_FLAGS)
if (MSVC)
  if (HWY_WARNINGS_ARE_ERRORS)
    list(APPEND HWY_C_FLAGS /WX)
  endif()
else()
  list(APPEND HWY_C_FLAGS -Wall -Wextra -Wcast-qual -Wstrict-prototypes -Wundef)
  if (HWY_WARNINGS_ARE_ERRORS)
    list(APPEND HWY_C_FLAGS -Werror)
  endif()
endif()
target_compile_options(base_c_test PRIVATE ${HWY_C_FLAGS})
# Explicit C_STANDARD 99 + C_EXTENSIONS OFF passes -std=c99 on GCC/Clang
# (whereas c_std_99 only sets a minimum and leaves modern compilers at C17/C23,
# or gnu99 without C_EXTENSIONS OFF), while decaying cleanly on MSVC.
set_target_properties(base_c_test PROPERTIES
  C_STANDARD 99
  C_EXTENSIONS OFF
  RUNTIME_OUTPUT_DIRECTORY "tests"
)
if (HWY_EMSCRIPTEN)
  set_target_properties(base_c_test PROPERTIES LINK_FLAGS "-s SINGLE_FILE=1")
endif()
add_test(NAME base_c_test COMMAND base_c_test)

endif()  # BUILD_TESTING
endif()  # HWY_ENABLE_TESTS

if (HWY_ENABLE_INSTALL)
  # write hwy-config file to handle `Config` mode
  include(CMakePackageConfigHelpers)
  write_basic_package_version_file("${CMAKE_CURRENT_BINARY_DIR}/hwy-config-version.cmake" COMPATIBILITY SameMajorVersion)
  install(FILES "${CMAKE_CURRENT_BINARY_DIR}/hwy-config-version.cmake" DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/hwy")
  install(EXPORT hwy_targets NAMESPACE "${namespace}" FILE hwy-config.cmake DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/hwy")
endif()
