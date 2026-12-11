load("@rules_cc//cc:cc_binary.bzl", "cc_binary")
load("@rules_cc//cc:cc_library.bzl", "cc_library")
load("@rules_cc//cc:cc_test.bzl", "cc_test")
load("@bazel_skylib//lib:selects.bzl", "selects")
load("//:hwy_tests.bzl", "HWY_TESTS")
load("@rules_license//rules:license.bzl", "license")

package(
    default_applicable_licenses = [":license"],
    default_visibility = ["//visibility:public"],
)

license(
    name = "license",
    package_name = "highway",
    license_kinds = ["@rules_license//licenses/generic:notice"],
)

# Dual-licensed Apache 2 and 3-clause BSD.
licenses(["notice"])

exports_files([
    "LICENSE",
    # Placeholder for METADATA, do not remove
])

# Detect compiler:
config_setting(
    name = "compiler_clang",
    flag_values = {"@bazel_tools//tools/cpp:compiler": "clang"},
)

config_setting(
    name = "compiler_clangcl",
    flag_values = {"@bazel_tools//tools/cpp:compiler": "lexan"},
)

config_setting(
    name = "compiler_msvc",
    flag_values = {"@bazel_tools//tools/cpp:compiler": "msvc-cl"},
)

config_setting(
    name = "compiler_emscripten",
    constraint_values = [
        "@platforms//cpu:wasm32",
    ],
)

# See https://github.com/bazelbuild/bazel/issues/12707
config_setting(
    name = "compiler_gcc_bug",
    flag_values = {
        "@bazel_tools//tools/cpp:compiler": "compiler",
    },
)

config_setting(
    name = "compiler_gcc_actual",
    flag_values = {
        "@bazel_tools//tools/cpp:compiler": "gcc",
    },
)

selects.config_setting_group(
    name = "compiler_gcc",
    match_any = [
        ":compiler_gcc_bug",
        ":compiler_gcc_actual",
    ],
)

# Additional warnings for Clang OR GCC (skip for MSVC)
CLANG_GCC_COPTS = [
    "-Wunused",
    "-Wextra-semi",
    "-Wunreachable-code",
    "-Wshadow",
    "-Wmissing-declarations",
]

# Warnings supported by Clang and Clang-cl
CLANG_OR_CLANGCL_OPTS = CLANG_GCC_COPTS + [
    "-Wfloat-overflow-conversion",
    "-Wfloat-zero-conversion",
    "-Wfor-loop-analysis",
    "-Wgnu-redeclared-enum",
    "-Winfinite-recursion",
    "-Wliteral-conversion",
    "-Wno-c++98-compat",
    "-Wno-unused-command-line-argument",
    "-Wprivate-header",
    "-Wself-assign",
    "-Wstring-conversion",
    "-Wtautological-overlap-compare",
    "-Wthread-safety-analysis",
    "-Wundefined-func-template",
    "-Wunreachable-code-aggressive",
    "-Wunused-comparison",
]

# Warnings only supported by Clang, but not Clang-cl
CLANG_ONLY_COPTS = CLANG_OR_CLANGCL_OPTS + [
    # Do not treat the third_party headers as system headers when building
    # highway - the errors are pertinent.
    "--no-system-header-prefix=third_party/highway",
]

COPTS = select({
    ":compiler_msvc": [],
    ":compiler_gcc": CLANG_GCC_COPTS,
    ":compiler_clangcl": CLANG_OR_CLANGCL_OPTS,
    # Default to clang because compiler detection only works in Bazel
    "//conditions:default": CLANG_ONLY_COPTS,
}) + select({
    "@platforms//cpu:riscv64": [
        "-menable-experimental-extensions",
    ],
    "//conditions:default": [
    ],
})

DEFINES = select({
    ":compiler_msvc": ["HWY_SHARED_DEFINE"],
    ":compiler_clangcl": ["HWY_SHARED_DEFINE"],
    "//conditions:default": [],
})

# Unused on Bazel builds, where this is not defined/known; Copybara replaces
# usages with an empty list.
COMPAT = [
    "//buildenv/target:non_prod",  # includes mobile/vendor.
]

# WARNING: changing flags such as HWY_DISABLED_TARGETS may break users without
# failing integration tests, if the machine running tests does not support the
# newly enabled instruction set, or the failure is only caught by sanitizers
# which do not run in CI.

# NOTE: when adding a new dependency on the Highway library, please add your
# test to the highway.users list in highway.blueprint.
cc_library(
    name = "hwy",
    srcs = [
        "hwy/abort.cc",
        "hwy/aligned_allocator.cc",
        "hwy/per_target.cc",
        "hwy/print.cc",
        "hwy/targets.cc",
    ],
    # Normal headers with include guards
    hdrs = [
        "hwy/abort.h",
        "hwy/aligned_allocator.h",
        "hwy/base.h",
        "hwy/base_c.h",
        "hwy/cache_control.h",
        "hwy/detect_compiler_arch.h",  # private
        "hwy/print.h",
        "hwy/status.h",
        "hwy/x86_cpuid.h",
    ],
    compatible_with = [],
    copts = COPTS,
    defines = DEFINES,
    local_defines = ["hwy_EXPORTS"],
    textual_hdrs = [
        # These are textual because config macros influence them:
        "hwy/detect_targets.h",  # private
        "hwy/detect_targets_impl.h",  # public
        "hwy/targets.h",
        # This .cc file #includes itself through foreach_target.h
        "hwy/per_target.cc",
        # End of list
        "hwy/highway.h",  # public
        "hwy/foreach_target.h",  # public
        "hwy/per_target.h",  # public
        "hwy/print-inl.h",  # public
        "hwy/highway_export.h",  # public
        "hwy/ops/arm_neon-inl.h",
        "hwy/ops/arm_sve-inl.h",
        "hwy/ops/emu128-inl.h",
        "hwy/ops/generic_ops-inl.h",
        "hwy/ops/inside-inl.h",
        "hwy/ops/scalar-inl.h",
        "hwy/ops/set_macros-inl.h",
        "hwy/ops/shared-inl.h",
        "hwy/ops/x86_128-inl.h",
        "hwy/ops/x86_256-inl.h",
        "hwy/ops/x86_512-inl.h",
        "hwy/ops/x86_avx3-inl.h",
        # Select avoids recompiling native arch if only non-native changed
    ] + select({
        ":compiler_emscripten": [
            "hwy/ops/wasm_128-inl.h",
            "hwy/ops/wasm_256-inl.h",
        ],
        "//conditions:default": [],
    }) + select({
        "@platforms//cpu:riscv64": ["hwy/ops/rvv-inl.h"],
        "//conditions:default": [],
    }),
)

cc_library(
    name = "stats",
    srcs = ["hwy/stats.cc"],
    hdrs = ["hwy/stats.h"],
    compatible_with = [],
    copts = COPTS,
    deps = [":hwy"],
)

cc_library(
    name = "robust_statistics",
    hdrs = ["hwy/robust_statistics.h"],
    compatible_with = [],
    copts = COPTS,
    deps = [":hwy"],
)

cc_library(
    name = "timer",
    srcs = ["hwy/timer.cc"],
    hdrs = ["hwy/timer.h"],
    compatible_with = [],
    copts = COPTS,
    # Deprecated.
    textual_hdrs = [
        "hwy/timer-inl.h",
    ],
    deps = [
        ":hwy",
        ":robust_statistics",
    ],
)

# Previously provided timer.*, use :timer instead.
cc_library(
    name = "nanobenchmark",
    srcs = ["hwy/nanobenchmark.cc"],
    hdrs = [
        "hwy/nanobenchmark.h",
        # TODO(janwas): remove after users depend on :timer.
        "hwy/timer.h",
    ],
    compatible_with = [],
    copts = COPTS,
    local_defines = ["hwy_EXPORTS"],
    deps = [
        ":hwy",
        ":robust_statistics",
        ":timer",
    ],
)

cc_library(
    name = "bit_set",
    hdrs = ["hwy/bit_set.h"],
    compatible_with = [],
    copts = COPTS,
    deps = [
        ":hwy",  # HWY_DASSERT
    ],
)

# Portable file I/O. Additional file systems can register via AddFileSystem.
# Keep those (e.g. network file systems) out of this target's deps so that
# sandboxed binaries can link only OS + in-memory files; host binaries add the
# registration library if needed.
cc_library(
    name = "io",
    srcs = [
        "hwy/io/file.cc",
        "hwy/io/file_system.cc",
        "hwy/io/file_util.cc",
        "hwy/io/file_view.cc",
        "hwy/io/io_batch.cc",
        "hwy/io/io_internal.h",
        "hwy/io/memory_file.cc",
        "hwy/io/path.cc",
        "hwy/io/posix_file.cc",
        "hwy/io/stream_file.cc",
        "hwy/io/windows_file.cc",
    ],
    hdrs = [
        # Freestanding (no OS file support required):
        "hwy/io/file.h",
        "hwy/io/file_view.h",
        "hwy/io/io_batch.h",
        "hwy/io/io_span.h",
        "hwy/io/memory_file.h",
        "hwy/io/path.h",
        "hwy/io/stream_file.h",  # OpenStdin/OpenStdout require OS support.
        # OS and other file systems:
        "hwy/io/file_system.h",
        "hwy/io/file_util.h",
    ],
    compatible_with = [],
    copts = COPTS,
    local_defines = ["hwy_io_EXPORTS"],
    deps = [
        ":hwy",
        ":profiler",
    ],
)

cc_library(
    name = "io_test_util",
    testonly = True,
    hdrs = ["hwy/io/io_test_util.h"],
    compatible_with = [],
    copts = COPTS,
    deps = [
        ":hwy",
        ":io",
        ":topology",
    ],
)

cc_library(
    name = "auto_tune",
    hdrs = ["hwy/auto_tune.h"],
    compatible_with = [],
    copts = COPTS,
    deps = [
        ":hwy",
    ],
)

cc_library(
    name = "perf_counters",
    srcs = ["hwy/perf_counters.cc"],
    hdrs = ["hwy/perf_counters.h"],
    compatible_with = [],
    copts = COPTS,
    deps = [
        ":bit_set",
        ":hwy",
        ":timer",
    ],
)

cc_library(
    name = "profiler",
    srcs = ["hwy/profiler.cc"],
    hdrs = ["hwy/profiler.h"],
    compatible_with = [],
    copts = COPTS,
    deps = [
        ":bit_set",
        ":hwy",
        ":robust_statistics",
        ":timer",
    ],
)

cc_binary(
    name = "profiler_example",
    srcs = ["hwy/examples/profiler_example.cc"],
    copts = COPTS,
    deps = [
        ":hwy",
        ":profiler",
        ":thread_pool",
        ":timer",
    ],
)

cc_library(
    name = "algo",
    compatible_with = [],
    copts = COPTS,
    textual_hdrs = [
        "hwy/contrib/algo/copy-inl.h",
        "hwy/contrib/algo/count-inl.h",
        "hwy/contrib/algo/find-inl.h",
        "hwy/contrib/algo/is_sorted-inl.h",
        "hwy/contrib/algo/minmax-inl.h",
        "hwy/contrib/algo/shuffle-inl.h",
        "hwy/contrib/algo/transform-inl.h",
    ],
    deps = [
        ":hash",
        ":hwy",
    ],
)

cc_library(
    name = "base64",
    compatible_with = [],
    copts = COPTS,
    textual_hdrs = [
        "hwy/contrib/base64/base64-inl.h",
    ],
    deps = [
        ":hwy",
    ],
)

cc_library(
    name = "bit_pack",
    compatible_with = [],
    copts = COPTS,
    textual_hdrs = [
        "hwy/contrib/bit_pack/bit_pack-inl.h",
    ],
    deps = [
        ":hwy",
    ],
)

cc_library(
    name = "dot",
    compatible_with = [],
    copts = COPTS,
    textual_hdrs = [
        "hwy/contrib/dot/dot-inl.h",
    ],
    deps = [
        ":hwy",
    ],
)

cc_library(
    name = "topology",
    srcs = ["hwy/contrib/thread_pool/topology.cc"],
    hdrs = ["hwy/contrib/thread_pool/topology.h"],
    compatible_with = [],
    copts = COPTS,
    deps = [
        ":bit_set",
        ":hwy",
    ],
)

cc_library(
    name = "thread_pool",
    srcs = [
        "hwy/contrib/thread_pool/thread_pool.cc",
    ],
    hdrs = [
        "hwy/contrib/thread_pool/futex.h",
        "hwy/contrib/thread_pool/index_range.h",
        "hwy/contrib/thread_pool/spin.h",
        "hwy/contrib/thread_pool/thread_pool.h",
    ],
    compatible_with = [],
    copts = COPTS,
    deps = [
        ":auto_tune",
        ":bit_set",
        ":hwy",
        ":profiler",
        ":stats",
        ":timer",
        ":topology",
    ],
)

cc_library(
    name = "matvec",
    compatible_with = [],
    copts = COPTS,
    textual_hdrs = [
        "hwy/contrib/matvec/matvec-inl.h",
    ],
    deps = [
        ":hwy",
        ":thread_pool",
    ],
)

cc_library(
    name = "image",
    srcs = [
        "hwy/contrib/image/image.cc",
    ],
    hdrs = [
        "hwy/contrib/image/image.h",
    ],
    compatible_with = [],
    copts = COPTS,
    local_defines = ["hwy_contrib_EXPORTS"],
    deps = [
        ":hwy",
    ],
)

cc_library(
    name = "crc",
    compatible_with = [],
    copts = COPTS,
    textual_hdrs = [
        "hwy/contrib/crc/crc-inl.h",
    ],
    deps = [
        ":hwy",
    ],
)

cc_library(
    name = "math",
    compatible_with = [],
    copts = COPTS,
    textual_hdrs = [
        "hwy/contrib/math/math-inl.h",
        "hwy/contrib/math/f16_math-inl.h",
        "hwy/contrib/math/fast_math-inl.h",
        "hwy/contrib/math/float_manip-inl.h",
        "hwy/contrib/math/fp_arith-inl.h",
    ],
    deps = [
        ":hwy",
    ],
)

cc_library(
    name = "os_rng",
    srcs = [
        "hwy/os_rng.cc",
    ],
    hdrs = [
        "hwy/os_rng.h",
    ],
    compatible_with = [],
    copts = COPTS,
    # This used to reside in contrib/ (vqsort), hence HWY_CONTRIB_DLLEXPORT.
    local_defines = ["hwy_contrib_EXPORTS"],
    deps = [
        ":hwy",
    ],
)

cc_library(
    name = "random",
    compatible_with = [],
    copts = COPTS,
    textual_hdrs = [
        "hwy/contrib/random/random-inl.h",
    ],
    deps = [
        ":hwy",
        ":os_rng",
        ":timer",
    ],
)

cc_library(
    name = "iguana_ans",
    srcs = [
        "hwy/contrib/iguana/ans.cc",
    ],
    hdrs = [
        "hwy/contrib/iguana/ans.h",
        "hwy/contrib/iguana/ans_detail.h",
    ],
    compatible_with = [],
    copts = COPTS,
    textual_hdrs = [
        "hwy/contrib/iguana/ans-inl.h",
    ],
    deps = [
        ":hwy",
    ],
)

cc_library(
    name = "iguana",
    srcs = [
        "hwy/contrib/iguana/iguana.cc",
    ],
    hdrs = [
        "hwy/contrib/iguana/iguana.h",
        "hwy/contrib/iguana/iguana_detail.h",
    ],
    compatible_with = [],
    copts = COPTS,
    textual_hdrs = [
        "hwy/contrib/iguana/iguana-inl.h",
    ],
    deps = [
        ":hwy",
        ":iguana_ans",
        ":thread_pool",
    ],
)

cc_library(
    name = "hash",
    compatible_with = [],
    copts = COPTS,
    textual_hdrs = [
        "hwy/contrib/hash/hash-inl.h",
    ],
    deps = [
        ":hwy",
    ],
)

cc_library(
    name = "highwayhash",
    compatible_with = [],
    copts = COPTS,
    textual_hdrs = [
        "hwy/contrib/hash/highwayhash-inl.h",
    ],
    deps = [
        ":hwy",
    ],
)

cc_library(
    name = "lemac",
    hdrs = [
        "hwy/contrib/hash/lemac.h",
    ],
    compatible_with = [],
    copts = COPTS,
    textual_hdrs = [
        "hwy/contrib/hash/lemac-inl.h",
    ],
    deps = [
        ":hwy",
    ],
)

cc_library(
    name = "range_coder",
    srcs = [
        "hwy/contrib/coder/range_coder.cc",
    ],
    hdrs = [
        "hwy/contrib/coder/range_coder.h",
    ],
    compatible_with = [],
    copts = COPTS,
    textual_hdrs = [
        "hwy/contrib/coder/range_coder-inl.h",
    ],
    deps = [
        ":hwy",
    ],
)

cc_library(
    name = "phast",
    srcs = [
        "hwy/contrib/hash/phast.cc",
    ],
    hdrs = [
        "hwy/contrib/hash/phast.h",
    ],
    compatible_with = [],
    copts = COPTS,
    textual_hdrs = [
        "hwy/contrib/hash/phast-inl.h",
    ],
    deps = [
        ":algo",
        ":hash",
        ":hwy",
        ":profiler",
        ":random",
        ":thread_pool",
        ":timer",
        "//hwy/contrib/sort:vqsort",
    ],
)

cc_library(
    name = "cuckoo",
    srcs = [
        "hwy/contrib/hash/cuckoo2x2.cc",
    ],
    hdrs = [
        "hwy/contrib/hash/cuckoo2x2.h",
    ],
    compatible_with = [],
    copts = COPTS,
    textual_hdrs = [
        "hwy/contrib/hash/cuckoo-inl.h",
        "hwy/contrib/hash/cuckoo2x2-inl.h",
    ],
    deps = [
        ":algo",
        ":hash",
        ":hwy",
        ":profiler",
        ":random",
        ":thread_pool",
        ":timer",
        "//hwy/contrib/sort:vqsort",
    ],
)

cc_library(
    name = "shardmul",
    srcs = [
        "hwy/contrib/hash/shardmul.cc",
    ],
    hdrs = [
        "hwy/contrib/hash/shardmul.h",
    ],
    compatible_with = [],
    copts = COPTS,
    textual_hdrs = [
        "hwy/contrib/hash/hash-inl.h",
        "hwy/contrib/hash/shardmul-inl.h",
    ],
    deps = [
        ":algo",
        ":hwy",
        ":profiler",
        ":random",
        ":stats",
        ":thread_pool",
        "//hwy/contrib/sort:vqsort",
    ],
)

cc_library(
    name = "unroller",
    compatible_with = [],
    copts = COPTS,
    textual_hdrs = [
        "hwy/contrib/unroller/unroller-inl.h",
    ],
    deps = [
        ":hwy",
    ],
)

cc_library(
    name = "btree",
    srcs = [
        "hwy/contrib/btree/btreemap_u32_u32.cc",
        "hwy/contrib/btree/btreemap_u32_u64.cc",
        "hwy/contrib/btree/btreemap_u64_u32.cc",
        "hwy/contrib/btree/btreemap_u64_u64.cc",
        "hwy/contrib/btree/btreeset_u32.cc",
        "hwy/contrib/btree/btreeset_u64.cc",
    ],
    hdrs = [
        "hwy/contrib/btree/btree_map.h",
        "hwy/contrib/btree/btree_nodes.h",
        "hwy/contrib/btree/btree_set.h",
    ],
    compatible_with = [],
    copts = COPTS,
    local_defines = ["hwy_contrib_EXPORTS"],
    textual_hdrs = [
        "hwy/contrib/btree/btree-inl.h",
        "hwy/contrib/btree/btreemap_impl-inl.h",
        "hwy/contrib/btree/btreeset_impl-inl.h",
    ],
    deps = [
        ":algo",
        ":hwy",
        "//hwy/contrib/sort:vqsort",
    ],
)

cc_library(
    name = "btree_test_util",
    testonly = True,
    compatible_with = [],
    copts = COPTS,
    textual_hdrs = [
        "hwy/contrib/btree/btree_test_util-inl.h",
    ],
    deps = [
        ":btree",
        ":hwy",
        ":hwy_test_util",
        ":random",
    ],
)

# Everything required for tests that use Highway.
cc_library(
    name = "hwy_test_util",
    srcs = ["hwy/tests/test_util.cc"],
    hdrs = ["hwy/tests/test_util.h"],
    compatible_with = [],
    copts = COPTS,
    local_defines = ["hwy_test_EXPORTS"],
    textual_hdrs = [
        "hwy/tests/test_util-inl.h",
        "hwy/tests/hwy_gtest.h",
        "hwy/contrib/math/math_test-inl.h",
    ],
    # Must not depend on a gtest variant, which can conflict with the
    # GUNIT_INTERNAL_BUILD_MODE defined by the test.
    deps = [
        ":hwy",
        ":nanobenchmark",
    ],
)

cc_binary(
    name = "benchmark",
    srcs = ["hwy/examples/benchmark.cc"],
    copts = COPTS,
    deps = [
        ":hwy",
        ":nanobenchmark",
    ],
)

cc_test(
    name = "sum_array_simple",
    srcs = ["hwy/examples/sum_array_simple.cc"],
    copts = COPTS,
    deps = [
        ":hwy",
    ],
)

cc_test(
    name = "sum_array_advanced",
    srcs = ["hwy/examples/sum_array_advanced.cc"],
    copts = COPTS,
    deps = [
        ":hwy",
        ":nanobenchmark",
        ":timer",
    ],
)

cc_test(
    name = "dot_product_mixed_precision",
    srcs = ["hwy/examples/dot_product_mixed_precision.cc"],
    copts = COPTS,
    deps = [
        ":hwy",
        ":timer",
    ],
)

cc_test(
    name = "stream_triad",
    srcs = ["hwy/examples/stream_triad.cc"],
    copts = COPTS,
    deps = [
        ":hwy",
        ":thread_pool",
        ":timer",
    ],
)

cc_test(
    name = "sum_hex",
    srcs = ["hwy/examples/sum_hex.cc"],
    copts = COPTS,
    deps = [
        ":hwy",
        ":nanobenchmark",
        ":timer",
    ],
)

cc_test(
    name = "float_distribution",
    srcs = ["hwy/examples/float_distribution.cc"],
    copts = COPTS,
    deps = [
        ":hwy",
        ":nanobenchmark",
        ":timer",
    ],
)

cc_test(
    name = "mandelbrot",
    srcs = ["hwy/examples/mandelbrot.cc"],
    copts = COPTS,
    deps = [
        ":hwy",
        ":timer",
    ],
)

cc_test(
    name = "masks_and_logic",
    srcs = ["hwy/examples/masks_and_logic.cc"],
    copts = COPTS,
    deps = [
        ":hwy",
    ],
)

cc_test(
    name = "baker_mix",
    srcs = ["hwy/examples/baker_mix.cc"],
    copts = COPTS,
    deps = [
        ":hwy",
    ],
)

cc_test(
    name = "ctf_aes",
    srcs = ["hwy/examples/ctf_aes.cc"],
    copts = COPTS,
    deps = [
        ":hwy",
        ":timer",
    ],
)

cc_test(
    name = "matrix_transpose_scatter_gather",
    srcs = ["hwy/examples/matrix_transpose_scatter_gather.cc"],
    copts = COPTS,
    deps = [
        ":hwy",
    ],
)

cc_test(
    name = "dot_product_unroll",
    srcs = ["hwy/examples/dot_product_unroll.cc"],
    copts = COPTS,
    deps = [
        ":hwy",
        ":hwy_test_util",
        ":nanobenchmark",
        ":timer",
    ],
)

cc_test(
    name = "game_of_life",
    srcs = ["hwy/examples/game_of_life.cc"],
    copts = COPTS,
    deps = [
        ":hwy",
        ":random",
        ":timer",
    ],
)

cc_library(
    name = "skeleton",
    srcs = ["hwy/examples/skeleton.cc"],
    hdrs = ["hwy/examples/skeleton.h"],
    copts = COPTS,
    local_defines = ["hwy_EXPORTS"],
    textual_hdrs = ["hwy/examples/skeleton-inl.h"],
    deps = [
        ":hwy",
    ],
)

# Macro-only C99/C++ subset of base.h without C++ sources or runtime deps.
cc_library(
    name = "base_c",
    hdrs = [
        "hwy/base_c.h",
        "hwy/detect_compiler_arch.h",  # private
    ],
    compatible_with = [],
    copts = COPTS,
    defines = DEFINES,
    textual_hdrs = [
        "hwy/highway_export.h",  # public
    ],
)

cc_library(
    name = "abort_header_only",
    hdrs = [
        "hwy/abort.h",
        "hwy/base.h",
        "hwy/base_c.h",
        "hwy/detect_compiler_arch.h",  # private
        "hwy/highway_export.h",  # public
        "hwy/status.h",
    ],
    compatible_with = [],
    copts = COPTS,
    local_defines = ["HWY_HEADER_ONLY"],
)

cc_library(
    name = "intdiv",
    compatible_with = [],
    copts = COPTS,
    textual_hdrs = [
        "hwy/contrib/intdiv/intdiv-inl.h",
    ],
    deps = [
        ":hwy",
    ],
)

cc_test(
    name = "list_targets",
    size = "small",
    srcs = ["hwy/tests/list_targets.cc"],
    deps = [
        ":hwy",
        ":timer",
    ],
)

# Verifies that base_c.h compiles as C without linking Highway's C++ runtime.
cc_test(
    name = "base_c_test",
    size = "small",
    srcs = ["hwy/base_c_test.c"],
    copts = select({
        ":compiler_msvc": [],
        "//conditions:default": [
            "-Wcast-qual",
            "-Wstrict-prototypes",
            "-Wundef",
        ],
    }) + select({
        ":compiler_msvc": [],
        ":compiler_gcc": [],
        ":compiler_clangcl": [],
        "//conditions:default": [
            "--no-system-header-prefix=third_party/highway",
        ],
    }),
    linkopts = select({
        ":compiler_emscripten": ["-s FORCE_FILESYSTEM=1"],
        "//conditions:default": [],
    }),
    linkstatic = True,
    tags = ["hwy_ops_test"],
    deps = [":base_c"],
)

cc_test(
    name = "abort_header_only_test",
    size = "small",
    srcs = ["hwy/abort_header_only_test.cc"],
    deps = [
        ":abort_header_only",
        ":hwy_test_util",
        "@com_google_googletest//:gtest_main",
    ],
)

HWY_TEST_COPTS = select({
    ":compiler_msvc": [],
    "//conditions:default": [
        # gTest triggers this warning (which is enabled by the
        # extra-semi in COPTS), so we need to disable it here,
        # but it's still enabled for :hwy.
        "-Wno-c++98-compat-extra-semi",
    ],
})

# Common to all tests.
HWY_TEST_DEPS = [
    ":hwy_test_util",
    ":hwy",
    ":nanobenchmark",
    ":timer",
] + select({
    ":compiler_msvc": [],
    "//conditions:default": ["@com_google_googletest//:gtest_main"],
})

config_setting(
    name = "linux_x64",
    constraint_values = [
        "@platforms//cpu:x86_64",
        "@platforms//os:linux",
    ],
)

# tcmalloc does not build on all platforms.
HWY_MALLOC = select({
    ":linux_x64": "//third_party/tcmalloc",
    "//conditions:default": "//base:system_malloc",
})

[
    [
        cc_test(
            name = test,
            size = "large",
            timeout = "long",  # default moderate is not enough for math_test
            srcs = [
                subdir + test + ".cc",
            ],
            # :compiler_clangcl uses the clang driver (not clang-cl), which takes -ffast-math.
            copts = COPTS + HWY_TEST_COPTS + (select({
                ":compiler_msvc": ["/fp:fast"],
                "//conditions:default": ["-ffast-math"],
            }) if test == "convert_fast_math_test" else []),
            env = {"LD_BIND_NOW": "1"} if test == "targets_test" else {},
            # Fixes OOM for matvec_test on RVV, and f16_math_test on Windows.
            exec_properties = (
                {"mem": "16g"} if test in ("f16_math_test",) else select({
                    "@platforms//cpu:riscv64": {"mem": "16g"},
                    "//conditions:default": None,
                })
            ),
            # Precompiled header modules conflict with -ffast-math (-fno-math-errno).
            features = ["-use_header_modules"] if test == "convert_fast_math_test" else [],
            linkopts = select({
                ":compiler_emscripten": [
                    "-s ASSERTIONS=2",
                    "-s ENVIRONMENT=node,shell,web",
                    "-s ERROR_ON_UNDEFINED_SYMBOLS=1",
                    "-s EXIT_RUNTIME=1",
                    "-s ALLOW_MEMORY_GROWTH=1",
                    "--pre-js $(location :preamble.js.lds)",
                ],
                "//conditions:default": [],
            }),
            linkstatic = True,
            local_defines = ["HWY_IS_TEST"],
            # Placeholder for malloc, do not remove
            # for test_suite.
            tags = ["hwy_ops_test"],
            deps = HWY_TEST_DEPS + extra_deps + select({
                ":compiler_emscripten": [":preamble.js.lds"],
                "//conditions:default": [],
            }),
        ),
    ]
    for subdir, test, extra_deps in HWY_TESTS
]

cc_test(
    name = "math_benchmark",
    size = "medium",
    timeout = "long",
    srcs = ["hwy/contrib/math/math_benchmark.cc"],
    copts = COPTS + HWY_TEST_COPTS,
    local_defines = ["HWY_IS_TEST"],
    tags = [
        "manual",
        "notap",
    ],
    deps = HWY_TEST_DEPS + [
        ":math",
    ],
)

[
    cc_test(
        name = name + "_sweep_test",
        size = "large",
        timeout = "eternal",
        srcs = ["hwy/contrib/math/" + name + "_test.cc"],
        copts = COPTS + HWY_TEST_COPTS,
        linkstatic = True,
        local_defines = [
            "HWY_IS_TEST",
            "HWY_MATH_SWEEP_ALL=1",
        ],
        # Placeholder for malloc, do not remove
        shard_count = 30,
        tags = [
            "manual",
            "notap",
        ],
        deps = HWY_TEST_DEPS + [
            ":math",
        ],
    )
    for name in [
        "fast_math",
        "math",
        "math_tan",
        "math_hyper",
        "math_trig",
    ]
]

test_suite(
    name = "math_sweep_tests",
    tags = [
        "manual",
        "notap",
    ],
    tests = [
        ":fast_math_sweep_test",
        ":math_hyper_sweep_test",
        ":math_sweep_test",
        ":math_tan_sweep_test",
        ":math_trig_sweep_test",
    ],
)

[
    cc_test(
        name = name + "_sweep_test",
        size = "large",
        timeout = "eternal",
        srcs = ["hwy/contrib/btree/" + name + "_test.cc"],
        copts = COPTS + HWY_TEST_COPTS,
        linkstatic = True,
        local_defines = [
            "HWY_IS_TEST",
            "HWY_BTREE_SWEEP_ALL=1",
        ],
        # Placeholder for malloc, do not remove
        shard_count = 30,
        tags = [
            "manual",
            "notap",
        ],
        deps = HWY_TEST_DEPS + [
            ":btree",
            ":btree_test_util",
        ],
    )
    for name in [
        "btree_internal_set32",
        "btree_internal_set64",
        "btree_internal_map32",
        "btree_internal_map64",
        "btree_set32",
        "btree_set64",
        "btree_map32",
        "btree_map64",
    ]
]

test_suite(
    name = "btree_sweep_tests",
    tags = [
        "manual",
        "notap",
    ],
    tests = [
        ":btree_internal_map32_sweep_test",
        ":btree_internal_map64_sweep_test",
        ":btree_internal_set32_sweep_test",
        ":btree_internal_set64_sweep_test",
        ":btree_map32_sweep_test",
        ":btree_map64_sweep_test",
        ":btree_set32_sweep_test",
        ":btree_set64_sweep_test",
    ],
)

cc_test(
    name = "btree_benchmark",
    size = "medium",
    timeout = "long",
    srcs = ["hwy/contrib/btree/btree_benchmark.cc"],
    copts = COPTS + HWY_TEST_COPTS,
    linkstatic = True,
    local_defines = ["HWY_IS_TEST"],
    tags = [
        "manual",
        "notap",
    ],
    deps = HWY_TEST_DEPS + [
        ":btree",
        ":random",
        # Placeholder for absl btree, do not remove
        # Placeholder2 for flat_hash_set, do not remove
    ],
)

cc_test(
    name = "algo_bench",
    size = "medium",
    timeout = "long",
    srcs = ["hwy/contrib/algo/algo_bench.cc"],
    copts = COPTS + HWY_TEST_COPTS,
    local_defines = ["HWY_IS_TEST"],
    tags = [
        "manual",
        "notap",
    ],
    deps = HWY_TEST_DEPS + [
        ":algo",
        ":stats",
    ],
)

cc_test(
    name = "hash_eval",
    size = "medium",
    timeout = "long",
    srcs = ["hwy/contrib/hash/hash_eval.cc"],
    copts = COPTS + HWY_TEST_COPTS,
    local_defines = ["HWY_IS_TEST"],
    tags = [
        "manual",
        "notap",
    ],
    deps = HWY_TEST_DEPS + [
        ":algo",
        ":hash",
        ":profiler",
        ":random",
        ":stats",
        ":thread_pool",
        ":topology",
        "//hwy/contrib/sort:vqsort",
    ],
)

cc_test(
    name = "hash_prospector16",
    size = "medium",
    timeout = "long",
    srcs = ["hwy/contrib/hash/hash_prospector16.cc"],
    copts = COPTS + HWY_TEST_COPTS,
    local_defines = ["HWY_IS_TEST"],
    tags = [
        "manual",
        "notap",
    ],
    deps = HWY_TEST_DEPS + [
        ":random",
        ":thread_pool",
        ":topology",
    ],
)

cc_test(
    name = "hash_bench",
    size = "medium",
    timeout = "long",
    srcs = ["hwy/contrib/hash/hash_bench.cc"],
    copts = COPTS + HWY_TEST_COPTS,
    local_defines = ["HWY_IS_TEST"],
    tags = [
        "manual",
        "notap",
    ],
    deps = HWY_TEST_DEPS + [
        ":hash",
        ":random",
    ],
)

cc_test(
    name = "lemac_bench",
    size = "medium",
    timeout = "long",
    srcs = ["hwy/contrib/hash/lemac_bench.cc"],
    copts = COPTS + HWY_TEST_COPTS,
    local_defines = ["HWY_IS_TEST"],
    tags = [
        "manual",
        "notap",
    ],
    deps = HWY_TEST_DEPS + [
        ":lemac",
    ],
)

cc_test(
    name = "phast_bench",
    size = "medium",
    timeout = "long",
    srcs = ["hwy/contrib/hash/phast_bench.cc"],
    copts = COPTS + HWY_TEST_COPTS,
    local_defines = ["HWY_IS_TEST"],
    tags = [
        "manual",
        "notap",
    ],
    deps = HWY_TEST_DEPS + [
        ":cuckoo",
        ":hash",
        ":phast",
        ":profiler",
        ":random",
        ":robust_statistics",
        ":shardmul",
        ":thread_pool",
        ":topology",
        # Placeholder for flat_hash_set, do not remove
        # Placeholder2 for flat_hash_set, do not remove
    ],
)

filegroup(
    name = "testdata",
    srcs = glob(["hwy/contrib/testdata/*"]),
)

# Numeric, binary, and multilingual UTF-8 inputs (raw arrays, audio, weights,
# executables, UTF-8 text). Separate from `testdata` because tools treat that
# directory as the baseline corpus. The glob does not include the scripts and
# docs in numeric/provenance/.
filegroup(
    name = "testdata_numeric",
    srcs = glob(["hwy/contrib/testdata/numeric/*"]),
)

cc_test(
    name = "iguana_bench",
    size = "medium",
    timeout = "long",
    srcs = ["hwy/contrib/iguana/iguana_bench.cc"],
    copts = COPTS + HWY_TEST_COPTS,
    data = [
        ":testdata",
    ],
    local_defines = ["HWY_IS_TEST"],
    tags = [
        "manual",
        "notap",
    ],
    deps = HWY_TEST_DEPS + [
        ":iguana",
        ":iguana_ans",
        ":thread_pool",
    ],
)

cc_test(
    name = "cuckoo_load_factor_sweep",
    srcs = ["hwy/contrib/hash/cuckoo_load_factor_sweep.cc"],
    copts = COPTS,
    deps = [
        ":cuckoo",
        ":hash",
        ":hwy",
        ":random",
        ":thread_pool",
        ":timer",
        ":topology",
    ],
)

# For manually building the tests we define here (:all does not work in --config=msvc)
test_suite(
    name = "hwy_ops_tests",
    tags = ["hwy_ops_test"],
)
