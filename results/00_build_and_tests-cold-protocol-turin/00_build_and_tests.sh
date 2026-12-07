#!/usr/bin/env bash
# Step 00: clean build and unit/integration tests.
#  * Native build in $BUILD (default build/; ARC jobs: build-<partition>).
#  * Apple Silicon: also builds the x86-64 AVX2 kernels and runs the tests under
#    Rosetta 2 (single-threaded: Homebrew's libomp is arm64-only).
#  * Linux x86 with VNNI: also builds with VNNI disabled ($BUILD-novnni), so both
#    x86 INT8 dot-product paths (vpdpbusd and maddubs+madd) are tested natively
#    (decisions.md D-37).
set -u
cd "$(dirname "$0")/../.."
source scripts/lib_record.sh
BUILD=${BUILD:-build}
step_init results/00_build_and_tests "$0"

record clean make clean BUILD="$BUILD"
record build make -j8 BUILD="$BUILD"
record test "$BUILD"/ffn_test

if [[ "$(uname -s)" == Darwin && "$(uname -m)" == arm64 ]]; then
  X86=(BUILD=build-x86 "ARCH=-arch x86_64 -mavx2 -mfma" OPENMP=0 OPENBLAS=0)
  record clean_x86 make clean "${X86[@]}"
  record build_x86 make -j8 "${X86[@]}"
  record test_x86_rosetta arch -x86_64 ./build-x86/ffn_test
fi

if [[ "$(uname -s)" == Linux ]] && grep -qwE 'avx512_vnni|avx_vnni' /proc/cpuinfo; then
  NOVNNI=(BUILD="$BUILD-novnni" "ARCH=-march=native -mno-avx512vnni -mno-avxvnni")
  record clean_novnni make clean "${NOVNNI[@]}"
  record build_novnni make -j8 "${NOVNNI[@]}"
  record test_novnni "$BUILD-novnni"/ffn_test
fi
