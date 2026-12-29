# Change Log

All notable changes to this project will be documented in this file. This
project adheres to [Semantic Versioning](http://semver.org/).

## \[Unreleased\]

### Added

- Add support for FP4 (e2m1) and FP6 (e2m3, e3m2) input types on sm_120a and
  sm_121a GPUs through warp-level mma.sync instructions with kind::f8f6f4
- Benchmark command line accepts float4e2m1, float6e2m3 and float6e3m2
- Run the CUDA test workflow on a B4000 (sm_120) in addition to the AD4000
- Run the HIP test and benchmark workflows on a W7700 (RDNA3) and an R9700
  (RDNA4)
- Document `LLVM_PATH` for ROCm installations outside `/opt/rocm`

### Changed

- The numeric values of the `ValueType` enumerators changed because the enum
  is in alphabetical order. Code must use the enumerator names; hardcoded
  integers would now mean something else.
- Fix out-of-bounds memory access in the packing benchmark in the pack
  direction, which caused a GPU memory access fault on AMD GPUs for large sizes.
- Update xtl to 0.8.2 and xtensor to 0.27.1, which fixes the CMake deprecation
  warnings about `cmake_minimum_required` that the old versions trigger.
  xtensor 0.26 moved its headers into subdirectories, so the includes changed.
- GEMM refuses float8 input on AMD GPUs, because the kernel does not support
  float8 on AMD yet
- Pin the default cudawrappers version to 1.1.0, overridable with
  `CUDAWRAPPERS_VERSION`
- Fix the opt GEMM test on AMD GPUs other than CDNA. It skipped all input
  types instead of only float32.

## \[0.2.1\] - 2026-04-28

- Let CMake install libraries and header files ([#57](https://github.com/nlesc-recruit/ccglib/pull/57)
- Update CI tune_cuda workflow for latest Kernel Tuner ([#57](https://github.com/nlesc-recruit/ccglib/pull/57)

## \[0.2.0\] - 2026-02-05

### Added

- Add support for FP8 e4m3 data type ([#24](https://github.com/nlesc-recruit/ccglib/pull/24))
- Add hardware support checks for FP8 ([#35](https://github.com/nlesc-recruit/ccglib/pull/35))
- Implement scaling with alpha/beta ([#31](https://github.com/nlesc-recruit/ccglib/pull/31))
- Add support for bfloat16 ([#20](https://github.com/nlesc-recruit/ccglib/pull/20))
- Add start-to-end pipeline class ([#17](https://github.com/nlesc-recruit/ccglib/pull/17))
- Add compatibility with HIP 7 ([#26](https://github.com/nlesc-recruit/ccglib/pull/26))
- Set PATH and CXX for HIP test workflow ([#28](https://github.com/nlesc-recruit/ccglib/pull/28))
- Guard tf32 for architectures that don't support it ([#23](https://github.com/nlesc-recruit/ccglib/pull/23))
- Add CI for tests on GPU hardware ([#1](https://github.com/nlesc-recruit/ccglib/pull/1))

### Changed

- Move direction and complex axis location arguments from packing.Run to constructor ([#25](https://github.com/nlesc-recruit/ccglib/pull/25))
- Release preparation ([#34](https://github.com/nlesc-recruit/ccglib/pull/34))
- Implement syncwarp for HIP\<7 ([#29](https://github.com/nlesc-recruit/ccglib/pull/29))
- Make type_selector compatible with sm70 (Tesla V100) ([#21](https://github.com/nlesc-recruit/ccglib/pull/21))
- Cleanup type selector ([#11](https://github.com/nlesc-recruit/ccglib/pull/11))
- Fix compilation of benchmark in HIP mode when host compiler != hipcc ([#18](https://github.com/nlesc-recruit/ccglib/pull/18))
- Fix benchmark ([#12](https://github.com/nlesc-recruit/ccglib/pull/12))

## \[0.1.0\] - 2025-09-30

First release.
