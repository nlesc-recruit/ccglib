# ccglib
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.17233122.svg)](https://doi.org/10.5281/zenodo.17233122)
[![CI status linting](https://img.shields.io/github/actions/workflow/status/nlesc-recruit/ccglib/linting.yml?label=linting)](https://github.com/nlesc-recruit/ccglib/actions/workflows/linting.yml)
[![CI status cuda](https://img.shields.io/github/actions/workflow/status/nlesc-recruit/ccglib/test_cuda.yml?label=test%20CUDA%20%28A4000%29)](https://github.com/nlesc-recruit/ccglib/actions/workflows/test_cuda.yml)
[![CI status hip](https://img.shields.io/github/actions/workflow/status/nlesc-recruit/ccglib/test_hip.yml?label=test%20HIP%20%28W7700%29)](https://github.com/nlesc-recruit/ccglib/actions/workflows/test_hip.yml)

The Complex Common GEMM Library (ccglib) provides a simple C++ interface for complex-valued matrix multiplication on GPU tensor and matrix cores, supporting both CUDA and HIP.

## Requirements

- NVIDIA: Any GPU with tensor cores and support for asynchronous memory copies, i.e. Ampere generation or newer.
- AMD: Any GPU with matrix cores, i.e. CDNA1 or newer, RDNA3 or newer.

Software | Minimum version
-------- | ---------------
CUDA     | 11.0
ROCm     | 6.1
CMake    | 3.20

Note: Certain input/output types are only supported by specific GPU architectures, see the [table below](#supported-data-types-and-matrix-layouts) for details.

Note: If ROCm is not installed in `/opt/rocm`, for example as an environment module, the runtime compilation of kernels can fail with `'limits.h' file not found`. Set `LLVM_PATH` to the LLVM directory of your ROCm installation, for example `export LLVM_PATH=$ROCM_PATH/llvm`.

## Installation
CMake is used to build ccglib. It can either be built as a library, or used in another project as external dependency through CMake.
To build ccglib locally, run:
```shell
git clone https://git.astron.nl/RD/recruit/ccglib
cd ccglib
cmake -S . -B build
make -C build
```

To use ccglib as an external dependency, add the following to the `CMakeLists.txt` file of your project:
```cmake
include(FetchContent)

FetchContent_Declare(
  ccglib
  GIT_REPOSITORY https://git.astron.nl/RD/recruit/ccglib
  GIT_TAG main)
FetchContent_MakeAvailable(ccglib)
```

Then link ccglib into your executable or library with:
```cmake
target_link_libraries(<your_target> ccglib)
```

The following build options are available:
Option                      | Description | Default
------                      | ----------- | -------
`CCGLIB_BACKEND`            | GPU backend API to use, either `CUDA` or `HIP`                                                  | `CUDA`
`CCGLIB_BUILD_TESTING`      | Build the test suite. In HIP mode, it may be required to use `hipcc` as the host compiler.      | `OFF`
`CCGLIB_BUILD_BENCHMARK`    | Build the benchmark suite                                                                       | `OFF`
`CCGLIB_BENCHMARK_WITH_PMT` | Enable [Power Measurement Toolkit](https://git.astron.nl/RD/pmt) support in the benchmark suite | `OFF`

## Supported data types and matrix layouts
ccglib supports a range of input/output data types, depending on the available hardware:

Input type             | Output type                | NVIDIA              | AMD | Notes
----------             | -----------                | ------              | -   | -
float4e2m1             | float32                    | sm_120a/sm_121a     | ❌ | Values must be stored byte-padded with the 4-bit code in bits 5:2
float6e2m3/float6e3m2  | float32                    | sm_120a/sm_121a     | ❌ | Values must be stored byte-padded with the 6-bit code in bits 5:0
float8e4m3/float8e5m2  | float32                    | Ada or newer        | ❌ | Not yet implemented for AMD
bfloat16               | bfloat16/float32           | float32 output only | ✅ | -
float16                | float32/float16            | ✅                  | ✅ | -
float32                | float32/bfloat16/float16\* | ❌                  | CDNA only  | | -
tensorfloat            | float32/float16\*          | Ampere or newer     | ❌ | Input data must be in float32 format, conversion to tensorfloat is automatic
int1                   | int32                      | ✅                  | ❌ | Input bits must be packed into int32 values. ccglib provides a tool to do this

\* bfloat16/float16 output is native float32 output downcasted to bfloat16/float16.


With matrix-matrix multiplication defined as `C = A x B`, ccglib requires the A matrix to be in row-major format and the B matrix to be in column-major format. The C matrix can be either row-major or column-major.

The real and imaginary samples can either be interleaved (i.e. the complex axis is the fastest changing axis) or planar (i.e. the complex axis is the slowest changing axis of a single matrix).

Two variants of the GEMM are provided: a basic and an optimized version. The basic GEMM requires the input to be in planar format and the output is planar as well. The optimized GEMM has a complicated input format. A transpose operation is provided to convert input matrices of either interleaved or planar format to the format required by the optimized GEMM. The output can be either planar or interleaved, with planar providing the best performance.

ccglib supports running multiple GEMM operations at once using a batch size parameter. The matrices must be stored contiguous in device memory. The output will be a set of matrices contiguous in memory as well.

As as example, consider a row-major A matrix of `M` rows and `K` colums, a column-major B matrix of `K` rows and `N` columns, and a resulting row-major C matrix of `M` rows and `N` columns. With planar complex samples, the shapes of the matrices for a basic GEMM are as follows:
- A: `BATCH x COMPLEX x M x K`
- B: `BATCH x COMPLEX x N x K`
- C: `BATCH x COMPLEX x M x N`


## Example usage
Refer to the examples folder for typical usage examples.

ccglib uses [cudawrappers](https://github.com/nlesc-recruit/cudawrappers) to provide a unified interface to CUDA and HIP. Refer to the [cudawrappers documentation](https://cudawrappers.readthedocs.io/en/latest/) for more details.

## Testing
To build and run the test suite, set `CCGLIB_BUILD_TESTING` and run `ctest`. The tests need a GPU. For an AMD GPU, also add `-DCCGLIB_BACKEND=HIP`.
```shell
cmake -S . -B build -DCCGLIB_BUILD_TESTING=ON
cmake --build build
ctest --test-dir build --output-on-failure
```
## Benchmarking
To build the benchmark suite, set `CCGLIB_BUILD_BENCHMARK`. This builds three programs in `build/benchmark`: `benchmark_gemm`, `benchmark_transpose` and `benchmark_packing`. The examples below give only the required options.
```shell
cmake -S . -B build -DCCGLIB_BUILD_BENCHMARK=ON
cmake --build build
build/benchmark/benchmark_gemm -m 1024,2048,4096 -n 1024,2048,4096 -k 1024,2048,4096 --precision_in float16
build/benchmark/benchmark_transpose -m 1024,2048,4096 -n 1024,2048,4096 --precision float16
build/benchmark/benchmark_packing -n 1048576,16777216,67108864
```

The size options (`-m`, `-n`, `-k`) take a comma-separated list. The program pairs the lists by position and runs one benchmark for each position. A list with one value applies to all positions. The GPU must support the selected precision, see the [table above](#supported-data-types-and-matrix-layouts).

These options apply to all three programs:
Option                 | Description | Default
------                 | ----------- | -------
`--benchmark_duration` | Approximate duration of each size, in seconds                                                       | `4`
`--nr_benchmarks`      | Number of times to run the full set of sizes                                                        | `1`
`--csv`                | Write the results in CSV format. The estimated total duration goes to stderr, not to the results    | off
`--device`             | GPU device ID                                                                                       | `0`
`--measure_power`      | Measure the power usage. Only available if built with `CCGLIB_BENCHMARK_WITH_PMT`                   | off
`-h`, `--help`         | Show all options                                                                                    | -

`benchmark_gemm` options:
Option            | Description | Default
------            | ----------- | -------
`-m`, `-n`, `-k`  | Size(s) of the M, N and K axes                                                                   | required
`--precision_in`  | Input precision: `float32`, `float16`, `float4e2m1`, `float6e2m3`, `float6e3m2`, `float8e4m3`, `float8e5m2` or `int1` | required
`--precision_out` | Output precision: `float32`, `float16` or `int1`                                                 | `float32`
`-b`              | Size of the batch axis                                                                           | `1`
`--variant`       | GEMM kernel variant: `basic` or `opt`                                                            | `opt`
`--complex_axis`  | Location of the complex axis: `planar` or `interleaved`                                          | `planar`
`--pad`           | Pad the input if its size is not a multiple of the tile size                                     | off

`benchmark_transpose` options:
Option           | Description | Default
------           | ----------- | -------
`-m`, `-n`       | Size(s) of the M and N axes                                                                     | required
`--precision`    | Precision of the GEMM that uses the transposed data, with the same values as `--precision_in`  | required
`-b`             | Size of the batch axis                                                                          | `1`
`--variant`      | GEMM kernel variant: `basic` or `opt`                                                           | `opt`
`--complex_axis` | Location of the complex axis: `planar` or `interleaved`                                         | `planar`
`--pad`          | Pad the input if its size is not a multiple of the tile size                                    | off

`benchmark_packing` options:
Option        | Description | Default
------        | ----------- | -------
`-n`          | Size(s) of the N axis                                                                           | required
`--direction` | Packing direction: `pack` or `unpack`                                                           | `pack`
