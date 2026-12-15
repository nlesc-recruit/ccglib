#include <cstdlib>
#include <stdexcept>
#include <string_view>
#include <vector>

#include "Kernel.h"

#include <kernel_launcher/wisdom.hpp>

namespace {

// Name of a type as used in the key of a wisdom file
std::string ToString(ccglib::ValueType type) {
  switch (type) {
  case ccglib::ValueType::int1:
    return "int1";
  case ccglib::ValueType::int32:
    return "int32";
  case ccglib::ValueType::bfloat16:
    return "bfloat16";
  case ccglib::ValueType::float4e2m1:
    return "float4e2m1";
  case ccglib::ValueType::float6e2m3:
    return "float6e2m3";
  case ccglib::ValueType::float6e3m2:
    return "float6e3m2";
  case ccglib::ValueType::float8e4m3:
    return "float8e4m3";
  case ccglib::ValueType::float8e5m2:
    return "float8e5m2";
  case ccglib::ValueType::float16:
    return "float16";
  case ccglib::ValueType::float32:
    return "float32";
  default:
    throw std::runtime_error("Unknown value type");
  }
}

} // namespace

namespace ccglib::mma {

Kernel::Kernel(Precision precision, const Variant &variant, cu::Device &device,
               size_t B, size_t M, size_t N, size_t K)
    : precision_(precision), variant_(variant) {
  SetParameters(precision);
  LoadWisdom(device, B, M, N, K);
};

dim3 Kernel::GetThreads(cu::Device &device) const {
  const unsigned warp_size = device.getAttribute(CU_DEVICE_ATTRIBUTE_WARP_SIZE);
  return dim3(warp_size, parameters_.n_per_block / parameters_.n_per_warp,
              parameters_.m_per_block / parameters_.m_per_warp);
}

void Kernel::SetParameters(Precision precision) {
  switch (precision.input_type) {
  case ValueType::float4e2m1:
    parameters_ = Kernel::GetCompileParameters<ValueType::float4e2m1>();
    break;
  case ValueType::float6e2m3:
    parameters_ = Kernel::GetCompileParameters<ValueType::float6e2m3>();
    break;
  case ValueType::float6e3m2:
    parameters_ = Kernel::GetCompileParameters<ValueType::float6e3m2>();
    break;
  case ValueType::float8e4m3:
    parameters_ = Kernel::GetCompileParameters<ValueType::float8e4m3>();
    break;
  case ValueType::float8e5m2:
    parameters_ = Kernel::GetCompileParameters<ValueType::float8e5m2>();
    break;
  case ValueType::float16:
    parameters_ = Kernel::GetCompileParameters<ValueType::float16>();
    break;
  case ValueType::bfloat16:
    parameters_ = Kernel::GetCompileParameters<ValueType::bfloat16>();
    break;
  case ValueType::float32:
    parameters_ = Kernel::GetCompileParameters<ValueType::float32>();
    break;
  case ValueType::int1:
    parameters_ = Kernel::GetCompileParameters<ValueType::int1>();
    break;
  default:
    throw std::runtime_error(
        "No kernel parameters available for selected precision");
  }
}

void Kernel::LoadWisdom(cu::Device &device, size_t B, size_t M, size_t N,
                        size_t K) {
  namespace kl = kernel_launcher;

  const char *wisdom_dir = std::getenv("CCGLIB_WISDOM_DIR");
  if (wisdom_dir == nullptr || *wisdom_dir == '\0') {
    return;
  }

  // The current parameters are the defaults, these are used if there is no
  // suitable record in the wisdom file.
  const std::vector<kl::Primitive> sizes = {8, 16, 32, 64, 128, 256};
#if defined(__HIP_PLATFORM_AMD__)
  // The kernels support only a single buffer on AMD
  const std::vector<kl::Primitive> nbuffers = {parameters_.nbuffer};
#else
  const std::vector<kl::Primitive> nbuffers = {1, 2, 4, 8};
#endif

  kl::ConfigSpace space;
  const auto m_per_block =
      space.tune("M_PER_BLOCK", sizes, parameters_.m_per_block);
  const auto n_per_block =
      space.tune("N_PER_BLOCK", sizes, parameters_.n_per_block);
  const auto m_per_warp =
      space.tune("M_PER_WARP", sizes, parameters_.m_per_warp);
  const auto n_per_warp =
      space.tune("N_PER_WARP", sizes, parameters_.n_per_warp);
  space.tune("NBUFFER", nbuffers, parameters_.nbuffer);

  // Skip records that do not result in a valid kernel
  const int warp_size = device.getAttribute(CU_DEVICE_ATTRIBUTE_WARP_SIZE);
  const int max_threads =
      device.getAttribute(CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK);
  space.restriction(m_per_block % m_per_warp == 0);
  space.restriction(n_per_block % n_per_warp == 0);
  space.restriction(m_per_warp % parameters_.m_per_wmma == 0);
  space.restriction(n_per_warp % parameters_.n_per_wmma == 0);
  space.restriction((m_per_block / m_per_warp) * (n_per_block / n_per_warp) *
                        warp_size <=
                    max_threads);
  // The int1 kernel does not support padding
  if (precision_.input_type == ValueType::int1) {
    space.restriction(M % m_per_block == 0);
    space.restriction(N % n_per_block == 0);
  }

  const std::string key = GetName() + "_" + ToString(precision_.input_type) +
                          "_to_" + ToString(precision_.output_type);
  kl::ProblemKey problem(std::string_view(key), M, N, K);
  problem.features.add("BATCH_SIZE", B);

  const kl::GPUArch arch =
      kl::GPUArch::of(kl::GPUDevice(static_cast<CUdevice>(device)));
  kl::WisdomResult result;
  const kl::Config config = kl::load_wisdom_config(
      std::string_view(wisdom_dir), arch, space, problem, &result);

  parameters_.m_per_block = config["M_PER_BLOCK"].to<size_t>();
  parameters_.n_per_block = config["N_PER_BLOCK"].to<size_t>();
  parameters_.m_per_warp = config["M_PER_WARP"].to<size_t>();
  parameters_.n_per_warp = config["N_PER_WARP"].to<size_t>();
  parameters_.nbuffer = config["NBUFFER"].to<size_t>();
}

std::string Kernel::GetSource() const {
  // precision determines in which file the kernel resides
  switch (precision_.input_type) {
  case ValueType::float4e2m1:
    return Kernel::GetSource<ValueType::float4e2m1>();
  case ValueType::float6e2m3:
    return Kernel::GetSource<ValueType::float6e2m3>();
  case ValueType::float6e3m2:
    return Kernel::GetSource<ValueType::float6e3m2>();
  case ValueType::float8e4m3:
    return Kernel::GetSource<ValueType::float8e4m3>();
  case ValueType::float8e5m2:
    return Kernel::GetSource<ValueType::float8e5m2>();
  case ValueType::float16:
    return Kernel::GetSource<ValueType::float16>();
  case ValueType::bfloat16:
    return Kernel::GetSource<ValueType::bfloat16>();
  case ValueType::float32:
    return Kernel::GetSource<ValueType::float32>();
  case ValueType::int1:
    return Kernel::GetSource<ValueType::int1>();
  default:
    throw std::runtime_error("Selected GEMM precision is not available");
  }
}

std::string Kernel::GetName() const {
  switch (variant_) {
  case ccglib::mma::basic:
    return "wmma_complex_gemm_basic";
  case ccglib::mma::opt:
    return "wmma_complex_gemm_opt";
  default:
    throw std::runtime_error("Selected GEMM variant is not available");
  }
}

} // end namespace ccglib::mma
