#include <cassert>
#include <cmath>
#include <complex>
#include <iostream>

#include <cudawrappers/cu.hpp>
#include <cudawrappers/nvrtc.hpp>

#include <ccglib/common/arch.h>
#include <ccglib/common/helper.h>
#include <ccglib/common/precision.h>
#include <ccglib/gemm/mma.h>

#include "Kernel.h"

namespace ccglib::mma {

class GEMM::Impl {
public:
  Impl(size_t B_, size_t M_, size_t N_, size_t K_, cu::Device &device_,
       cu::Stream &stream_, Precision precision, Variant variant,
       ComplexAxisLocation c_complex_axis_location, MemOrder c_mem_order,
       MemOrder a_mem_order, MemOrder b_mem_order, std::complex<float> alpha,
       std::complex<float> beta);

  void Run(cu::DeviceMemory &d_a, cu::DeviceMemory &d_b, cu::DeviceMemory &d_c);

private:
  void check_support();
  void compile_kernel();

  ComplexAxisLocation c_complex_axis_location_;
  MemOrder a_mem_order_;
  MemOrder b_mem_order_;
  MemOrder c_mem_order_;
  Variant variant_;
  Kernel kernel_;

  size_t B_;
  size_t K_;
  size_t M_;
  size_t N_;
  std::complex<float> alpha_;
  std::complex<float> beta_;

  dim3 threads_;
  dim3 grid_;

  cu::Device &device_;
  cu::Stream &stream_;

  std::unique_ptr<cu::Module> module_;
  std::unique_ptr<cu::Function> function_;
};

GEMM::Impl::Impl(size_t B_, size_t M_, size_t N_, size_t K_,
                 cu::Device &device_, cu::Stream &stream_, Precision precision,
                 Variant variant, ComplexAxisLocation c_complex_axis_location,
                 MemOrder a_mem_order, MemOrder b_mem_order,
                 MemOrder c_mem_order, std::complex<float> alpha,
                 std::complex<float> beta)
    : B_(B_), M_(M_), N_(N_), K_(K_), device_(device_), stream_(stream_),
      c_complex_axis_location_(c_complex_axis_location), variant_(variant),
      c_mem_order_(c_mem_order), a_mem_order_(a_mem_order),
      b_mem_order_(b_mem_order), alpha_(alpha), beta_(beta),
      kernel_(Kernel(precision, variant)) {
  const Kernel::Parameters parameters = kernel_.GetParameters();
  threads_ = kernel_.GetThreads(device_);
  grid_ = dim3(ccglib::helper::ceildiv(N_, parameters.n_per_block),
               ccglib::helper::ceildiv(M_, parameters.m_per_block), B_);

  const bool precision_is_int1 = (precision.input_type == ValueType::int1);
  const bool variant_is_basic = variant == Variant::basic;
  const bool c_complex_axis_is_last =
      c_complex_axis_location == ComplexAxisLocation::complex_interleaved;

  if (variant_is_basic && c_complex_axis_is_last) {
    throw std::runtime_error(
        "complex-interleaved output is not supported in basic variant");
  }

  check_support();

#if defined(DEBUG)
  std::cout << "Problem size (B, M, N, K): (" << B_ << ", " << M_ << ", " << N_
            << ", " << K_ << ")" << std::endl;
  std::cout << "Block sizes (m, n): (" << parameters.m_per_block << ", "
            << parameters.n_per_block << ")" << std::endl;
  std::cout << "Thread block size: (" << threads_.x << ", " << threads_.y
            << ", " << threads_.z << ")" << std::endl;
  std::cout << "Threads per block: " << threads_.x * threads_.y * threads_.z
            << std::endl;
  std::cout << "Grid size: (" << grid_.x << ", " << grid_.y << ", " << grid_.z
            << ")" << std::endl;
#endif
  compile_kernel();
}

void GEMM::Impl::Run(cu::DeviceMemory &d_a, cu::DeviceMemory &d_b,
                     cu::DeviceMemory &d_c) {
  const ccglib::Precision precision = kernel_.GetPrecision();

  std::vector<const void *> parameters = {d_c.parameter(), d_a.parameter(),
                                          d_b.parameter()};

  stream_.launchKernel(*function_, grid_.x, grid_.y, grid_.z, threads_.x,
                       threads_.y, threads_.z, 0, parameters);
}

void GEMM::Impl::check_support() {
  const ValuePrecision input_type = kernel_.GetPrecision().input_type;

  if (isVolta(device_)) {
    if (input_type == ValueType::int1) {
      throw std::runtime_error("Int1 input is not supported on Volta");
    } else if (input_type == ValueType::float32) {
      throw std::runtime_error("Float32 input is not supported on Volta");
    }
  }

  if (input_type == ValueType::float8e4m3 ||
      input_type == ValueType::float8e5m2) {
    if (!hasFP8(device_)) {
      throw std::runtime_error("Float8 input is not supported on this device");
    }
#if defined(__HIP_PLATFORM_AMD__)
    // rocWMMA has no fp8 wmma on CDNA3, only on RDNA4 (16x16x16). See
    // https://github.com/nlesc-recruit/ccglib/issues/73
    if (isCDNA3(device_)) {
      throw std::runtime_error("Float8 GEMM is not available on CDNA3");
    }
#endif
  }

  if (input_type == ValueType::float4e2m1) {
    if (!hasFP4(device_)) {
      throw std::runtime_error("Float4 input is not supported on this device");
    }
  }

  if (input_type == ValueType::float6e2m3 ||
      input_type == ValueType::float6e3m2) {
    if (!hasFP6(device_)) {
      throw std::runtime_error("Float6 input is not supported on this device");
    }
  }

  if (isUnsupported(device_)) {
    throw std::runtime_error("This architecture is not supported");
  }
}

void GEMM::Impl::compile_kernel() {
  std::string arch = device_.getArch();
  const unsigned warp_size =
      device_.getAttribute(CU_DEVICE_ATTRIBUTE_WARP_SIZE);

  const Kernel::Parameters parameters = kernel_.GetParameters();

  // Consumer/workstation Blackwell architecture-specific targets (sm_120a,
  // sm_121a) expose the complete instruction set of the family, including
  // the warp-level FP4 and FP6 instructions. Other targets are compiled
  // with their plain name.
  if (isBlackwellConsumer(arch)) {
    arch += 'a';
  }

  std::vector<std::string> options = {
    "-std=c++17",
#if defined(__HIP__)
    "--offload-arch=" + arch,
#else
    "-arch=" + arch,
#endif
    "-Dblock_size_x=" + std::to_string(threads_.x),
    "-Dblock_size_y=" + std::to_string(threads_.y),
    "-Dblock_size_z=" + std::to_string(threads_.z),
    "-DBATCH_SIZE=" + std::to_string(B_) + "UL",
    "-DM_GLOBAL=" + std::to_string(M_) + "UL",
    "-DN_GLOBAL=" + std::to_string(N_) + "UL",
    "-DK_GLOBAL=" + std::to_string(K_) + "UL",
    "-DK_PADDING=" + std::to_string(0) +
        "UL", // will be required when K is not a multiple of K_PER_WMMA
    "-DALPHA_REAL=" + std::to_string(alpha_.real()),
    "-DALPHA_IMAG=" + std::to_string(alpha_.imag()),
    "-DBETA_REAL=" + std::to_string(beta_.real()),
    "-DBETA_IMAG=" + std::to_string(beta_.imag()),
    "-DTYPE_IN=" + std::to_string(static_cast<ValueType>(
                       kernel_.GetPrecision().input_type)),
    "-DTYPE_OUT=" + std::to_string(static_cast<ValueType>(
                        kernel_.GetPrecision().output_type)),
    "-DNBIT_IN=" + std::to_string((kernel_.GetPrecision().GetInputBits())),
    "-DNBIT_OUT=" + std::to_string((kernel_.GetPrecision().GetOutputBits())),
    "-DWARP_SIZE=" + std::to_string(warp_size),
    "-DM_PER_BLOCK=" + std::to_string(parameters.m_per_block),
    "-DM_PER_WARP=" + std::to_string(parameters.m_per_warp),
    "-DM_PER_WMMA=" + std::to_string(parameters.m_per_wmma),
    "-DN_PER_BLOCK=" + std::to_string(parameters.n_per_block),
    "-DN_PER_WARP=" + std::to_string(parameters.n_per_warp),
    "-DN_PER_WMMA=" + std::to_string(parameters.n_per_wmma),
    "-DK_PER_WMMA=" + std::to_string(parameters.k_per_wmma),
    "-DNBUFFER=" + std::to_string(parameters.nbuffer)
  };

  const std::vector<std::string> cuda_include_paths = nvrtc::findIncludePaths();

  for (const auto &path : cuda_include_paths) {
    options.push_back("-I" + path);
  }

  const ValuePrecision input_type = kernel_.GetPrecision().input_type;
  if (input_type == ValueType::float4e2m1 ||
      input_type == ValueType::float6e2m3 ||
      input_type == ValueType::float6e3m2) {
    options.push_back("-DNEGATE_PADDED_SIGN");
  }

  if (c_complex_axis_location_ == ComplexAxisLocation::complex_planar) {
    options.push_back("-DC_COMPLEX_PLANAR");
  } else if (c_complex_axis_location_ ==
             ComplexAxisLocation::complex_interleaved) {
    options.push_back("-DC_COMPLEX_INTERLEAVED");
  }

  if (a_mem_order_ == MemOrder::row_major) {
    options.push_back("-DA_ROW_MAJOR");
  } else {
    options.push_back("-DA_COL_MAJOR");
  }

  if (b_mem_order_ == MemOrder::row_major) {
    options.push_back("-DB_ROW_MAJOR");
  } else {
    options.push_back("-DB_COL_MAJOR");
  }

  if (c_mem_order_ == MemOrder::row_major) {
    options.push_back("-DC_ROW_MAJOR");
  } else {
    options.push_back("-DC_COL_MAJOR");
  }

  if (alpha_.real() != 1 || alpha_.imag() != 0) {
    options.push_back("-DHAVE_ALPHA");
  }

  if (beta_.real() != 0 || beta_.imag() != 0) {
    options.push_back("-DHAVE_BETA");
  }

  nvrtc::Program program(kernel_.GetSource(), "gemm_kernel.cu");

  try {
    program.compile(options);
  } catch (nvrtc::Error &error) {
    std::cerr << program.getLog();
    throw;
  }

  module_ = std::make_unique<cu::Module>(
      static_cast<const void *>(program.getPTX().data()));
  function_ =
      std::make_unique<cu::Function>(*module_, kernel_.GetName().c_str());
}

GEMM::GEMM(const size_t B_, const size_t M_, const size_t N_, const size_t K_,
           cu::Device &device, cu::Stream &stream, const Precision precision,
           const Variant variant,
           const ComplexAxisLocation c_complex_axis_location,
           const MemOrder c_mem_order, const MemOrder a_mem_order,
           const MemOrder b_mem_order, const std::complex<float> alpha,
           const std::complex<float> beta)
    : impl_(std::make_unique<Impl>(B_, M_, N_, K_, device, stream, precision,
                                   variant, c_complex_axis_location,
                                   a_mem_order, b_mem_order, c_mem_order, alpha,
                                   beta)){};

GEMM::GEMM(const size_t B_, const size_t M_, const size_t N_, const size_t K_,
           CUdevice &device, CUstream &stream, const Precision precision,
           const Variant variant,
           const ComplexAxisLocation c_complex_axis_location,
           const MemOrder c_mem_order, const MemOrder a_mem_order,
           const MemOrder b_mem_order, const std::complex<float> alpha,
           const std::complex<float> beta)
    : device_(new cu::Device(device)), stream_(new cu::Stream(stream)) {
  impl_ = std::make_unique<Impl>(B_, M_, N_, K_, *device_, *stream_, precision,
                                 variant, c_complex_axis_location, a_mem_order,
                                 b_mem_order, c_mem_order, alpha, beta);
}

GEMM::~GEMM() = default;

void GEMM::Run(cu::DeviceMemory &d_a, cu::DeviceMemory &d_b,
               cu::DeviceMemory &d_c) {
  impl_->Run(d_a, d_b, d_c);
}

void GEMM::Run(CUdeviceptr d_a, CUdeviceptr d_b, CUdeviceptr d_c) {
  cu::DeviceMemory d_a_(d_a);
  cu::DeviceMemory d_b_(d_b);
  cu::DeviceMemory d_c_(d_c);
  impl_->Run(d_a_, d_b_, d_c_);
}

dim3 GEMM::GetDimensions(Precision precision, Variant variant) {
  const Kernel kernel(precision, variant);
  const Kernel::Parameters parameters = kernel.GetParameters();
  return dim3(parameters.m_per_block, parameters.n_per_block,
              parameters.k_per_wmma);
}

} // end namespace ccglib::mma
