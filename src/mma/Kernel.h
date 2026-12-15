#ifndef MMA_KERNEL_H_
#define MMA_KERNEL_H_

#if defined(__HIP__)
#include <hip/hip_runtime.h>
#else
#include <cuda_runtime.h>
#endif

#include <string>

#include <ccglib/common/precision.h>
#include <ccglib/gemm/variant.h>
#include <cudawrappers/cu.hpp>

namespace ccglib::mma {

class Kernel {
public:
  struct Parameters {
    size_t m_per_block;
    size_t m_per_warp;
    size_t m_per_wmma;

    size_t n_per_block;
    size_t n_per_warp;
    size_t n_per_wmma;

    size_t k_per_wmma;

    size_t nbuffer;
  };

  // The problem size and device are used to select the tuning parameters
  Kernel(Precision precision, const Variant &variant, cu::Device &device,
         size_t B, size_t M, size_t N, size_t K);

  dim3 GetThreads(cu::Device &device) const;
  std::string GetSource() const;
  Parameters GetParameters() const { return parameters_; };
  std::string GetName() const;
  const Precision &GetPrecision() const { return precision_; }

private:
  const Precision precision_;
  const Variant &variant_;
  Parameters parameters_;

  template <ValueType T> Parameters GetCompileParameters() const;

  void SetParameters(const Precision precision);

  // Replace the default parameters by those from a wisdom file, if available
  void LoadWisdom(cu::Device &device, size_t B, size_t M, size_t N, size_t K);

  template <ValueType T> std::string GetSource() const;
};

} // namespace ccglib::mma

#endif // MMA_KERNEL_H_