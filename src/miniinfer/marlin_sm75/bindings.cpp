// SPDX-License-Identifier: Apache-2.0
#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>

void launch_marlin(void*, void*, void*, void*, void*, void*, void*,
                   int, int, int, int, int, cudaStream_t);

at::Tensor project(at::Tensor x, at::Tensor w, at::Tensor scales, at::Tensor zeros,
                   at::Tensor locks, at::Tensor scratch) {
  TORCH_CHECK(x.is_cuda() && x.dim() == 2 && x.scalar_type() == at::kHalf && scales.dim() == 2);
  const c10::cuda::CUDAGuard guard(x.device());
  const auto k = x.size(1), n = scales.size(1), m = x.size(0);
  for (const auto& tensor : {x, w, scales, zeros, locks, scratch})
    TORCH_CHECK(tensor.device() == x.device() && tensor.is_contiguous()
                && reinterpret_cast<uintptr_t>(tensor.data_ptr()) % 16 == 0);
  TORCH_CHECK(k > 0 && k % 128 == 0 && n > 0 && n % 64 == 0 &&
              k * n <= INT_MAX && m * n <= INT_MAX && m * k <= INT_MAX);
  TORCH_CHECK(w.scalar_type() == at::kInt && w.sizes() == at::IntArrayRef({k/16, 2*n}));
  TORCH_CHECK(scales.scalar_type() == at::kHalf && scales.size(0) == k/128);
  TORCH_CHECK(zeros.scalar_type() == at::kInt && zeros.sizes() == at::IntArrayRef({k/128, n/8}));
  int sms, major, minor;
  const int dev = x.get_device();
  C10_CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
  C10_CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev));
  C10_CUDA_CHECK(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev));
  TORCH_CHECK(major == 7 && minor == 5, "Marlin extension requires SM75");
  TORCH_CHECK(locks.scalar_type() == at::kInt && locks.numel() >= sms);
  TORCH_CHECK(scratch.scalar_type() == at::kFloat && scratch.numel() >= sms * 64 * 256);
  auto output = at::empty({m, n}, x.options());
  if (m) {
    launch_marlin(x.data_ptr(), w.data_ptr(), output.data_ptr(), scratch.data_ptr(), scales.data_ptr(),
                  zeros.data_ptr(), locks.data_ptr(), m, n, k, dev, sms, c10::cuda::getCurrentCUDAStream(dev));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  return output;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) { module.def("project", &project); }
