// SPDX-License-Identifier: Apache-2.0
// W4A16 projection for SM75. Unpack in shared memory, accumulate on tensor cores.
#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/csrc/utils/pybind.h>
#include <cuda_fp16.h>
#include <mma.h>
#include <algorithm>
#include <optional>

namespace {
using namespace nvcuda;
constexpr int BN = 64;
constexpr int BM = 16;
constexpr int GROUP = 128;
constexpr int THREADS = 128;

// One CTA multiplies a 16-row activation tile by 64 output columns. A warp
// owns a 16x16 accumulator. Different CTAs can cover disjoint K groups.
__global__ void project_tile(const half* x, const unsigned* weights, const unsigned* zeros,
                             const half* scales, const half* bias, half* y, float* partials,
                             int M, int N, int K, int splits) {
    __shared__ __align__(32) half a[BM][24];
    __shared__ __align__(32) half b[16][BN + 8];
    __shared__ __align__(32) float tile[BM][BN];
    __shared__ half group_scales[BN];
    __shared__ unsigned group_zeros[BN / 8];
    int tid = threadIdx.x;
    int warp = tid / 32;
    int n0 = blockIdx.x * BN;
    int m0 = blockIdx.y * BM;
    int split = blockIdx.z;
    int groups = K / GROUP;
    int lo = groups * split / splits;
    int hi = groups * (split + 1) / splits;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
    wmma::fill_fragment(acc, 0.0f);
    for (int group = lo; group < hi; ++group) {
        if (tid < BN)
            group_scales[tid] = n0 + tid < N ? scales[group * N + n0 + tid] : __float2half(0.f);
        if (tid < BN / 8)
            group_zeros[tid] = n0 / 8 + tid < N / 8 ? zeros[group * (N / 8) + n0 / 8 + tid] : 0;
        __syncthreads();
        for (int offset = 0; offset < GROUP; offset += 16) {
            int k0 = group * GROUP + offset;
            // Each thread expands one word into eight consecutive output columns.
            int k_local = tid / (BN / 8);
            int n_local = (tid % (BN / 8)) * 8;
            unsigned word = n0 + n_local < N
                ? weights[(k0 + k_local) * (N / 8) + (n0 + n_local) / 8] : 0;
            unsigned zero = group_zeros[n_local / 8];
            #pragma unroll
            for (int lane = 0; lane < 8; ++lane) {
                int shift = 4 * (lane / 2 + (lane & 1) * 4);
                int diff = int((word >> shift) & 15) - int((zero >> shift) & 15);
                b[k_local][n_local + lane] = __hmul(__int2half_rn(diff), group_scales[n_local + lane]);
            }
            #pragma unroll
            for (int index = tid; index < BM * 16; index += THREADS) {
                int r = index / 16;
                int c = index % 16;
                a[r][c] = m0 + r < M ? x[(m0 + r) * K + k0 + c] : __float2half(0.f);
            }
            __syncthreads();
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> av;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> bv;
            wmma::load_matrix_sync(av, &a[0][0], 24);
            wmma::load_matrix_sync(bv, &b[0][16 * warp], BN + 8);
            wmma::mma_sync(acc, av, bv, acc);
            __syncthreads();
        }
    }
    wmma::store_matrix_sync(&tile[0][16 * warp], acc, BN, wmma::mem_row_major);
    __syncthreads();
    for (int index = tid; index < BM * BN; index += THREADS) {
        int m = m0 + index / BN, n = n0 + index % BN;
        if (m >= M || n >= N) continue;
        float value = tile[index / BN][index % BN];
        if (splits == 1)
            y[m * N + n] = __float2half_rn(value + (bias ? __half2float(bias[n]) : 0.f));
        else
            partials[(split * M + m) * N + n] = value;
    }
}

__global__ void reduce_splits(const float* partials, const half* bias, half* y,
                              int size, int N, int splits) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= size) return;
    float sum = bias ? __half2float(bias[i % N]) : 0.f;
    for (int split = 0; split < splits; ++split) sum += partials[split * size + i];
    y[i] = __float2half_rn(sum);
}

at::Tensor project(at::Tensor x, at::Tensor w, at::Tensor z, at::Tensor scales,
                   std::optional<at::Tensor> bias) {
    TORCH_CHECK(x.is_cuda() && x.dim() == 2 && x.scalar_type() == at::kHalf && x.is_contiguous(),
                "Expected a contiguous FP16 CUDA activation matrix");
    const c10::cuda::CUDAGuard device_guard(x.device());
    int64_t m = x.size(0), k = x.size(1), n = scales.size(1);
    TORCH_CHECK(w.device() == x.device() && z.device() == x.device() && scales.device() == x.device()
                && w.is_contiguous() && z.is_contiguous() && scales.is_contiguous()
                && w.scalar_type() == at::kInt && z.scalar_type() == at::kInt
                && scales.scalar_type() == at::kHalf && k > 0 && k % GROUP == 0 && n > 0 && n % 8 == 0
                && w.sizes() == at::IntArrayRef({k, n/8}) && z.sizes() == at::IntArrayRef({k/GROUP, n/8})
                && scales.sizes() == at::IntArrayRef({k/GROUP, n}), "Invalid AWQ weight layout");
    TORCH_CHECK(!bias || (bias->device() == x.device() && bias->scalar_type() == at::kHalf
                && bias->is_contiguous() && bias->sizes() == at::IntArrayRef({n})), "Invalid AWQ bias");
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream(x.get_device());
    auto result = at::empty({m, n}, x.options());
    if (m == 0) return result;
    int64_t nb = (n + BN - 1) / BN, mb = (m + BM - 1) / BM;
    int splits = std::min<int64_t>({k / GROUP, 8, std::max<int64_t>(1, 160 / (nb * mb))});
    TORCH_CHECK(m*k <= INT_MAX && k*(n/8) <= INT_MAX && m*n*splits <= INT_MAX && mb <= 65535,
                "AWQ matrix exceeds kernel indexing capacity");
    at::Tensor tmp;
    float* partials = nullptr;
    if (splits > 1) {
        tmp = at::empty({splits, m, n}, x.options().dtype(at::kFloat));
        partials = tmp.data_ptr<float>();
    }
    const half* bp = bias ? reinterpret_cast<const half*>(bias->data_ptr<at::Half>()) : nullptr;
    auto yp = reinterpret_cast<half*>(result.data_ptr<at::Half>());
    project_tile<<<dim3(nb, mb, splits), THREADS, 0, stream>>>(
        reinterpret_cast<const half*>(x.data_ptr<at::Half>()),
        reinterpret_cast<const unsigned*>(w.data_ptr<int32_t>()),
        reinterpret_cast<const unsigned*>(z.data_ptr<int32_t>()),
        reinterpret_cast<const half*>(scales.data_ptr<at::Half>()), bp, yp, partials, m, n, k, splits);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    if (splits > 1) {
        reduce_splits<<<(m*n + 255)/256, 256, 0, stream>>>(partials, bp, yp, m*n, n, splits);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return result;
}
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    module.def("project", &project);
}
