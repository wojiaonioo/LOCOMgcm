#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <torch/extension.h>

#include <cstdint>
#include <limits>

#include "../_cuda_launch/launch_config.h"

namespace {

locomgcm::cuda_launch::LaunchConfigCache launch_config_cache;

// The kernel allocates no dynamic shared memory; the occupancy derivation
// still takes the callback.
size_t no_dynamic_shared_bytes(int) {
  return 0;
}

// The fixed block size this package launched before it used the shared
// derivation; reported as the derivation's reference candidate.
constexpr int kReferenceBlockSize = 32;

// Vertical-line Thomas apply of the CG3D preconditioner.
//
// Reference, cg3d_preconditioner.py apply_cg3d_preconditioner:
//   q[0] = zMC[0]*r[0]
//   q[k] = zMC[k]*(r[k] - zML[k]*q[k-1])        k = 1 .. nz-1
//   q[k] = q[k] - zMU[k]*q[k+1]                 k = nz-2 .. 0
//
// One thread per column (batch entry x horizontal cell) sweeps its own column
// twice.  The forward sweep stores level k-1 of q in the output once level k
// no longer needs it; level nz-1 leaves the loop in a register.  The backward
// sweep reads each level back from the address the same thread wrote.  No
// shared memory is used, so the column depth is bounded by device memory
// only.  The skeleton is _cg3d_fused/kernel.cu cg3d_thomas_mask_kernel_impl
// without its mask and folded dot product.  The three expressions and their
// operation order are the reference's; -fmad=false (_fast.py _CUDA_FLAGS)
// keeps every product and difference separately rounded, and an intermediate
// stored in global memory reads back the value that was written.
//
// zMC, zML and zMU are [nz, ny, nx] factors shared by every batch entry; r and
// q are [batch, nz, ny, nx]; all are contiguous (extension.cpp check_factors).
// Every index is int64.
template <typename scalar_t>
__global__ void cg3d_thomas_apply_kernel(
    const scalar_t* __restrict__ zMC,
    const scalar_t* __restrict__ zML,
    const scalar_t* __restrict__ zMU,
    const scalar_t* __restrict__ r,
    scalar_t* __restrict__ q,
    int64_t batch,
    int64_t nz,
    int64_t plane) {
  const int64_t t =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (t >= batch * plane) {
    return;
  }
  const int64_t cell = t % plane;
  const int64_t base = (t / plane) * nz * plane + cell;

  scalar_t previous = zMC[cell] * r[base];
  for (int64_t k = 1; k < nz; ++k) {
    const int64_t idx = base + k * plane;
    const int64_t cidx = cell + k * plane;
    q[idx - plane] = previous;
    previous = zMC[cidx] * (r[idx] - zML[cidx] * previous);
  }
  q[base + (nz - 1) * plane] = previous;
  for (int64_t k = nz - 2; k >= 0; --k) {
    const int64_t idx = base + k * plane;
    const int64_t cidx = cell + k * plane;
    previous = q[idx] - zMU[cidx] * previous;
    q[idx] = previous;
  }
}

}  // namespace

void cg3d_thomas_apply_launch(
    const torch::Tensor& zMC,
    const torch::Tensor& zML,
    const torch::Tensor& zMU,
    const torch::Tensor& r,
    torch::Tensor& q) {
  const int64_t batch = r.size(0);
  const int64_t nz = r.size(1);
  const int64_t plane = r.size(2) * r.size(3);
  const int64_t columns = batch * plane;

  c10::cuda::CUDAGuard device_guard(r.device());
  const auto& launch_config = launch_config_cache.get(
      cg3d_thomas_apply_kernel<double>,
      r.get_device(),
      0,
      kReferenceBlockSize,
      no_dynamic_shared_bytes);
  const int threads = launch_config.selected_block_size;
  const int64_t blocks = (columns + threads - 1) / threads;
  TORCH_CHECK(
      blocks <= std::numeric_limits<unsigned int>::max(),
      "cg3d Thomas CUDA grid exceeds grid.x capacity");

  cg3d_thomas_apply_kernel<double>
      <<<dim3(static_cast<unsigned int>(blocks)), dim3(threads), 0,
         at::cuda::getCurrentCUDAStream()>>>(
          zMC.data_ptr<double>(),
          zML.data_ptr<double>(),
          zMU.data_ptr<double>(),
          r.data_ptr<double>(),
          q.data_ptr<double>(),
          batch,
          nz,
          plane);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
