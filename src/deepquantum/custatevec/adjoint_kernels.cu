// Adjoint-state accumulation and gradient contractions.
// Fuse generator action with reduction to avoid a full temporary statevector.
// Masks use physical LSB indexing.
#include <cuComplex.h>
#include <cuda_runtime.h>
#include <stdint.h>
#ifdef DQ_USE_FP64
using Real = double;
using Complex = cuDoubleComplex;
#else
using Real = float;
using Complex = cuFloatComplex;
#endif

__device__ Complex pauli_value(const Complex* psi, uint64_t i, uint64_t x, uint64_t z, int ny) {
  uint64_t j = i ^ x;
  Complex a = psi[j];
  Real sign = (__popcll(j & z) & 1) ? -1.f : 1.f;
  switch (ny & 3) {
    case 1:
      return Complex{-sign * a.y, sign * a.x};
    case 2:
      return Complex{-sign * a.x, -sign * a.y};
    case 3:
      return Complex{sign * a.y, -sign * a.x};
    default:
      return Complex{sign * a.x, sign * a.y};
  }
}
__global__ void pauli_action_kernel(const Complex* psi, Complex* out, uint64_t n, uint64_t x, uint64_t z, int ny,
                                    const Real* weight) {
  for (uint64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += uint64_t(gridDim.x) * blockDim.x) {
    Complex a = pauli_value(psi, i, x, z, ny);
    Real w = *weight;
    out[i].x += w * a.x;
    out[i].y += w * a.y;
  }
}
__global__ void pauli_contraction_kernel(const Complex* psi, const Complex* lambda, Real* partial, uint64_t n,
                                         uint64_t x, uint64_t z, int ny, uint64_t control) {
  Real sum = 0;
  for (uint64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += uint64_t(gridDim.x) * blockDim.x) {
    if ((i & control) != control) continue;
    Complex a = pauli_value(psi, i, x, z, ny), b = lambda[i];
    sum += b.x * a.y - b.y * a.x;  // Im <lambda|P|psi>; controls are projectors.
  }
  __shared__ Real sums[256];
  sums[threadIdx.x] = sum;
  __syncthreads();
  for (int stride = 128; stride; stride /= 2) {
    if (threadIdx.x < stride) sums[threadIdx.x] += sums[threadIdx.x + stride];
    __syncthreads();
  }
  if (threadIdx.x == 0) partial[blockIdx.x] = sums[0];
}
extern "C" void dq_pauli_action(const void* psi, void* out, uint64_t n, uint64_t x, uint64_t z, int ny, const Real* w,
                                cudaStream_t stream) {
  pauli_action_kernel<<<1024, 256, 0, stream>>>((const Complex*)psi, (Complex*)out, n, x, z, ny, w);
}
extern "C" void dq_pauli_contract(const void* psi, const void* lambda, Real* partial, uint64_t n, uint64_t x,
                                  uint64_t z, int ny, uint64_t control, cudaStream_t stream) {
  pauli_contraction_kernel<<<1024, 256, 0, stream>>>((const Complex*)psi, (const Complex*)lambda, partial, n, x, z, ny,
                                                     control);
}

// Pass Pauli Z masks by value to avoid temporary device allocations.
constexpr int z_tile = 8;
struct ZTile {
  uint64_t mask[z_tile];
};

__global__ void z_expectations(const Complex* state, Real* partial, uint64_t n, uint64_t base, ZTile tile, int count) {
  Real sums[z_tile] = {};
  for (uint64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += uint64_t(gridDim.x) * blockDim.x) {
    const Complex a = state[i];
    const Real p = a.x * a.x + a.y * a.y;
#pragma unroll
    for (int j = 0; j < z_tile; ++j) sums[j] += (__popcll((base | i) & tile.mask[j]) & 1) ? -p : p;
  }
  __shared__ Real scratch[z_tile][256];
  for (int j = 0; j < count; ++j) scratch[j][threadIdx.x] = sums[j];
  __syncthreads();
  for (int stride = 128; stride; stride /= 2) {
    if (threadIdx.x < stride)
      for (int j = 0; j < count; ++j) scratch[j][threadIdx.x] += scratch[j][threadIdx.x + stride];
    __syncthreads();
  }
  if (threadIdx.x < count) partial[threadIdx.x * gridDim.x + blockIdx.x] = scratch[threadIdx.x][0];
}

__global__ void z_adjoint(const Complex* state, Complex* adjoint, uint64_t n, uint64_t base, ZTile tile, int count,
                          const Real* weights, bool first) {
  for (uint64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += uint64_t(gridDim.x) * blockDim.x) {
    Real value = 0;
#pragma unroll
    for (int j = 0; j < z_tile; ++j)
      if (j < count) value += (__popcll((base | i) & tile.mask[j]) & 1) ? -weights[j] : weights[j];
    Complex a = state[i];
    Complex b = first ? Complex{0.f, 0.f} : adjoint[i];
    adjoint[i] = Complex{b.x + value * a.x, b.y + value * a.y};
  }
}

extern "C" void dq_z_observables(const void* state, void* out, uint64_t n, uint64_t base, const uint64_t* masks,
                                 int count, const Real* weights, cudaStream_t stream) {
  for (int start = 0; start < count; start += z_tile) {
    ZTile tile{};
    int width = count - start < z_tile ? count - start : z_tile;
    for (int j = 0; j < width; ++j) tile.mask[j] = masks[start + j];
    if (weights)
      z_adjoint<<<1024, 256, 0, stream>>>((const Complex*)state, (Complex*)out, n, base, tile, width, weights + start,
                                          start == 0);
    else
      z_expectations<<<1024, 256, 0, stream>>>((const Complex*)state, (Real*)out + 1024 * start, n, base, tile, width);
  }
}

__global__ void apply_scalar_kernel(Complex* state, uint64_t n, uint64_t controls, Complex value) {
  for (uint64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += uint64_t(gridDim.x) * blockDim.x) {
    if ((i & controls) == controls) {
      const Complex a = state[i];
      state[i] = Complex{a.x * value.x - a.y * value.y, a.x * value.y + a.y * value.x};
    }
  }
}

extern "C" void dq_apply_scalar(void* state, uint64_t n, uint64_t controls, Real real, Real imag,
                                cudaStream_t stream) {
  apply_scalar_kernel<<<1024, 256, 0, stream>>>((Complex*)state, n, controls, Complex{real, imag});
}
