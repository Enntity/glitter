#include "kernels_flashhead.hpp"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include "cute/tensor.hpp"
#include "cutlass/bfloat16.h"
#include "cutlass/cutlass.h"
#include "cutlass/detail/sm100_blockscaled_layout.hpp"
#include "cutlass/epilogue/collective/collective_builder.hpp"
#include "cutlass/gemm/collective/collective_builder.hpp"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/gemm/dispatch_policy.hpp"
#include "cutlass/gemm/kernel/gemm_universal.hpp"
#include "cutlass/layout/matrix.h"
#include "cutlass/util/packed_stride.hpp"

namespace glitter::kernels::flashhead {

#if defined(CUTLASS_ARCH_MMA_SM120_SUPPORTED) || defined(CUTLASS_ARCH_MMA_SM121_SUPPORTED)

namespace {

using namespace cute;

using ElementA = cutlass::nv_float4_t<cutlass::float_e2m1_t>;
using ElementB = cutlass::nv_float4_t<cutlass::float_e2m1_t>;
using ElementD = cutlass::bfloat16_t;
using ElementC = cutlass::bfloat16_t;
using ElementAccumulator = float;
using ArchTag = cutlass::arch::Sm120;
using OperatorClass = cutlass::arch::OpClassBlockScaledTensorOp;
using ThreadBlockShape = Shape<_128, _128, _128>;
using ClusterShape = Shape<_1, _1, _1>;

using CollectiveEpilogue = typename cutlass::epilogue::collective::CollectiveBuilder<
    ArchTag, OperatorClass, ThreadBlockShape, ClusterShape,
    cutlass::epilogue::collective::EpilogueTileAuto, ElementAccumulator, ElementAccumulator,
    ElementC, cutlass::layout::RowMajor, 8, ElementD, cutlass::layout::RowMajor, 8,
    cutlass::epilogue::collective::EpilogueScheduleAuto>::CollectiveOp;

using CollectiveMainloop = typename cutlass::gemm::collective::CollectiveBuilder<
    ArchTag, OperatorClass, ElementA, cutlass::layout::RowMajor, 32, ElementB,
    cutlass::layout::ColumnMajor, 32, ElementAccumulator, ThreadBlockShape, ClusterShape,
    cutlass::gemm::collective::StageCountAutoCarveout<static_cast<int>(
        sizeof(typename CollectiveEpilogue::SharedStorage))>,
    cutlass::gemm::collective::KernelScheduleAuto>::CollectiveOp;

using GemmKernel =
    cutlass::gemm::kernel::GemmUniversal<Shape<int, int, int, int>, CollectiveMainloop,
                                         CollectiveEpilogue, void>;
using Gemm = cutlass::gemm::device::GemmUniversalAdapter<GemmKernel>;
using StrideA = typename Gemm::GemmKernel::StrideA;
using StrideB = typename Gemm::GemmKernel::StrideB;
using StrideC = typename Gemm::GemmKernel::StrideC;
using StrideD = typename Gemm::GemmKernel::StrideD;

__device__ __forceinline__ uint8_t float_to_e2m1(float x) {
  const uint8_t sign = (x < 0.0f) ? 8u : 0u;
  const float ax = fabsf(x);
  uint8_t mag = 7;
  if (ax <= 0.25f) mag = 0;
  else if (ax <= 0.75f) mag = 1;
  else if (ax <= 1.25f) mag = 2;
  else if (ax <= 1.75f) mag = 3;
  else if (ax <= 2.5f) mag = 4;
  else if (ax <= 3.5f) mag = 5;
  else if (ax <= 5.0f) mag = 6;
  return sign | mag;
}

template <class Layout>
__global__ void pack_bf16_act_nvfp4_kernel(const __nv_bfloat16* __restrict__ act,
                                           uint8_t* __restrict__ packed,
                                           uint8_t* __restrict__ scales, int m, int k,
                                           Layout layout_sfa) {
  const int row = blockIdx.x;
  const int group = blockIdx.y * blockDim.x + threadIdx.x;
  const int groups = k >> 4;
  if (row >= m || group >= groups) return;

  const int base = group << 4;
  const __nv_bfloat16* ar = act + static_cast<size_t>(row) * k + base;
  float max_abs = 0.0f;
  float vals[16];
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    vals[i] = __bfloat162float(ar[i]);
    max_abs = fmaxf(max_abs, fabsf(vals[i]));
  }
  const float scale = max_abs > 0.0f ? (max_abs / 6.0f) : 1.0f;
  const cutlass::float_ue4m3_t sf(scale);
  scales[layout_sfa(row, base, 0)] = *reinterpret_cast<const uint8_t*>(&sf);
  const float dec = static_cast<float>(sf);
  const float inv = dec > 0.0f ? (1.0f / dec) : 0.0f;

  uint8_t* dst = packed + static_cast<size_t>(row) * (k >> 1) + (base >> 1);
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    dst[i] = static_cast<uint8_t>(float_to_e2m1(vals[2 * i] * inv) |
                                  (float_to_e2m1(vals[2 * i + 1] * inv) << 4));
  }
}

template <class Layout>
__global__ void prepack_sfb_kernel(const uint8_t* __restrict__ scales_nk,
                                   uint8_t* __restrict__ sfb_out, int n, int k, Layout layout_sfb) {
  const int col = blockIdx.x;
  const int group = blockIdx.y * blockDim.x + threadIdx.x;
  const int groups = k >> 4;
  if (col >= n || group >= groups) return;
  __nv_fp8_e4m3 f;
  *reinterpret_cast<uint8_t*>(&f) = scales_nk[static_cast<size_t>(col) * groups + group];
  const cutlass::float_ue4m3_t sf(static_cast<float>(f));
  sfb_out[layout_sfb(col, group << 4, 0)] = *reinterpret_cast<const uint8_t*>(&sf);
}

constexpr size_t align256(size_t x) { return (x + 255u) & ~size_t{255u}; }

}  // namespace

std::size_t nvfp4_cutlass_sfb_bytes(int n, int k) {
  auto layout_sfb = CollectiveMainloop::Sm1xxBlkScaledConfig::tile_atom_to_shape_SFB(
      cute::make_shape(128, n, k, 1));
  return align256(static_cast<size_t>(size(filter_zeros(layout_sfb))));
}

bool nvfp4_cutlass_prepack_sfb(const std::uint8_t* scales_nk_fp8, std::uint8_t* sfb_out, int n,
                               int k, cudaStream_t stream) {
  if (!scales_nk_fp8 || !sfb_out || n <= 0 || k <= 0 || (k & 15) != 0) return false;
  auto layout_sfb = CollectiveMainloop::Sm1xxBlkScaledConfig::tile_atom_to_shape_SFB(
      cute::make_shape(128, n, k, 1));
  const size_t bytes = align256(static_cast<size_t>(size(filter_zeros(layout_sfb))));
  cudaMemsetAsync(sfb_out, 0, bytes, stream);
  const dim3 block(256);
  const dim3 grid(n, ((k >> 4) + 255) / 256);
  prepack_sfb_kernel<<<grid, block, 0, stream>>>(scales_nk_fp8, sfb_out, n, k, layout_sfb);
  return cudaGetLastError() == cudaSuccess;
}

bool nvfp4_cutlass_gemm_tn(const void* act_bf16, const std::uint8_t* weight_packed,
                           const std::uint8_t* weight_sfb_swizzled, float scale2, void* out_bf16,
                           int m, int n, int k, void* workspace, std::size_t workspace_bytes,
                           cudaStream_t stream) {
  if (m <= 0 || n <= 0 || k <= 0 || (k & 15) != 0) return false;

  const StrideA stride_a = cutlass::make_cute_packed_stride(StrideA{}, {m, k, 1});
  const StrideB stride_b = cutlass::make_cute_packed_stride(StrideB{}, {n, k, 1});
  const StrideC stride_c = cutlass::make_cute_packed_stride(StrideC{}, {m, n, 1});
  const StrideD stride_d = cutlass::make_cute_packed_stride(StrideD{}, {m, n, 1});
  auto layout_a = make_layout(make_shape(m, k, 1), stride_a);
  auto layout_sfa = CollectiveMainloop::Sm1xxBlkScaledConfig::tile_atom_to_shape_SFA(
      cute::make_shape(m, n, k, 1));
  auto layout_sfb = CollectiveMainloop::Sm1xxBlkScaledConfig::tile_atom_to_shape_SFB(
      cute::make_shape(m, n, k, 1));

  const size_t a_bytes = align256(static_cast<size_t>(size(layout_a)) / 2 + 256);
  const size_t sfa_bytes = align256(static_cast<size_t>(size(filter_zeros(layout_sfa))));
  auto* ws = static_cast<uint8_t*>(workspace);

  Gemm gemm;
  typename Gemm::Arguments args{
      cutlass::gemm::GemmUniversalMode::kGemm,
      {m, n, k, 1},
      {
          reinterpret_cast<const ElementA::DataType*>(ws),
          stride_a,
          reinterpret_cast<const ElementB::DataType*>(weight_packed),
          stride_b,
          reinterpret_cast<const ElementA::ScaleFactorType*>(ws + a_bytes),
          layout_sfa,
          reinterpret_cast<const ElementB::ScaleFactorType*>(weight_sfb_swizzled),
          layout_sfb,
      },
      {
          {scale2, 0.0f},
          reinterpret_cast<const ElementC*>(out_bf16),
          stride_c,
          reinterpret_cast<ElementD*>(out_bf16),
          stride_d,
      }};

  const size_t gemm_ws = Gemm::get_workspace_size(args);
  const size_t gemm_ws_off = align256(a_bytes + sfa_bytes);
  if (gemm_ws_off + gemm_ws > workspace_bytes) return false;

  if ((m & 127) != 0) {
    cudaMemsetAsync(ws + a_bytes, 0, sfa_bytes, stream);
  }
  const dim3 block(256);
  const dim3 grid_a(m, ((k >> 4) + 255) / 256);
  pack_bf16_act_nvfp4_kernel<<<grid_a, block, 0, stream>>>(
      static_cast<const __nv_bfloat16*>(act_bf16), ws, ws + a_bytes, m, k, layout_sfa);
  if (cudaGetLastError() != cudaSuccess) return false;

  if (gemm.can_implement(args) != cutlass::Status::kSuccess) return false;
  if (gemm.initialize(args, ws + gemm_ws_off, stream) != cutlass::Status::kSuccess) return false;
  return gemm(stream) == cutlass::Status::kSuccess;
}

#else

std::size_t nvfp4_cutlass_sfb_bytes(int, int) { return 0; }
bool nvfp4_cutlass_prepack_sfb(const std::uint8_t*, std::uint8_t*, int, int, cudaStream_t) {
  return false;
}
bool nvfp4_cutlass_gemm_tn(const void*, const std::uint8_t*, const std::uint8_t*, float, void*, int,
                           int, int, void*, std::size_t, cudaStream_t) {
  return false;
}

#endif

}  // namespace glitter::kernels::flashhead
