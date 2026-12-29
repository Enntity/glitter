#include "glitter/live_detail.hpp"

namespace glitter {
namespace {
// One thread per source pixel, four phase-aligned outputs. Filtering the
// luminance before reconstruction avoids amplifying chroma subsampling.
// No face model, temporal state, lookahead, or motion-dependent parameters.
__device__ float luma(float3 a) {
  return .2126f * a.x + .7152f * a.y + .0722f * a.z;
}

__device__ float ramp(float x) {
  x = __saturatef(x);
  return x * x * (3.f - 2.f * x);
}

__device__ unsigned char byte(float x) {
  return static_cast<unsigned char>(__float2int_rn(fminf(255.f, fmaxf(0.f, x))));
}

__global__ void reconstruct(const uchar3* __restrict__ src, uchar3* __restrict__ dst) {
  // Shared tile includes two pixels for cubic support and two for contrast.
  __shared__ float3 tile[24][24];
  __shared__ float3 sharp[20][20];
  int x = threadIdx.x, y = threadIdx.y;
  int ox = blockIdx.x * 16, oy = blockIdx.y * 16;
  int tid = y * 16 + x;
  for (int i = tid; i < 24 * 24; i += 256) {
    int a = i % 24, b = i / 24;
    int sx = min(511, max(0, ox + a - 4));
    int sy = min(511, max(0, oy + b - 4));
    uchar3 p = src[(blockIdx.z * 512 + sy) * 512 + sx];
    tile[b][a] = make_float3(p.x, p.y, p.z);
  }
  __syncthreads();
  for (int i = tid; i < 20 * 20; i += 256) {
    int a = i % 20 + 2, b = i / 20 + 2;
    float3 p = tile[b][a];
    float v = luma(p);
    float fine = v - .25f * (luma(tile[b-1][a]) + luma(tile[b+1][a]) +
                             luma(tile[b][a-1]) + luma(tile[b][a+1]));
    float mid = v - .25f * (luma(tile[b-2][a-2]) + luma(tile[b+2][a+2]) +
                            luma(tile[b+2][a-2]) + luma(tile[b-2][a+2]));
    // Smooth gain falloff keeps flat areas quiet and limits edge halos.
    float gain = ramp((fabsf(fine) + .38f * fabsf(mid) - .65f) / 4.f) *
                 (1.f - .85f * ramp((fabsf(mid) - 22.f) / 55.f));
    // Sharpen the coarser detail only. The finest, where nothing coarser lies
    // under it, is the weave of a film's hair: made stronger it looks like wire.
    float weave = ramp((fabsf(fine) - .6f * fabsf(mid) - .5f) / 3.f);
    float d = fminf(15.f, fmaxf(-15.f, .4f * mid * gain - .4f * fine * weave));
    sharp[b-2][a-2] = make_float3(p.x+d, p.y+d, p.z+d);
  }
  __syncthreads();
  // Catmull-Rom at +/- 1/4 pixel. Each phase sums to exactly one.
  constexpr float w[] = {-.0703125f, .8671875f, .2265625f, -.0234375f};
#pragma unroll
  for (int j = 0; j < 2; ++j) {
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      float3 p = {};
#pragma unroll
      for (int b = 0; b < 4; ++b) {
#pragma unroll
        for (int a = 0; a < 4; ++a) {
          float3 c = sharp[y + j + b][x + i + a];
          float k = w[i ? a : 3-a] * w[j ? b : 3-b];
          p.x += k*c.x;
          p.y += k*c.y;
          p.z += k*c.z;
        }
      }
      dst[(blockIdx.z*1024 + 2*(oy+y)+j)*1024 + 2*(ox+x)+i] =
          make_uchar3(byte(p.x), byte(p.y), byte(p.z));
    }
  }
}
} // namespace

LiveDetail::~LiveDetail() {
  if (start_) cudaEventDestroy(start_);
  if (end_) cudaEventDestroy(end_);
}

bool LiveDetail::prepare() {
  return (start_ || cudaEventCreate(&start_) == cudaSuccess) && (end_ || cudaEventCreate(&end_) == cudaSuccess);
}

bool LiveDetail::run(cudaStream_t stream, const void* src, void* dst, int frames, float& kernel_ms) {
  if (!src || !dst || frames <= 0 || !prepare()) return false;
  bool ok = cudaEventRecord(start_, stream) == cudaSuccess;
  reconstruct<<<dim3(32,32,frames),dim3(16,16),0,stream>>>(static_cast<const uchar3*>(src), static_cast<uchar3*>(dst));
  ok = ok && cudaGetLastError() == cudaSuccess && cudaEventRecord(end_, stream) == cudaSuccess;
  // Drain even on error before releasing any caller-owned memory.
  return cudaStreamSynchronize(stream) == cudaSuccess && ok &&
         cudaEventElapsedTime(&kernel_ms, start_, end_) == cudaSuccess;
}
} // namespace glitter
