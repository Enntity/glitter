#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
using BF = __nv_bfloat16;
using U = unsigned char;
__global__ void unpack(const U* packed, const U* sf, BF* dst, int k) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  unsigned r = i / k, b = (i % k) / 16;
  unsigned j =
      (((r >> 7) * (k >> 6) + (b >> 2)) << 9) + ((r & 31) << 4) + (((r >> 5) & 3) << 2) + (b & 3);
  __nv_fp8_e4m3 s;
  s.__x = sf[j];
  int a = (packed[i >> 1] >> ((i & 1) * 4)) & 15;
  const float levels[8] = {0, .5, 1, 1.5, 2, 3, 4, 6};
  dst[i] = __float2bfloat16(float(s) * (a >= 8 ? -1.f : 1.f) * levels[a & 7]);
}

// The caller guarantees an integral number of scale blocks and threads.
void unpack_motion(const U* packed, const U* sf, BF* dst, int m, int k, cudaStream_t stream) {
  unpack<<<m * k / 256, 256, 0, stream>>>(packed, sf, dst, k);
}
