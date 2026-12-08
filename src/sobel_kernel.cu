// Copyright 2026 Jaitrika

#include "src/sobel_kernel.h"

namespace edge {
namespace {

constexpr int kBlockWidth = 32;
constexpr int kBlockHeight = 8;

// Reads pixel (x, y), clamping coordinates to the image (replicate border).
__device__ __forceinline__ int Load(const uint8_t* src, size_t pitch, int x,
                                    int y, int width, int height) {
  x = x < 0 ? 0 : (x >= width ? width - 1 : x);
  y = y < 0 ? 0 : (y >= height ? height - 1 : y);
  return __ldg(src + static_cast<size_t>(y) * pitch + x);
}

__global__ void SobelThresholdKernel(const uint8_t* src, size_t src_pitch,
                                     uint8_t* dst, size_t dst_pitch, int width,
                                     int height, int threshold) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= width || y >= height) return;

  // p<row><col>: row/col 0, 1, 2 = offset -1, 0, +1.
  const int p00 = Load(src, src_pitch, x - 1, y - 1, width, height);
  const int p01 = Load(src, src_pitch, x, y - 1, width, height);
  const int p02 = Load(src, src_pitch, x + 1, y - 1, width, height);
  const int p10 = Load(src, src_pitch, x - 1, y, width, height);
  const int p12 = Load(src, src_pitch, x + 1, y, width, height);
  const int p20 = Load(src, src_pitch, x - 1, y + 1, width, height);
  const int p21 = Load(src, src_pitch, x, y + 1, width, height);
  const int p22 = Load(src, src_pitch, x + 1, y + 1, width, height);

  const int gx = (p02 + 2 * p12 + p22) - (p00 + 2 * p10 + p20);
  const int gy = (p20 + 2 * p21 + p22) - (p00 + 2 * p01 + p02);
  const int magnitude = abs(gx) + abs(gy);
  dst[static_cast<size_t>(y) * dst_pitch + x] =
      magnitude >= threshold ? 255 : 0;
}

}  // namespace

cudaError_t LaunchSobelThreshold(const uint8_t* src, size_t src_pitch,
                                 uint8_t* dst, size_t dst_pitch, int width,
                                 int height, int threshold,
                                 cudaStream_t stream) {
  const dim3 block(kBlockWidth, kBlockHeight);
  const dim3 grid((width + kBlockWidth - 1) / kBlockWidth,
                  (height + kBlockHeight - 1) / kBlockHeight);
  SobelThresholdKernel<<<grid, block, 0, stream>>>(
      src, src_pitch, dst, dst_pitch, width, height, threshold);
  return cudaGetLastError();
}

}  // namespace edge
