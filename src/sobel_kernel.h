// Copyright 2026 Jaitrika
//
// Custom CUDA Sobel magnitude + threshold kernel.

#ifndef SRC_SOBEL_KERNEL_H_
#define SRC_SOBEL_KERNEL_H_

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace edge {

// Computes |gx| + |gy| with 3x3 Sobel masks on the 8-bit image |src| and
// writes 255 where the magnitude is >= |threshold|, else 0, into |dst|.
// Out-of-image neighbours are replicated from the nearest edge pixel.
// Pitches are in bytes. Returns the kernel launch status (asynchronous).
cudaError_t LaunchSobelThreshold(const uint8_t* src, size_t src_pitch,
                                 uint8_t* dst, size_t dst_pitch, int width,
                                 int height, int threshold,
                                 cudaStream_t stream);

}  // namespace edge

#endif  // SRC_SOBEL_KERNEL_H_
