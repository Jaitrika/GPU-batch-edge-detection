# Project Description

**Purpose.** `edge_batch` runs a GPU edge detector over all 500 BSDS500
images in a single run, writes one binary edge map per image, and
reports where time goes.

**Algorithm.** Each image is loaded on the CPU (stb_image), uploaded once into
reusable pitched device buffers (two allocations in the whole run), converted to gray with NPP `RGBToGray`, smoothed with a 5x5 NPP
Gaussian (replicate border), and passed to a Sobel stage that computes
|gx| + |gy| and thresholds it at 100 to 255 or 0. The edge map is downloaded
and saved as PNG.

**Kernel.** The custom backend is one fused CUDA kernel: one thread per pixel,
32x8 blocks, eight clamped neighbour reads (replicate border), integer Sobel
sums and the threshold in a single pass. The NPP backend needs six calls:
SobelHoriz and SobelVert (8u to 16s), two Abs, Add and CompareC, with two
16-bit intermediates.

**Results (NVIDIA L4, CUDA 11.3).** All 500 images were processed with 0
failures in each run. GPU compute (gray + blur + Sobel) averaged 0.017 ms per
image with the custom kernel and 0.041 ms with NPP; since gray and blur are
shared, the whole 0.024 ms gap comes from the Sobel stage, where the fused
kernel avoids extra passes over memory. `--verify` found 0 differing pixels
in all 500 images, because both paths replicate borders, use exact integer
arithmetic, cannot saturate (the sum is at most 2040), and take absolute
values, so the mask sign does not matter.

**What dominated.** Not the GPU. Per image, saving the PNG took 3.9 ms and
decoding the JPEG 1.5 ms, out of 5.7 ms total, giving about 176 images/s end
to end. The first image cost 144 ms of GPU time (context and NPP warm-up),
so averages exclude it.

**Problems hit.** The development machine had no `nvcc`, so the code was
written and linted (clang-format, cpplint) there but first compiled in the
lab. The first lab attempt cloned a still-empty repository and ran the course
template's leftover `run.sh`. Pushing results from
the browser-based lab failed through VS Code's outdated GitHub sign-in; it
worked from the terminal with a personal access token.

**Lessons learned.** Measure every stage, not only the kernel: a 2.4x GPU
compute speedup changed end-to-end throughput by under 1%, so overlapping CPU
decode/encode with GPU work is the next step. Matching border handling exactly
makes two implementations comparable pixel for pixel.
