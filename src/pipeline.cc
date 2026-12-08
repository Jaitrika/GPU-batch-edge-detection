// Copyright 2026 Jaitrika
//
// All NPP calls use the _Ctx variants: the plain ones are deprecated since
// CUDA 12 and removed in newer releases, while _Ctx exists since CUDA 10.1.

#include "src/pipeline.h"

#include <cstdio>

#include "src/sobel_kernel.h"

#define EDGE_CUDA_CHECK(call)                                           \
  do {                                                                  \
    const cudaError_t edge_status = (call);                             \
    if (edge_status != cudaSuccess) {                                   \
      std::fprintf(stderr, "CUDA error at %s:%d: %s -> %s\n", __FILE__, \
                   __LINE__, #call, cudaGetErrorString(edge_status));   \
      return false;                                                     \
    }                                                                   \
  } while (0)

// NPP errors are negative; positive values are warnings.
#define EDGE_NPP_CHECK(call)                                                  \
  do {                                                                        \
    const NppStatus edge_status = (call);                                     \
    if (edge_status < NPP_SUCCESS) {                                          \
      std::fprintf(stderr, "NPP error %d at %s:%d: %s\n",                     \
                   static_cast<int>(edge_status), __FILE__, __LINE__, #call); \
      return false;                                                           \
    }                                                                         \
    if (edge_status > NPP_SUCCESS) {                                          \
      std::fprintf(stderr, "NPP warning %d at %s:%d: %s\n",                   \
                   static_cast<int>(edge_status), __FILE__, __LINE__, #call); \
    }                                                                         \
  } while (0)

namespace edge {
namespace {

template <typename T>
bool AllocPitched(int width_elements, int height, T** ptr, size_t* pitch) {
  void* raw = nullptr;
  EDGE_CUDA_CHECK(cudaMallocPitch(&raw, pitch, width_elements * sizeof(T),
                                  static_cast<size_t>(height)));
  *ptr = static_cast<T*>(raw);
  return true;
}

template <typename T>
bool FreeDevice(T** ptr) {
  if (*ptr != nullptr) EDGE_CUDA_CHECK(cudaFree(*ptr));
  *ptr = nullptr;
  return true;
}

}  // namespace

const char* BackendName(Backend backend) {
  return backend == Backend::kCuda ? "cuda" : "npp";
}

Pipeline::~Pipeline() {
  if (!FreeBuffers()) std::fprintf(stderr, "warning: cudaFree failed\n");
  if (start_ != nullptr) cudaEventDestroy(start_);
  if (stop_ != nullptr) cudaEventDestroy(stop_);
  if (stream_ != nullptr) cudaStreamDestroy(stream_);
}

bool Pipeline::Init() {
  int device = 0;
  EDGE_CUDA_CHECK(cudaGetDevice(&device));
  cudaDeviceProp prop;
  EDGE_CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
  EDGE_CUDA_CHECK(cudaStreamCreate(&stream_));
  EDGE_CUDA_CHECK(cudaEventCreate(&start_));
  EDGE_CUDA_CHECK(cudaEventCreate(&stop_));
  unsigned int stream_flags = 0;
  EDGE_CUDA_CHECK(cudaStreamGetFlags(stream_, &stream_flags));

  // Filled by hand: nppGetStreamContext() is not available in every release.
  npp_ctx_.hStream = stream_;
  npp_ctx_.nCudaDeviceId = device;
  npp_ctx_.nMultiProcessorCount = prop.multiProcessorCount;
  npp_ctx_.nMaxThreadsPerMultiProcessor = prop.maxThreadsPerMultiProcessor;
  npp_ctx_.nMaxThreadsPerBlock = prop.maxThreadsPerBlock;
  npp_ctx_.nSharedMemPerBlock = prop.sharedMemPerBlock;
  npp_ctx_.nCudaDevAttrComputeCapabilityMajor = prop.major;
  npp_ctx_.nCudaDevAttrComputeCapabilityMinor = prop.minor;
  npp_ctx_.nStreamFlags = stream_flags;
  return true;
}

bool Pipeline::GetDeviceInfo(DeviceInfo* info) const {
  int device = 0;
  EDGE_CUDA_CHECK(cudaGetDevice(&device));
  cudaDeviceProp prop;
  EDGE_CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
  info->gpu_name = prop.name;
  EDGE_CUDA_CHECK(cudaRuntimeGetVersion(&info->runtime_version));
  const NppLibraryVersion* npp_version = nppGetLibVersion();
  if (npp_version != nullptr) {
    info->npp_major = npp_version->major;
    info->npp_minor = npp_version->minor;
    info->npp_build = npp_version->build;
  }
  return true;
}

bool Pipeline::FreeBuffers() {
  bool ok = FreeDevice(&rgb_);
  ok = FreeDevice(&gray_) && ok;
  ok = FreeDevice(&blur_) && ok;
  ok = FreeDevice(&edges_) && ok;
  ok = FreeDevice(&grad_x_) && ok;
  ok = FreeDevice(&grad_y_) && ok;
  return ok;
}

bool Pipeline::Reserve(int width, int height) {
  if (width <= capacity_width_ && height <= capacity_height_) return true;
  const int new_width = width > capacity_width_ ? width : capacity_width_;
  const int new_height = height > capacity_height_ ? height : capacity_height_;
  if (!FreeBuffers()) return false;
  if (!AllocPitched(new_width * 3, new_height, &rgb_, &rgb_pitch_) ||
      !AllocPitched(new_width, new_height, &gray_, &gray_pitch_) ||
      !AllocPitched(new_width, new_height, &blur_, &blur_pitch_) ||
      !AllocPitched(new_width, new_height, &edges_, &edges_pitch_) ||
      !AllocPitched(new_width, new_height, &grad_x_, &grad_x_pitch_) ||
      !AllocPitched(new_width, new_height, &grad_y_, &grad_y_pitch_)) {
    return false;
  }
  capacity_width_ = new_width;
  capacity_height_ = new_height;
  ++allocation_count_;
  return true;
}

bool Pipeline::Upload(const HostImage& image) {
  if (!Reserve(image.width, image.height)) return false;
  width_ = image.width;
  height_ = image.height;
  const size_t row_bytes = static_cast<size_t>(width_) * 3;
  EDGE_CUDA_CHECK(cudaMemcpy2DAsync(rgb_, rgb_pitch_, image.pixels.data(),
                                    row_bytes, row_bytes, height_,
                                    cudaMemcpyHostToDevice, stream_));
  EDGE_CUDA_CHECK(cudaStreamSynchronize(stream_));
  return true;
}

bool Pipeline::Run(Backend backend, int threshold, float* gpu_ms) {
  const NppiSize roi = {width_, height_};
  const NppiPoint origin = {0, 0};
  EDGE_CUDA_CHECK(cudaEventRecord(start_, stream_));
  EDGE_NPP_CHECK(
      nppiRGBToGray_8u_C3C1R_Ctx(rgb_, static_cast<int>(rgb_pitch_), gray_,
                                 static_cast<int>(gray_pitch_), roi, npp_ctx_));
  EDGE_NPP_CHECK(nppiFilterGaussBorder_8u_C1R_Ctx(
      gray_, static_cast<int>(gray_pitch_), roi, origin, blur_,
      static_cast<int>(blur_pitch_), roi, NPP_MASK_SIZE_5_X_5,
      NPP_BORDER_REPLICATE, npp_ctx_));
  const bool ok =
      backend == Backend::kCuda ? SobelCuda(threshold) : SobelNpp(threshold);
  if (!ok) return false;
  EDGE_CUDA_CHECK(cudaEventRecord(stop_, stream_));
  EDGE_CUDA_CHECK(cudaEventSynchronize(stop_));
  EDGE_CUDA_CHECK(cudaEventElapsedTime(gpu_ms, start_, stop_));
  return true;
}

bool Pipeline::SobelCuda(int threshold) {
  EDGE_CUDA_CHECK(LaunchSobelThreshold(blur_, blur_pitch_, edges_, edges_pitch_,
                                       width_, height_, threshold, stream_));
  return true;
}

bool Pipeline::SobelNpp(int threshold) {
  const NppiSize roi = {width_, height_};
  const NppiPoint origin = {0, 0};
  const int blur_step = static_cast<int>(blur_pitch_);
  const int gx_step = static_cast<int>(grad_x_pitch_);
  const int gy_step = static_cast<int>(grad_y_pitch_);
  EDGE_NPP_CHECK(nppiFilterSobelHorizBorder_8u16s_C1R_Ctx(
      blur_, blur_step, roi, origin, grad_x_, gx_step, roi, NPP_MASK_SIZE_3_X_3,
      NPP_BORDER_REPLICATE, npp_ctx_));
  EDGE_NPP_CHECK(nppiFilterSobelVertBorder_8u16s_C1R_Ctx(
      blur_, blur_step, roi, origin, grad_y_, gy_step, roi, NPP_MASK_SIZE_3_X_3,
      NPP_BORDER_REPLICATE, npp_ctx_));
  EDGE_NPP_CHECK(nppiAbs_16s_C1IR_Ctx(grad_x_, gx_step, roi, npp_ctx_));
  EDGE_NPP_CHECK(nppiAbs_16s_C1IR_Ctx(grad_y_, gy_step, roi, npp_ctx_));
  // |gx| + |gy| <= 2040, so the 16-bit sum never saturates.
  EDGE_NPP_CHECK(nppiAdd_16s_C1IRSfs_Ctx(grad_y_, gy_step, grad_x_, gx_step,
                                         roi, 0, npp_ctx_));
  // CompareC writes 255 where true and 0 where false.
  EDGE_NPP_CHECK(nppiCompareC_16s_C1R_Ctx(
      grad_x_, gx_step, static_cast<Npp16s>(threshold), edges_,
      static_cast<int>(edges_pitch_), roi, NPP_CMP_GREATER_EQ, npp_ctx_));
  return true;
}

bool Pipeline::Download(std::vector<uint8_t>* edges) {
  edges->resize(static_cast<size_t>(width_) * height_);
  EDGE_CUDA_CHECK(cudaMemcpy2DAsync(edges->data(), width_, edges_, edges_pitch_,
                                    width_, height_, cudaMemcpyDeviceToHost,
                                    stream_));
  EDGE_CUDA_CHECK(cudaStreamSynchronize(stream_));
  return true;
}

}  // namespace edge
