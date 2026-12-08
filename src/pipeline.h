// Copyright 2026 Jaitrika
//
// GPU edge-detection pipeline: RGB -> gray -> Gaussian 5x5 -> Sobel+threshold.

#ifndef SRC_PIPELINE_H_
#define SRC_PIPELINE_H_

#include <cuda_runtime.h>
#include <npp.h>

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "src/image_io.h"

namespace edge {

enum class Backend { kCuda, kNpp };

const char* BackendName(Backend backend);

struct DeviceInfo {
  std::string gpu_name;
  int runtime_version = 0;  // e.g. 12040 for CUDA 12.4.
  int npp_major = 0;
  int npp_minor = 0;
  int npp_build = 0;
};

// Owns a CUDA stream, an NPP stream context and device buffers that are
// allocated once and only grown when a larger image arrives.
// Every method returns false after printing the failing CUDA/NPP call.
class Pipeline {
 public:
  Pipeline() = default;
  ~Pipeline();
  Pipeline(const Pipeline&) = delete;
  Pipeline& operator=(const Pipeline&) = delete;

  // Creates the stream, events and NPP context. Call once before anything else.
  bool Init();

  // Fills |info| with the current device name and library versions.
  bool GetDeviceInfo(DeviceInfo* info) const;

  // Copies |image| to the device (synchronous), growing buffers if needed.
  bool Upload(const HostImage& image);

  // Runs gray, blur and the selected Sobel+threshold backend on the uploaded
  // image. |gpu_ms| receives the elapsed time measured with CUDA events.
  bool Run(Backend backend, int threshold, float* gpu_ms);

  // Copies the edge map of the last Run() into |edges| (width * height bytes).
  bool Download(std::vector<uint8_t>* edges);

  // Number of times the device buffers were (re)allocated.
  int allocation_count() const { return allocation_count_; }

 private:
  bool Reserve(int width, int height);
  bool FreeBuffers();
  bool SobelNpp(int threshold);
  bool SobelCuda(int threshold);

  cudaStream_t stream_ = nullptr;
  cudaEvent_t start_ = nullptr;
  cudaEvent_t stop_ = nullptr;
  NppStreamContext npp_ctx_ = {};

  int width_ = 0;
  int height_ = 0;
  int capacity_width_ = 0;
  int capacity_height_ = 0;
  int allocation_count_ = 0;

  Npp8u* rgb_ = nullptr;
  Npp8u* gray_ = nullptr;
  Npp8u* blur_ = nullptr;
  Npp8u* edges_ = nullptr;
  Npp16s* grad_x_ = nullptr;
  Npp16s* grad_y_ = nullptr;
  size_t rgb_pitch_ = 0;
  size_t gray_pitch_ = 0;
  size_t blur_pitch_ = 0;
  size_t edges_pitch_ = 0;
  size_t grad_x_pitch_ = 0;
  size_t grad_y_pitch_ = 0;
};

}  // namespace edge

#endif  // SRC_PIPELINE_H_
