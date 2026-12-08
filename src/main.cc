// Copyright 2026 Jaitrika
//
// edge_batch: GPU batch edge detection over a folder of images.

#include <cerrno>
#include <chrono>
#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "src/image_io.h"
#include "src/pipeline.h"

namespace {

constexpr int kDefaultThreshold = 100;
constexpr int kMaxThreshold = 2040;  // Largest possible |gx| + |gy|.

struct Options {
  std::string input_dir;
  std::string output_dir;
  edge::Backend backend = edge::Backend::kCuda;
  int threshold = kDefaultThreshold;
  int limit = 0;  // 0 means no limit.
  std::string csv_path;
  bool verify = false;
};

// Accumulated host-measured or GPU-measured times, in milliseconds.
struct StageTotals {
  double load = 0;
  double upload = 0;
  double gpu = 0;
  double download = 0;
  double save = 0;
  double wall = 0;
};

void PrintUsage(FILE* out) {
  std::fprintf(
      out,
      "Usage: edge_batch --input DIR --output DIR [options]\n"
      "\n"
      "Detects edges in every .jpg/.jpeg/.png in DIR on the GPU and writes\n"
      "one binary PNG edge map per image.\n"
      "\n"
      "  --input DIR        folder of input images (required)\n"
      "  --output DIR       folder for edge maps, created if missing "
      "(required)\n"
      "  --backend B        Sobel+threshold backend: cuda (own kernel, "
      "default)\n"
      "                     or npp\n"
      "  --threshold N      edge if |gx|+|gy| >= N, 0..%d (default %d)\n"
      "  --limit N          process at most N images (default: all)\n"
      "  --csv FILE         write per-image timings to FILE\n"
      "  --verify           also run the other backend and count differing\n"
      "                     pixels\n"
      "  --help             show this message\n",
      kMaxThreshold, kDefaultThreshold);
}

bool ParseInt(const char* text, int min_value, int max_value, int* value) {
  char* end = nullptr;
  errno = 0;
  const long parsed = std::strtol(text, &end, 10);  // NOLINT(runtime/int)
  if (errno != 0 || end == text || *end != '\0' || parsed < min_value ||
      parsed > max_value) {
    return false;
  }
  *value = static_cast<int>(parsed);
  return true;
}

// Returns 0 to continue, or the exit code to stop with.
int ParseArgs(int argc, char** argv, Options* options) {
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--help" || arg == "-h") {
      PrintUsage(stdout);
      return -1;
    }
    if (arg == "--verify") {
      options->verify = true;
      continue;
    }
    if (i + 1 >= argc) {
      std::fprintf(stderr, "error: %s needs a value\n", arg.c_str());
      return 2;
    }
    const char* value = argv[++i];
    bool ok = true;
    if (arg == "--input") {
      options->input_dir = value;
    } else if (arg == "--output") {
      options->output_dir = value;
    } else if (arg == "--backend") {
      if (std::strcmp(value, "cuda") == 0) {
        options->backend = edge::Backend::kCuda;
      } else if (std::strcmp(value, "npp") == 0) {
        options->backend = edge::Backend::kNpp;
      } else {
        ok = false;
      }
    } else if (arg == "--threshold") {
      ok = ParseInt(value, 0, kMaxThreshold, &options->threshold);
    } else if (arg == "--limit") {
      ok = ParseInt(value, 1, 1 << 30, &options->limit);
    } else if (arg == "--csv") {
      options->csv_path = value;
    } else {
      std::fprintf(stderr, "error: unknown argument %s\n", arg.c_str());
      return 2;
    }
    if (!ok) {
      std::fprintf(stderr, "error: bad value for %s: %s\n", arg.c_str(), value);
      return 2;
    }
  }
  if (options->input_dir.empty() || options->output_dir.empty()) {
    std::fprintf(stderr, "error: --input and --output are required\n");
    return 2;
  }
  return 0;
}

double MsSince(std::chrono::steady_clock::time_point start) {
  return std::chrono::duration<double, std::milli>(
             std::chrono::steady_clock::now() - start)
      .count();
}

int CountDigits(int value) {
  int digits = 1;
  while (value >= 10) {
    value /= 10;
    ++digits;
  }
  return digits;
}

void AddTotals(const StageTotals& image, StageTotals* totals) {
  totals->load += image.load;
  totals->upload += image.upload;
  totals->gpu += image.gpu;
  totals->download += image.download;
  totals->save += image.save;
  totals->wall += image.wall;
}

void PrintStage(const char* name, double total_ms, double steady_ms,
                int steady_count) {
  const double avg = steady_count > 0 ? steady_ms / steady_count : 0.0;
  std::printf("  %-12s %12.2f %12.3f\n", name, total_ms, avg);
}

int Run(const Options& options) {
  std::vector<std::string> names;
  if (!edge::ListImages(options.input_dir, &names)) {
    std::fprintf(stderr, "error: cannot open input folder %s\n",
                 options.input_dir.c_str());
    return 1;
  }
  if (options.limit > 0 && names.size() > static_cast<size_t>(options.limit)) {
    names.resize(options.limit);
  }
  if (names.empty()) {
    std::fprintf(stderr, "error: no .jpg/.jpeg/.png files in %s\n",
                 options.input_dir.c_str());
    return 1;
  }
  if (!edge::MakeDirectories(options.output_dir)) {
    std::fprintf(stderr, "error: cannot create output folder %s\n",
                 options.output_dir.c_str());
    return 1;
  }
  FILE* csv = nullptr;
  if (!options.csv_path.empty()) {
    csv = std::fopen(options.csv_path.c_str(), "w");
    if (csv == nullptr) {
      std::fprintf(stderr, "error: cannot write %s\n",
                   options.csv_path.c_str());
      return 1;
    }
    std::fprintf(csv,
                 "index,name,width,height,load_ms,upload_ms,gpu_ms,"
                 "download_ms,save_ms,diff_pixels\n");
  }

  edge::Pipeline pipeline;
  edge::DeviceInfo info;
  if (!pipeline.Init() || !pipeline.GetDeviceInfo(&info)) {
    if (csv != nullptr) std::fclose(csv);
    return 1;
  }
  const edge::Backend other = options.backend == edge::Backend::kCuda
                                  ? edge::Backend::kNpp
                                  : edge::Backend::kCuda;
  const int total = static_cast<int>(names.size());
  std::printf("edge_batch: GPU batch edge detection\n");
  std::printf("GPU          : %s\n", info.gpu_name.c_str());
  std::printf("CUDA runtime : %d.%d\n", info.runtime_version / 1000,
              (info.runtime_version % 1000) / 10);
  std::printf("NPP          : %d.%d.%d\n", info.npp_major, info.npp_minor,
              info.npp_build);
  std::printf("Input        : %s (%d images)\n", options.input_dir.c_str(),
              total);
  std::printf("Output       : %s\n", options.output_dir.c_str());
  std::printf("Backend      : %s\n", edge::BackendName(options.backend));
  std::printf("Threshold    : %d\n", options.threshold);
  std::printf("Verify       : %s\n",
              options.verify ? "yes (cuda vs npp, pixel by pixel)" : "no");
  std::printf("\n");

  const int digits = CountDigits(total);
  StageTotals all;
  StageTotals steady;  // Everything except the first processed image.
  int processed = 0;
  int failed = 0;
  int64_t pixels = 0;
  int64_t diff_pixels = 0;
  int64_t images_with_diff = 0;
  std::vector<uint8_t> edges;
  std::vector<uint8_t> other_edges;
  edge::HostImage image;

  for (int i = 0; i < total; ++i) {
    const std::string& name = names[i];
    const std::string in_path = options.input_dir + "/" + name;
    const std::string out_path = options.output_dir + "/" + edge::PngName(name);
    StageTotals t;
    const auto image_start = std::chrono::steady_clock::now();

    auto start = std::chrono::steady_clock::now();
    std::string error;
    if (!edge::LoadRgb(in_path, &image, &error)) {
      std::fprintf(stderr, "warning: skipping %s: %s\n", name.c_str(),
                   error.c_str());
      ++failed;
      continue;
    }
    t.load = MsSince(start);

    start = std::chrono::steady_clock::now();
    if (!pipeline.Upload(image)) return 1;
    t.upload = MsSince(start);

    float gpu_ms = 0;
    if (!pipeline.Run(options.backend, options.threshold, &gpu_ms)) return 1;
    t.gpu = gpu_ms;

    start = std::chrono::steady_clock::now();
    if (!pipeline.Download(&edges)) return 1;
    t.download = MsSince(start);

    start = std::chrono::steady_clock::now();
    const bool saved =
        edge::SaveGrayPng(out_path, edges.data(), image.width, image.height);
    t.save = MsSince(start);
    if (!saved) {
      std::fprintf(stderr, "warning: cannot write %s\n", out_path.c_str());
      ++failed;
      continue;
    }

    int64_t diff = 0;
    if (options.verify) {
      float unused_ms = 0;
      if (!pipeline.Run(other, options.threshold, &unused_ms) ||
          !pipeline.Download(&other_edges)) {
        return 1;
      }
      for (size_t p = 0; p < edges.size(); ++p) {
        if (edges[p] != other_edges[p]) ++diff;
      }
      diff_pixels += diff;
      if (diff > 0) ++images_with_diff;
    }
    t.wall = MsSince(image_start);

    std::printf("[%*d/%d] %s %dx%d gpu=%.2fms", digits, i + 1, total,
                name.c_str(), image.width, image.height, t.gpu);
    if (options.verify) std::printf(" diff=%" PRId64, diff);
    std::printf("\n");
    if (csv != nullptr) {
      std::fprintf(csv, "%d,%s,%d,%d,%.3f,%.3f,%.3f,%.3f,%.3f,%" PRId64 "\n",
                   i + 1, name.c_str(), image.width, image.height, t.load,
                   t.upload, t.gpu, t.download, t.save, diff);
    }

    AddTotals(t, &all);
    if (processed > 0) AddTotals(t, &steady);
    ++processed;
    pixels += static_cast<int64_t>(image.width) * image.height;
  }
  if (csv != nullptr) std::fclose(csv);

  const int steady_count = processed > 0 ? processed - 1 : 0;
  std::printf("\n==== Summary ====\n");
  std::printf("Images processed : %d\n", processed);
  std::printf("Images failed    : %d\n", failed);
  std::printf("Total megapixels : %.2f\n", pixels / 1e6);
  std::printf("Device buffer allocations: %d\n", pipeline.allocation_count());
  std::printf("\n  %-12s %12s %12s\n", "stage", "total ms", "avg ms/img*");
  PrintStage("load", all.load, steady.load, steady_count);
  PrintStage("upload", all.upload, steady.upload, steady_count);
  PrintStage("gpu compute", all.gpu, steady.gpu, steady_count);
  PrintStage("download", all.download, steady.download, steady_count);
  PrintStage("save", all.save, steady.save, steady_count);
  PrintStage("wall/image", all.wall, steady.wall, steady_count);
  const double images_per_s =
      steady.wall > 0 ? steady_count / (steady.wall / 1000.0) : 0.0;
  std::printf("\nThroughput       : %.1f images/s (end to end*)\n",
              images_per_s);
  if (options.verify) {
    std::printf("Differing pixels : %" PRId64 " in %" PRId64
                " of %d images (cuda vs npp)\n",
                diff_pixels, images_with_diff, processed);
  }
  std::printf(
      "* Averages and throughput exclude image 1 (GPU warm-up); totals include"
      " it.\n");
  std::printf(
      "  gpu compute = gray + blur + Sobel/threshold (%s), CUDA "
      "events.\n",
      edge::BackendName(options.backend));
  return failed > 0 && processed == 0 ? 1 : 0;
}

}  // namespace

int main(int argc, char** argv) {
  Options options;
  const int parse_result = ParseArgs(argc, argv, &options);
  if (parse_result == -1) return 0;
  if (parse_result != 0) {
    PrintUsage(stderr);
    return parse_result;
  }
  return Run(options);
}
