// Copyright 2026 Jaitrika
//
// Host-side image loading, saving and directory listing (stb based).

#ifndef SRC_IMAGE_IO_H_
#define SRC_IMAGE_IO_H_

#include <cstdint>
#include <string>
#include <vector>

namespace edge {

// An 8-bit RGB image in host memory, rows tightly packed (width * 3 bytes).
struct HostImage {
  int width = 0;
  int height = 0;
  std::vector<uint8_t> pixels;
};

// Fills |names| with the .jpg, .jpeg and .png files in |dir|, sorted by name.
// Returns false if the directory cannot be opened.
bool ListImages(const std::string& dir, std::vector<std::string>* names);

// Loads |path| as 3-channel RGB into |image|. On failure returns false and
// sets |error| to the reason.
bool LoadRgb(const std::string& path, HostImage* image, std::string* error);

// Writes a single-channel 8-bit image (tightly packed) as a PNG file.
bool SaveGrayPng(const std::string& path, const uint8_t* pixels, int width,
                 int height);

// Creates |dir| and any missing parents. Returns true if it exists afterwards.
bool MakeDirectories(const std::string& dir);

// Returns |name| with its extension replaced by ".png".
std::string PngName(const std::string& name);

}  // namespace edge

#endif  // SRC_IMAGE_IO_H_
