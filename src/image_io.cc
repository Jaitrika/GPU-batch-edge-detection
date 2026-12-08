// Copyright 2026 Jaitrika

#include "src/image_io.h"

#include <dirent.h>
#include <errno.h>
#include <sys/stat.h>

#include <algorithm>
#include <cctype>
#include <string>
#include <vector>

#define STB_IMAGE_IMPLEMENTATION
#define STBI_ONLY_JPEG
#define STBI_ONLY_PNG
#include "lib/stb_image.h"
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "lib/stb_image_write.h"

namespace edge {
namespace {

std::string LowerExtension(const std::string& name) {
  const size_t dot = name.rfind('.');
  if (dot == std::string::npos) return "";
  std::string ext = name.substr(dot);
  for (char& c : ext) c = static_cast<char>(std::tolower(c));
  return ext;
}

bool IsDirectory(const std::string& path) {
  struct stat info;
  return stat(path.c_str(), &info) == 0 && S_ISDIR(info.st_mode);
}

}  // namespace

bool ListImages(const std::string& dir, std::vector<std::string>* names) {
  DIR* handle = opendir(dir.c_str());
  if (handle == nullptr) return false;
  names->clear();
  while (struct dirent* entry = readdir(handle)) {
    const std::string name = entry->d_name;
    const std::string ext = LowerExtension(name);
    if (ext != ".jpg" && ext != ".jpeg" && ext != ".png") continue;
    if (IsDirectory(dir + "/" + name)) continue;
    names->push_back(name);
  }
  closedir(handle);
  std::sort(names->begin(), names->end());
  return true;
}

bool LoadRgb(const std::string& path, HostImage* image, std::string* error) {
  int width = 0;
  int height = 0;
  int channels_in_file = 0;
  uint8_t* data =
      stbi_load(path.c_str(), &width, &height, &channels_in_file, 3);
  if (data == nullptr) {
    *error = stbi_failure_reason() ? stbi_failure_reason() : "unknown error";
    return false;
  }
  image->width = width;
  image->height = height;
  image->pixels.assign(data, data + static_cast<size_t>(width) * height * 3);
  stbi_image_free(data);
  return true;
}

bool SaveGrayPng(const std::string& path, const uint8_t* pixels, int width,
                 int height) {
  return stbi_write_png(path.c_str(), width, height, 1, pixels, width) != 0;
}

bool MakeDirectories(const std::string& dir) {
  for (size_t pos = 1; pos <= dir.size(); ++pos) {
    if (pos != dir.size() && dir[pos] != '/') continue;
    const std::string prefix = dir.substr(0, pos);
    if (mkdir(prefix.c_str(), 0755) != 0 && errno != EEXIST) return false;
  }
  return IsDirectory(dir);
}

std::string PngName(const std::string& name) {
  const size_t dot = name.rfind('.');
  return (dot == std::string::npos ? name : name.substr(0, dot)) + ".png";
}

}  // namespace edge
