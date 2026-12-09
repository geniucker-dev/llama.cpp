#pragma once

#include <cstddef>
#include <cstdint>

namespace planar {

constexpr int width = 2048;
constexpr int rows = 12288;
constexpr int qk = 256;
constexpr int blocks = width / qk;
constexpr int subblocks = width / 32;
constexpr int nsp = subblocks + 1;
constexpr int low_stride = nsp * 16;
constexpr int high_stride = nsp * 8;
constexpr int scale_stride = (nsp * 2 + 3) & ~3;
constexpr size_t low_size = size_t(rows) * low_stride;
constexpr size_t high_size = size_t(rows) * high_stride;
constexpr size_t scale_size = size_t(rows) * scale_stride;

}
