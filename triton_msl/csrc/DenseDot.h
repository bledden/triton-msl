// The recognizer reads the original, encoded TTGIR. A successful match proves
// addresses relative to three base pointers, not the extent of any allocation.
#pragma once
#include <optional>
#include <string>

struct DenseDot {
  int m, n, k;
  std::string symbol;
};

std::optional<DenseDot> recognizeDenseDot(const char *text);
