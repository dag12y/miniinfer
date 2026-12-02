// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <sstream>
#include <stdexcept>

namespace miniinfer_marlin {
template<typename... Args>
[[noreturn]] inline void fail(const char* condition, const Args&... args) {
  std::ostringstream message;
  message << "Marlin check failed (" << condition << ") ";
  if constexpr (sizeof...(args) > 0) (message << ... << args);
  throw std::invalid_argument(message.str());
}
}
#define MARLIN_CHECK(test, ...) \
  do { if (!(test)) miniinfer_marlin::fail(#test, ##__VA_ARGS__); } while (false)
