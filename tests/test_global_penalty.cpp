#include "../global_penalty.h"
#include <cmath>
#include <stdexcept>

static void check(std::vector<int> broken, std::vector<double> expected) {
  std::vector<std::vector<double>> weights{{0, 1}, {10, 4}, {60, 100}};
  if (!update_global_penalties(weights, broken)) throw std::runtime_error("Missing update");
  for (size_t i = 0; i < expected.size(); ++i) {
    for (double v : weights[i]) {
      if (std::abs(v - expected[i]) > 1e-10) throw std::runtime_error("Wrong global weight");
    }
  }
}

int main() {
  check({1, 0, 0}, {4, 7, 10});
  check({0, 0, 0}, {0.334, 0.667, 1});
  check({1, 1, 1}, {400.0 / 3, 500.0 / 3, 200});
  check({1, -2, 0}, {34, 67, 100});
  check({0, 1, 0}, {33.334, 66.667, 100});
  std::vector<std::vector<double>> failed{{1}, {10}};
  const auto original = failed;
  if (update_global_penalties(failed, {-2, -2}) || failed != original)
    throw std::runtime_error("Updated with no evidence");
}
