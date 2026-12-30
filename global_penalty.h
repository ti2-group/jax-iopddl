#pragma once

#include <algorithm>
#include <vector>

// The global ablation uses the node solver's randomized first sweep. Each
// later trial has one common weight. A broken result means the plan exceeds
// the memory cap. Preserve the trial order even for nonmonotone results.
inline bool update_global_penalties(std::vector<std::vector<double>>& weights,
                                    const std::vector<int>& broken) {
  if (std::all_of(broken.begin(), broken.end(), [](int b) { return b < 0; })) return false;
  std::vector<double> prices;
  for (const auto& row : weights) {
    prices.push_back(row.empty() ? 0.0 : *std::max_element(row.begin(), row.end()));
  }
  const auto [low, high] = std::minmax_element(prices.begin(), prices.end());
  double lower = *low, upper = *high;
  bool saw_broken = false, feasible = false;
  for (size_t j = 0; j < prices.size(); ++j) {
    if (broken[j] < 0) continue;
    if (broken[j] == 0) {
      if (!feasible) upper = prices[j];
      feasible = true;
    } else if (feasible) {
      feasible = false;
      upper = *high;
    } else {
      saw_broken = true;
      lower = prices[j];
    }
  }
  if (!saw_broken) lower /= 1000.0;
  if (!feasible) upper *= 2.0;
  for (size_t j = 0; j < prices.size(); ++j) {
    double price = lower + (j + 1) * (upper - lower) / prices.size();
    std::fill(weights[j].begin(), weights[j].end(), price);
  }
  return true;
}
