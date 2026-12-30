// One fixed-price relaxation, using the Toulbar2 sources shipped with jax-iopddl.
// The Python runner validates the seed plan and owns the clock and log.
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <algorithm>
#include <csignal>
#include <memory>
#include <numeric>
#include <sstream>
#include <unistd.h>
#include "toulbar2lib.hpp"

namespace py = pybind11;
using std::vector;
using Table = vector<vector<Cost>>;
using Interval = std::pair<int, int>;
constexpr Cost scale = 1LL << 48;
constexpr Cost forbidden = 1000000000000000000LL;

// Each process runs one solver. The hooks in tb2wcsp and tb2solver only
// publish root propagation, completed TRW-S passes and global search bounds.
struct Progress {
    py::function emit;
    Cost cap, correction, best = -1;
};
static Progress* current = nullptr;

void reportBound(Cost dual, const char* source, int sweep) {
    if (!current || dual <= current->best) return;
    if (dual > current->cap) throw std::runtime_error("Dual exceeds priced plan");
    current->best = dual;
    current->emit(dual - current->correction, source, sweep);
}

// Row indices refer to intervals between consecutive distinct endpoints.
static int compress(vector<Interval>& spans) {
    vector<int> times;
    for (auto [a, b] : spans) {
        times.push_back(a);
        times.push_back(b);
    }
    std::sort(times.begin(), times.end());
    times.erase(std::unique(times.begin(), times.end()), times.end());
    auto rank = [&](int t) { return std::lower_bound(times.begin(), times.end(), t) - times.begin(); };
    for (auto& [a, b] : spans) {
        a = rank(a);
        b = rank(b);
    }
    return times.size() - 1;
}

// Remove mandatory usage and divide by the coefficient gcd. Toulbar2
// expects a lower bound on a sum, so negate both sides of the capacity row.
static void postMemory(WeightedCSP& csp, int time, const vector<Interval>& spans,
                       const Table& usage, Cost capacity) {
    vector<int> scope;
    vector<vector<Cost>> rows;
    Cost divisor = 0, maximum = 0;
    for (size_t i = 0; i < spans.size(); ++i) {
        auto [a, b] = spans[i];
        if (time < a || time >= b) continue;
        auto [lo, hi] = std::minmax_element(usage[i].begin(), usage[i].end());
        capacity -= *lo;
        if (*hi == *lo) continue;
        maximum += *hi - *lo;
        scope.push_back(i);
        auto& row = rows.emplace_back();
        for (Cost value : usage[i]) {
            row.push_back(value - *lo);
            divisor = std::gcd(divisor, row.back());
        }
    }
    if (capacity < 0) throw std::runtime_error("Impossible memory row");
    if (maximum <= capacity) return;
    Cost rhs = capacity / divisor;
    std::ostringstream data;
    data << -rhs;
    for (const auto& row : rows) {
        data << ' ' << row.size();
        for (size_t j = 0; j < row.size(); ++j)
            data << ' ' << j << ' ' << -std::min(rhs + 1, row[j] / divisor);
    }
    auto coefficients = data.str();
    csp.postKnapsackConstraint(scope, coefficients, false, 1, false);
}

static void postCosts(WeightedCSP& csp, Table& unary, py::dict edges, Cost top) {
    for (size_t i = 0; i < unary.size(); ++i) {
        int id = csp.makeEnumeratedVariable(std::to_string(i), 0, unary[i].size() - 1);
        for (auto& c : unary[i]) c = std::min(c, top);
        csp.postUnaryConstraint(id, unary[i]);
    }
    auto ends = edges["nodes"].cast<py::list>();
    auto tables = edges["costs"].cast<py::list>();
    for (size_t e = 0; e < ends.size(); ++e) {
        auto [u, v] = ends[e].cast<std::pair<int, int>>();
        auto costs = tables[e].cast<vector<Cost>>();
        for (auto& c : costs) c = std::min(c, top);
        if (u == v) {
            vector<Cost> diagonal(unary.at(u).size());
            for (size_t i = 0; i < diagonal.size(); ++i)
                diagonal[i] = costs.at(i * (diagonal.size() + 1));
            csp.postUnaryConstraint(u, diagonal);
        } else if (std::all_of(costs.begin(), costs.end(), [&](Cost c) { return c == costs[0]; })) {
            csp.postNullaryConstraint(costs[0]);
        } else {
            csp.postBinaryConstraint(u, v, costs);
        }
    }
}

static std::string solve(py::dict problem, py::dict start, py::function remaining, py::function emit) {
    auto params = start["toulbar"].cast<py::dict>();
    auto nodes = problem["nodes"].cast<py::dict>();
    auto spans = nodes["intervals"].cast<vector<Interval>>();
    auto usage = nodes["usages"].cast<Table>();
    auto unary = nodes["costs"].cast<Table>();
    auto plan = start["strategies"].cast<vector<int>>();
    auto hard = params["hard_rows"].cast<vector<int>>();
    Cost capacity = problem["usage_limit"].cast<Cost>();
    int count = compress(spans);
    vector<Cost> prefix(count + 1);
    for (auto [t, weight] : params["prices"].cast<vector<std::pair<int, Cost>>>()) {
        if (t < 0 || t >= count || weight < 0) throw std::invalid_argument("Invalid price");
        prefix[t + 1] = weight;
    }
    for (int t : hard) {
        if (t < 0 || t >= count || prefix[t + 1]) throw std::invalid_argument("Invalid hard row");
    }
    std::partial_sum(prefix.begin(), prefix.end(), prefix.begin());

    // Rounding penalties down gives a relaxation. The final objective is
    // integral, so subtract floor(capacity * sum(prices)) from each dual.
    auto penalty = [](Cost bytes, Cost price) -> Cost {
        return static_cast<__int128>(bytes) * price / scale;
    };
    Cost correction = penalty(capacity, prefix.back());
    Cost cap = start["cost"].cast<Cost>();
    for (size_t i = 0; i < unary.size(); ++i) {
        auto [a, b] = spans[i];
        Cost price = prefix[b] - prefix[a];
        for (size_t j = 0; j < unary[i].size(); ++j) {
            Cost extra = penalty(usage[i][j], price);
            unary[i][j] = std::min(forbidden, unary[i][j] + extra);
            if (j == static_cast<size_t>(plan[i])) cap += extra;
        }
    }
    if (cap < 0 || cap >= (1LL << 53) - 1 || cap >= MAX_COST - 1)
        throw std::overflow_error("Unsafe priced upper bound");

    tb2init();
    ToulBar2::verbose = -1;
    ToulBar2::lds = 0;
    ToulBar2::seed = params["seed"].cast<int>();
    ToulBar2::decimalPoint = 0;
    auto mode = params["mode"].cast<std::string>();
    ToulBar2::vac = mode == "vac";
    if (mode == "vac") {
        ToulBar2::costThresholdPre = 1;
    } else if (mode == "trws" || mode == "chain") {
        ToulBar2::trwsAccuracy = 1e-6;
        ToulBar2::trwsNIter = params["iterations"].cast<int>();
        ToulBar2::trwsNIterNoChange = 5;
        ToulBar2::trwsOrder = mode == "chain";
    } else if (mode == "triangle") {
        ToulBar2::preprocessTernaryRPC = 64;
    } else {
        throw std::invalid_argument("Unknown Toulbar2 mode");
    }
    initCosts();
    std::unique_ptr<WeightedCSPSolver> solver(WeightedCSPSolver::makeWeightedCSPSolver(cap + 1));
    auto& csp = *solver->getWCSP();
    postCosts(csp, unary, problem["edges"].cast<py::dict>(), cap + 1);
    for (int t : hard) postMemory(csp, t, spans, usage, capacity);
    csp.sortConstraints();
    tb2checkOptions();

    int seconds = static_cast<int>(remaining().cast<double>()) - 3;
    if (seconds <= 0) return "TIME_LIMIT";
    Progress progress{emit, cap, correction};
    current = &progress;
    auto previous = std::signal(SIGALRM, timeOut);
    struct Cleanup {
        decltype(previous) handler;
        ~Cleanup() {
            alarm(0);
            std::signal(SIGALRM, handler);
            current = nullptr;
        }
    } cleanup{previous};
    ToulBar2::startCpuTime = cpuTime();
    ToulBar2::startRealTime = realTime();
    alarm(seconds);
    bool found = solver->solve();
    alarm(0);
    auto dual = solver->getDDualBound();
    if (!std::isfinite(dual) || dual < 0 || dual > cap || dual != std::floor(dual))
        throw std::runtime_error("Invalid final dual");
    reportBound(static_cast<Cost>(dual), "global", 0);
    if (found && solver->getSolutionValue() < progress.best)
        throw std::runtime_error("Inner solution contradicts dual");
    return found && solver->getSolutionValue() == progress.best ? "RELAXATION_SOLVED" : "TIME_LIMIT";
}

PYBIND11_MODULE(_toulbar, module) {
    module.def("solve", &solve);
}
