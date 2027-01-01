#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#include "IO.hpp"
#include "Model.hpp"
#include "SolverIPOPT.hpp"
#include "SolverNLOPT.hpp"
#include "SparseModel.hpp"

using namespace MPC_POMDP;

namespace {

struct Stats {
    int runs = 0;
    int success = 0;
    int feasible_not_conv = 0;
    int infeasible = 0;
    int timeout = 0;
    int failed = 0;
    double p50_ms = 0.0;
    double p95_ms = 0.0;
    double p99_ms = 0.0;
    double max_ms = 0.0;
    double avg_iters = 0.0;
    double avg_evals = 0.0;
    double obj = 0.0;
    double vio = 0.0;
    double max_simplex = 0.0;
    double max_bound = 0.0;
    std::vector<double> gamma;
};

double percentile(std::vector<double> v, double q) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const size_t idx = std::min(v.size() - 1, static_cast<size_t>(std::ceil(q * static_cast<double>(v.size())) - 1));
    return v[idx];
}

size_t countTransitionNNZ(const SparseModel& m) {
    size_t nnz = 0;
    for (size_t a = 0; a < m.getA(); ++a) {
        nnz += static_cast<size_t>(m.getTransitionFunction(a).nonZeros());
    }
    return nnz;
}

template <typename Fn>
Stats runBench(const std::string& label, int repeats, Fn&& fn) {
    Stats st;
    st.runs = repeats;
    std::vector<double> times_ms;
    times_ms.reserve(static_cast<size_t>(repeats));
    double iter_sum = 0.0, eval_sum = 0.0;

    for (int i = 0; i < repeats; ++i) {
        const SolveResult r = fn();
        times_ms.push_back(r.solve_time_sec * 1000.0);
        iter_sum += static_cast<double>(r.iterations);
        eval_sum += static_cast<double>(r.objective_evals);
        switch (r.status) {
            case SolverStatus::Success: ++st.success; break;
            case SolverStatus::FeasibleNotConverged: ++st.feasible_not_conv; break;
            case SolverStatus::Infeasible: ++st.infeasible; break;
            case SolverStatus::Timeout: ++st.timeout; break;
            default: ++st.failed; break;
        }
        if (i == 0) {
            st.obj = r.objective_value;
            st.vio = r.violation_probability;
            st.max_simplex = r.max_simplex_residual;
            st.max_bound = r.max_bound_violation;
            st.gamma = r.gamma;
        }
    }

    st.p50_ms = percentile(times_ms, 0.50);
    st.p95_ms = percentile(times_ms, 0.95);
    st.p99_ms = percentile(times_ms, 0.99);
    st.max_ms = *std::max_element(times_ms.begin(), times_ms.end());
    st.avg_iters = iter_sum / static_cast<double>(repeats);
    st.avg_evals = eval_sum / static_cast<double>(repeats);

    std::cout << std::fixed << std::setprecision(3)
              << "[BENCH] " << label
              << " runs=" << st.runs
              << " ok=" << st.success
              << " feas_nc=" << st.feasible_not_conv
              << " infeas=" << st.infeasible
              << " timeout=" << st.timeout
              << " fail=" << st.failed
              << " | P50=" << st.p50_ms << "ms"
              << " P95=" << st.p95_ms << "ms"
              << " P99=" << st.p99_ms << "ms"
              << " Max=" << st.max_ms << "ms"
              << " | iters=" << st.avg_iters
              << " evals=" << st.avg_evals
              << std::setprecision(6)
              << " | obj=" << st.obj
              << " vio=" << st.vio
              << " simplex_res=" << std::scientific << std::setprecision(2) << st.max_simplex
              << " bound_viol=" << st.max_bound
              << std::defaultfloat << std::endl;

    return st;
}

double maxAbsDiff(const std::vector<double>& a, const std::vector<double>& b) {
    if (a.size() != b.size()) return -1.0;
    double d = 0.0;
    for (size_t i = 0; i < a.size(); ++i) d = std::max(d, std::fabs(a[i] - b[i]));
    return d;
}

} // namespace

int main(int argc, char** argv) {
    const std::string input_dir = (argc > 1) ? std::string(argv[1]) : std::string("../input");

    // 1. overtake.POMDP (S=2091, A=5, H=5, eps=0.05) — Sparse vs Dense Model, Dense vs Sparse Belief, NLOPT vs IPOPT
    {
        std::ifstream ifs_s(input_dir + "/overtake.POMDP");
        const SparseModel sm = parseCassandraSparse(ifs_s);
        std::ifstream ifs_d(input_dir + "/overtake.POMDP");
        const Model dm = parseCassandra(ifs_d);

        std::cout << "\n=== Scenario: overtake.POMDP | S=" << sm.getS() << " A=" << sm.getA()
                  << " O=" << sm.getO() << " nnz(T)=" << countTransitionNNZ(sm)
                  << " H=5 eps=0.05 ===" << std::endl;

        Belief b_dense = Belief::Zero(static_cast<Eigen::Index>(sm.getS()));
        b_dense(328) = 1.0;
        SparseBelief b_sparse(static_cast<Eigen::Index>(sm.getS()));
        b_sparse.insert(328) = 1.0;

        POMDPSolver_NLOPT nlopt_s(5, 0.05, ObjectiveSense::MinimizeCost);
        POMDPSolver_IPOPT ipopt_lm(5, 0.05, ObjectiveSense::MinimizeCost);
        POMDPSolver_IPOPT ipopt_ex(5, 0.05, ObjectiveSense::MinimizeCost);
        ipopt_ex.setUseExactHessian(true);

        const Stats s_nlopt_sp = runBench("overtake/NLOPT/SparseModel+DenseBelief", 20, [&] { return nlopt_s.solveStep(sm, b_dense); });
        const Stats s_nlopt_sb = runBench("overtake/NLOPT/SparseModel+SparseBelief", 20, [&] { return nlopt_s.solveStep(sm, b_sparse); });
        const Stats s_nlopt_dn = runBench("overtake/NLOPT/DenseModel+DenseBelief", 3, [&] { return nlopt_s.solveStep(dm, b_dense); });
        const Stats s_ipopt_lm = runBench("overtake/IPOPT-LM/SparseModel+DenseBelief", 20, [&] { return ipopt_lm.solveStep(sm, b_dense); });
        const Stats s_ipopt_ex = runBench("overtake/IPOPT-Exact/SparseModel+DenseBelief", 20, [&] { return ipopt_ex.solveStep(sm, b_dense); });

        std::cout << std::scientific << std::setprecision(3)
                  << "  [DIFF] SparseBelief vs DenseBelief: |d_obj|=" << std::fabs(s_nlopt_sp.obj - s_nlopt_sb.obj)
                  << ", max|d_gamma|=" << maxAbsDiff(s_nlopt_sp.gamma, s_nlopt_sb.gamma) << std::endl
                  << "  [DIFF] DenseModel vs SparseModel:   |d_obj|=" << std::fabs(s_nlopt_sp.obj - s_nlopt_dn.obj)
                  << ", max|d_gamma|=" << maxAbsDiff(s_nlopt_sp.gamma, s_nlopt_dn.gamma) << std::endl
                  << "  [DIFF] NLOPT vs IPOPT-LM:           |d_obj|=" << std::fabs(s_nlopt_sp.obj - s_ipopt_lm.obj)
                  << ", max|d_gamma|=" << maxAbsDiff(s_nlopt_sp.gamma, s_ipopt_lm.gamma) << std::endl
                  << "  [DIFF] IPOPT-LM vs IPOPT-Exact:     |d_obj|=" << std::fabs(s_ipopt_lm.obj - s_ipopt_ex.obj)
                  << ", max|d_gamma|=" << maxAbsDiff(s_ipopt_lm.gamma, s_ipopt_ex.gamma)
                  << std::defaultfloat << std::endl;
    }

    // 2. CDC19_overtake.POMDP (S=2448, A=9, H=3, eps=0.05) — A != H!
    {
        std::ifstream ifs(input_dir + "/CDC19_overtake.POMDP");
        const SparseModel sm = parseCassandraSparse(ifs);
        std::cout << "\n=== Scenario: CDC19_overtake.POMDP | S=" << sm.getS() << " A=" << sm.getA()
                  << " O=" << sm.getO() << " nnz(T)=" << countTransitionNNZ(sm)
                  << " H=3 eps=0.05 ===" << std::endl;

        Belief b = Belief::Zero(static_cast<Eigen::Index>(sm.getS()));
        b(1360) = 0.5;
        b(136) = 0.5;

        POMDPSolver_NLOPT nlopt_s(3, 0.05, ObjectiveSense::MinimizeCost);
        POMDPSolver_IPOPT ipopt_lm(3, 0.05, ObjectiveSense::MinimizeCost);

        const Stats sn = runBench("CDC19_overtake/NLOPT/SparseModel", 20, [&] { return nlopt_s.solveStep(sm, b); });
        const Stats sn_ms = runBench("CDC19_overtake/NLOPT-MultiStart4/SparseModel", 5, [&] { return nlopt_s.solveStepMultiStart(sm, b, {}, 4); });
        const Stats si = runBench("CDC19_overtake/IPOPT-LM/SparseModel", 20, [&] { return ipopt_lm.solveStep(sm, b); });
        std::cout << std::scientific << std::setprecision(3)
                  << "  [DIFF] NLOPT-Single vs IPOPT-LM: |d_obj|=" << std::fabs(sn.obj - si.obj)
                  << " | NLOPT-MS4 vs IPOPT-LM: |d_obj|=" << std::fabs(sn_ms.obj - si.obj)
                  << std::defaultfloat << std::endl;
    }

    // 3. CDC19_intersection.POMDP (S=7938, A=3, H=3, eps=0.01)
    {
        std::ifstream ifs(input_dir + "/CDC19_intersection.POMDP");
        const SparseModel sm = parseCassandraSparse(ifs);
        std::cout << "\n=== Scenario: CDC19_intersection.POMDP | S=" << sm.getS() << " A=" << sm.getA()
                  << " O=" << sm.getO() << " nnz(T)=" << countTransitionNNZ(sm)
                  << " H=3 eps=0.01 ===" << std::endl;

        Belief b = Belief::Zero(static_cast<Eigen::Index>(sm.getS()));
        b(3969) = 0.5;
        b(0) = 0.5;

        POMDPSolver_NLOPT nlopt_s(3, 0.01, ObjectiveSense::MinimizeCost);
        POMDPSolver_IPOPT ipopt_lm(3, 0.01, ObjectiveSense::MinimizeCost);

        const Stats sn = runBench("CDC19_intersection/NLOPT/SparseModel", 20, [&] { return nlopt_s.solveStep(sm, b); });
        const Stats si = runBench("CDC19_intersection/IPOPT-LM/SparseModel", 20, [&] { return ipopt_lm.solveStep(sm, b); });
        const Stats si_ms = runBench("CDC19_intersection/IPOPT-LM-MultiStart4/SparseModel", 5, [&] { return ipopt_lm.solveStepMultiStart(sm, b, {}, 4); });
        std::cout << std::scientific << std::setprecision(3)
                  << "  [DIFF] NLOPT vs IPOPT-Single: |d_obj|=" << std::fabs(sn.obj - si.obj)
                  << " | NLOPT vs IPOPT-MS4: |d_obj|=" << std::fabs(sn.obj - si_ms.obj)
                  << std::defaultfloat << std::endl;
    }

    // 4. CDC19_merge.POMDP (S=15876, A=4, H=3, eps=0.01)
    {
        std::ifstream ifs(input_dir + "/CDC19_merge.POMDP");
        const SparseModel sm = parseCassandraLarge(ifs);
        std::cout << "\n=== Scenario: CDC19_merge.POMDP | S=" << sm.getS() << " A=" << sm.getA()
                  << " O=" << sm.getO() << " nnz(T)=" << countTransitionNNZ(sm)
                  << " H=3 eps=0.01 ===" << std::endl;

        Belief b = Belief::Zero(static_cast<Eigen::Index>(sm.getS()));
        b(2688) = 0.5;
        b(10626) = 0.5;

        POMDPSolver_NLOPT nlopt_s(3, 0.01, ObjectiveSense::MinimizeCost);
        POMDPSolver_IPOPT ipopt_lm(3, 0.01, ObjectiveSense::MinimizeCost);

        const Stats sn = runBench("CDC19_merge/NLOPT/SparseModel", 10, [&] { return nlopt_s.solveStep(sm, b); });
        const Stats si = runBench("CDC19_merge/IPOPT-LM/SparseModel", 10, [&] { return ipopt_lm.solveStep(sm, b); });
        std::cout << std::scientific << std::setprecision(3)
                  << "  [DIFF] NLOPT vs IPOPT-LM: |d_obj|=" << std::fabs(sn.obj - si.obj)
                  << std::defaultfloat << std::endl;
    }

    // 5. Force_merge.POMDP (S=15876, A=4, H=3, eps=0.01)
    {
        std::ifstream ifs(input_dir + "/Force_merge.POMDP");
        const SparseModel sm = parseCassandraLarge(ifs);
        std::cout << "\n=== Scenario: Force_merge.POMDP | S=" << sm.getS() << " A=" << sm.getA()
                  << " O=" << sm.getO() << " nnz(T)=" << countTransitionNNZ(sm)
                  << " H=3 eps=0.01 ===" << std::endl;

        Belief b = Belief::Zero(static_cast<Eigen::Index>(sm.getS()));
        b(2688) = 0.5;
        b(10626) = 0.5;

        POMDPSolver_NLOPT nlopt_s(3, 0.01, ObjectiveSense::MinimizeCost);
        POMDPSolver_IPOPT ipopt_lm(3, 0.01, ObjectiveSense::MinimizeCost);

        const Stats sn = runBench("Force_merge/NLOPT/SparseModel", 10, [&] { return nlopt_s.solveStep(sm, b); });
        const Stats sn_ms = runBench("Force_merge/NLOPT-MultiStart4/SparseModel", 5, [&] { return nlopt_s.solveStepMultiStart(sm, b, {}, 4); });
        const Stats si = runBench("Force_merge/IPOPT-LM/SparseModel", 10, [&] { return ipopt_lm.solveStep(sm, b); });
        std::cout << std::scientific << std::setprecision(3)
                  << "  [DIFF] NLOPT-Single vs IPOPT-LM: |d_obj|=" << std::fabs(sn.obj - si.obj)
                  << " | NLOPT-MS4 vs IPOPT-LM: |d_obj|=" << std::fabs(sn_ms.obj - si.obj)
                  << std::defaultfloat << std::endl;
    }

    return 0;
}
