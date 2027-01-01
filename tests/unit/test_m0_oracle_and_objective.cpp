#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "CPOMDPObjective.hpp"
#include "Model.hpp"
#include "SolverIPOPT.hpp"
#include "SolverNLOPT.hpp"
#include "SparseModel.hpp"

using namespace MPC_POMDP;

namespace {

int g_failures = 0;

void expect(bool cond, const std::string& msg) {
    if (!cond) {
        std::cerr << "[FAIL] " << msg << std::endl;
        ++g_failures;
    }
}

void expectNear(double actual, double expected, double tol, const std::string& msg) {
    if (!std::isfinite(actual) || std::fabs(actual - expected) > tol) {
        std::cerr << "[FAIL] " << msg << ": actual=" << std::setprecision(12) << actual
                  << ", expected=" << expected << ", diff=" << std::fabs(actual - expected)
                  << " > tol=" << tol << std::endl;
        ++g_failures;
    }
}

// ============================================================================
// Independent Exhaustive Trajectory-Tree Oracle (Zero shared solver code!)
// ============================================================================

struct RawPOMDP {
    size_t S = 0;
    size_t A = 0;
    size_t O = 0;
    double discount = 1.0;
    // T[s][a][s1]
    std::vector<std::vector<std::vector<double>>> T;
    // R[s][a][s1]
    std::vector<std::vector<std::vector<double>>> R;
    // OM[s1][a][o]
    std::vector<std::vector<std::vector<double>>> OM;
    std::vector<bool> TER;
    std::vector<bool> VIO;

    Model toDenseModel() const {
        return Model(S, A, O, T, R, OM, TER, VIO, discount);
    }

    SparseModel toSparseModel() const {
        return SparseModel(S, A, O, T, R, OM, TER, VIO, discount);
    }
};

struct OracleEval {
    double objective = 0.0;
    double cumulative_violation = 0.0;
};

// Recursively enumerates ALL state-action paths (s_0, a_0, s_1, ..., s_H)
// to compute exact expected discounted objective and exact first-hitting
// cumulative violation probability P(exists t in {1..H} : s_t in V).
void enumeratePathsRec(
    const RawPOMDP& p,
    int t,
    int H,
    size_t s,
    double path_prob,
    double discount_pow,
    bool already_violated,
    const std::vector<double>& gamma,
    OracleEval& out
) {
    if (path_prob == 0.0) return;
    if (t == H) {
        if (already_violated) {
            out.cumulative_violation += path_prob;
        }
        return;
    }

    for (size_t a = 0; a < p.A; ++a) {
        const double ga = gamma[static_cast<size_t>(t) * p.A + a];
        if (ga == 0.0) continue;
        for (size_t s1 = 0; s1 < p.S; ++s1) {
            const double tp = p.T[s][a][s1];
            if (tp == 0.0) continue;
            const double next_prob = path_prob * ga * tp;
            out.objective += next_prob * discount_pow * p.R[s][a][s1];
            const bool next_vio = already_violated || p.VIO[s1];
            enumeratePathsRec(
                p, t + 1, H, s1, next_prob, discount_pow * p.discount, next_vio, gamma, out
            );
        }
    }
}

OracleEval oracleEvaluatePolicy(
    const RawPOMDP& p,
    const std::vector<double>& b0,
    int H,
    const std::vector<double>& gamma
) {
    OracleEval out;
    for (size_t s0 = 0; s0 < p.S; ++s0) {
        if (b0[s0] == 0.0) continue;
        // Note: t=0 is NOT counted as a predicted violation (t=1..H window).
        enumeratePathsRec(p, 0, H, s0, b0[s0], 1.0, false, gamma, out);
    }
    return out;
}

struct PureOracleResult {
    bool feasible = false;
    double best_objective = 0.0;
    double best_violation = 0.0;
    std::vector<size_t> best_actions;
};

PureOracleResult oracleExhaustivePurePolicies(
    const RawPOMDP& p,
    const std::vector<double>& b0,
    int H,
    double epsilon,
    ObjectiveSense sense
) {
    PureOracleResult best;
    best.best_objective = (sense == ObjectiveSense::MinimizeCost)
        ? std::numeric_limits<double>::infinity()
        : -std::numeric_limits<double>::infinity();

    size_t total_seq = 1;
    for (int t = 0; t < H; ++t) total_seq *= p.A;

    for (size_t code = 0; code < total_seq; ++code) {
        std::vector<size_t> seq(static_cast<size_t>(H), 0);
        std::vector<double> gamma(static_cast<size_t>(H) * p.A, 0.0);
        size_t tmp = code;
        for (int t = 0; t < H; ++t) {
            seq[static_cast<size_t>(t)] = tmp % p.A;
            gamma[static_cast<size_t>(t) * p.A + seq[static_cast<size_t>(t)]] = 1.0;
            tmp /= p.A;
        }

        const OracleEval ev = oracleEvaluatePolicy(p, b0, H, gamma);
        if (ev.cumulative_violation <= epsilon + 1e-12) {
            const bool better = !best.feasible ||
                (sense == ObjectiveSense::MinimizeCost
                    ? (ev.objective < best.best_objective - 1e-12)
                    : (ev.objective > best.best_objective + 1e-12));
            if (better) {
                best.feasible = true;
                best.best_objective = ev.objective;
                best.best_violation = ev.cumulative_violation;
                best.best_actions = seq;
            }
        }
    }
    return best;
}

// Exact H=1 LP oracle over the entire simplex Delta(A):
// optimum of a 1-constraint LP over the simplex is achieved either at a vertex e_i
// or at a pairwise intersection of the active constraint V(gamma) = epsilon on an edge (i, j).
struct SimplexLPOracleResult {
    bool feasible = false;
    double best_objective = 0.0;
    double best_violation = 0.0;
    std::vector<double> best_gamma;
};

SimplexLPOracleResult oracleExact1StepLP(
    const RawPOMDP& p,
    const std::vector<double>& b0,
    double epsilon,
    ObjectiveSense sense
) {
    SimplexLPOracleResult best;
    best.best_objective = (sense == ObjectiveSense::MinimizeCost)
        ? std::numeric_limits<double>::infinity()
        : -std::numeric_limits<double>::infinity();

    std::vector<double> obj_a(p.A, 0.0);
    std::vector<double> vio_a(p.A, 0.0);
    for (size_t a = 0; a < p.A; ++a) {
        std::vector<double> g(p.A, 0.0);
        g[a] = 1.0;
        const OracleEval ev = oracleEvaluatePolicy(p, b0, 1, g);
        obj_a[a] = ev.objective;
        vio_a[a] = ev.cumulative_violation;
    }

    auto consider = [&](const std::vector<double>& g) {
        const OracleEval ev = oracleEvaluatePolicy(p, b0, 1, g);
        if (ev.cumulative_violation > epsilon + 1e-12) return;
        const bool better = !best.feasible ||
            (sense == ObjectiveSense::MinimizeCost
                ? (ev.objective < best.best_objective - 1e-12)
                : (ev.objective > best.best_objective + 1e-12));
        if (better) {
            best.feasible = true;
            best.best_objective = ev.objective;
            best.best_violation = ev.cumulative_violation;
            best.best_gamma = g;
        }
    };

    // Vertices
    for (size_t a = 0; a < p.A; ++a) {
        std::vector<double> g(p.A, 0.0);
        g[a] = 1.0;
        consider(g);
    }

    // Active-constraint edge intersections
    for (size_t i = 0; i < p.A; ++i) {
        for (size_t j = i + 1; j < p.A; ++j) {
            if (std::fabs(vio_a[i] - vio_a[j]) < 1e-15) continue;
            const double alpha = (epsilon - vio_a[j]) / (vio_a[i] - vio_a[j]);
            if (alpha >= 0.0 && alpha <= 1.0) {
                std::vector<double> g(p.A, 0.0);
                g[i] = alpha;
                g[j] = 1.0 - alpha;
                consider(g);
            }
        }
    }
    return best;
}

RawPOMDP makeEmptyRawPOMDP(size_t S, size_t A, size_t O, double discount = 1.0) {
    RawPOMDP p;
    p.S = S;
    p.A = A;
    p.O = O;
    p.discount = discount;
    p.T.assign(S, std::vector<std::vector<double>>(A, std::vector<double>(S, 0.0)));
    p.R.assign(S, std::vector<std::vector<double>>(A, std::vector<double>(S, 0.0)));
    p.OM.assign(S, std::vector<std::vector<double>>(A, std::vector<double>(O, 0.0)));
    for (size_t s = 0; s < S; ++s) {
        for (size_t a = 0; a < A; ++a) {
            p.OM[s][a][0] = 1.0;
        }
    }
    p.TER.assign(S, false);
    p.VIO.assign(S, false);
    return p;
}

Belief toBelief(const std::vector<double>& v) {
    Belief b(static_cast<Eigen::Index>(v.size()));
    for (size_t i = 0; i < v.size(); ++i) b(static_cast<Eigen::Index>(i)) = v[i];
    return b;
}

// ============================================================================
// Test 1: Minimal 2-action, 3-state POMDP — Objective Direction Consistency
// ============================================================================
void testObjectiveDirectionBothSenses() {
    std::cout << "--- Test 1: Objective Direction (MinimizeCost vs MaximizeReward) ---" << std::endl;
    RawPOMDP p = makeEmptyRawPOMDP(3, 2, 1, 1.0);
    // From s=0: a=0 -> s=1 (val=1.0), a=1 -> s=2 (val=10.0)
    // Absorbing at s=1 and s=2.
    p.T[0][0][1] = 1.0; p.R[0][0][1] = 1.0;
    p.T[0][1][2] = 1.0; p.R[0][1][2] = 10.0;
    p.T[1][0][1] = 1.0; p.T[1][1][1] = 1.0;
    p.T[2][0][2] = 1.0; p.T[2][1][2] = 1.0;

    const std::vector<double> b0_vec = {1.0, 0.0, 0.0};
    const Belief b0 = toBelief(b0_vec);
    const Model dense_m = p.toDenseModel();
    const SparseModel sparse_m = p.toSparseModel();

    for (ObjectiveSense sense : {ObjectiveSense::MinimizeCost, ObjectiveSense::MaximizeReward}) {
        const PureOracleResult oracle = oracleExhaustivePurePolicies(p, b0_vec, 1, 0.05, sense);
        expect(oracle.feasible, "Test1 oracle feasible");

        POMDPSolver_NLOPT nlopt_solver(1, 0.05, sense);
        const SolveResult r_nlopt_dense = nlopt_solver.solveStep(dense_m, b0);
        const SolveResult r_nlopt_sparse = nlopt_solver.solveStep(sparse_m, b0);

        POMDPSolver_IPOPT ipopt_lm(1, 0.05, sense);
        const SolveResult r_ipopt_lm = ipopt_lm.solveStep(sparse_m, b0);

        POMDPSolver_IPOPT ipopt_exact(1, 0.05, sense);
        ipopt_exact.setUseExactHessian(true);
        const SolveResult r_ipopt_exact = ipopt_exact.solveStep(sparse_m, b0);

        const double expected_g0 = (sense == ObjectiveSense::MinimizeCost) ? 1.0 : 0.0;
        const double expected_g1 = (sense == ObjectiveSense::MinimizeCost) ? 0.0 : 1.0;

        for (const auto& [name, r] : std::vector<std::pair<std::string, SolveResult>>{
                 {"NLOPT-Dense", r_nlopt_dense},
                 {"NLOPT-Sparse", r_nlopt_sparse},
                 {"IPOPT-LM", r_ipopt_lm},
                 {"IPOPT-Exact", r_ipopt_exact}}) {
            const std::string tag = name + " (" + toString(sense) + ")";
            expect(r.isUsable(), tag + " usable");
            expect(r.status == SolverStatus::Success, tag + " status==Success");
            expectNear(r.objective_value, oracle.best_objective, 1e-5, tag + " obj==oracle");
            expectNear(r.gamma[0], expected_g0, 1e-4, tag + " gamma[0]");
            expectNear(r.gamma[1], expected_g1, 1e-4, tag + " gamma[1]");
            expectNear(r.max_simplex_residual, 0.0, 1e-6, tag + " simplex residual");
            expectNear(r.violation_probability, 0.0, 1e-6, tag + " zero violation");
        }
    }
}

// ============================================================================
// Test 2: Multi-step A != H (A=2, H=3) & Discount Weighting vs Exhaustive Oracle
// ============================================================================
void testMultiStepHorizonMismatchAndDiscount() {
    std::cout << "--- Test 2: Multi-step A!=H (A=2, H=3) & Discount Factor ---" << std::endl;
    // 3 states: s0 (start), s1 (fast-return), s2 (delayed-high-return)
    // At s0:
    //   a=0: immediate reward 4.0, stays at s0 (prob 1) -> subsequent steps can get 4.0 each
    //   a=1: immediate reward 0.0, transitions to s2 (prob 1)
    // At s2:
    //   a=0: reward 0.0, transitions to s1
    //   a=1: reward 10.0, stays at s2
    // At s1:
    //   a=0/1: reward 1.0, stays at s1
    // For H=3 from s0 under MaximizeReward:
    //   seq (0,0,0): 4 + 4*beta + 4*beta^2
    //   seq (1,1,1): 0 + 10*beta + 10*beta^2
    //   At beta=1.0: (0,0,0)=12, (1,1,1)=20 -> optimal is (1,1,1) = 20!
    //   At beta=0.3: (0,0,0)=4 + 1.2 + 0.36 = 5.56, (1,1,1)=0 + 3.0 + 0.9 = 3.9 -> optimal is (0,0,0) = 5.56!
    for (double beta : {1.0, 0.3}) {
        RawPOMDP p = makeEmptyRawPOMDP(3, 2, 1, beta);
        p.T[0][0][0] = 1.0; p.R[0][0][0] = 4.0;
        p.T[0][1][2] = 1.0; p.R[0][1][2] = 0.0;
        p.T[2][0][1] = 1.0; p.R[2][0][1] = 0.0;
        p.T[2][1][2] = 1.0; p.R[2][1][2] = 10.0;
        p.T[1][0][1] = 1.0; p.R[1][0][1] = 1.0;
        p.T[1][1][1] = 1.0; p.R[1][1][1] = 1.0;

        const std::vector<double> b0_vec = {1.0, 0.0, 0.0};
        const Belief b0 = toBelief(b0_vec);
        const SparseModel m = p.toSparseModel();

        const int H = 3; // A=2 != H=3! Directly tests the old i*h Jacobian bug!
        const PureOracleResult oracle = oracleExhaustivePurePolicies(
            p, b0_vec, H, 0.1, ObjectiveSense::MaximizeReward
        );

        const double expected_opt = (beta == 1.0) ? 20.0 : (4.0 + 4.0 * 0.3 + 4.0 * 0.09);
        expectNear(oracle.best_objective, expected_opt, 1e-10, "Test2 oracle analytical check");

        POMDPSolver_NLOPT nlopt_solver(H, 0.1, ObjectiveSense::MaximizeReward);
        const SolveResult r_nlopt = nlopt_solver.solveStep(m, b0);

        POMDPSolver_IPOPT ipopt_lm(H, 0.1, ObjectiveSense::MaximizeReward);
        const SolveResult r_ipopt_lm = ipopt_lm.solveStep(m, b0);

        POMDPSolver_IPOPT ipopt_exact(H, 0.1, ObjectiveSense::MaximizeReward);
        ipopt_exact.setUseExactHessian(true);
        const SolveResult r_ipopt_exact = ipopt_exact.solveStep(m, b0);

        for (const auto& [name, r] : std::vector<std::pair<std::string, SolveResult>>{
                 {"NLOPT", r_nlopt}, {"IPOPT-LM", r_ipopt_lm}, {"IPOPT-Exact", r_ipopt_exact}}) {
            const std::string tag = name + " (beta=" + std::to_string(beta) + ")";
            expect(r.isUsable(), tag + " usable");
            expectNear(r.objective_value, oracle.best_objective, 1e-4, tag + " obj==oracle");
            expectNear(r.max_simplex_residual, 0.0, 1e-6, tag + " simplex residual");
            expectNear(r.max_bound_violation, 0.0, 1e-6, tag + " bound violation");
        }
    }

    // Also test A=4, H=2 (A > H) normalization constraints!
    {
        RawPOMDP p = makeEmptyRawPOMDP(2, 4, 1, 1.0);
        const double costs[4] = {5.0, 1.0, 8.0, 3.0};
        for (size_t a = 0; a < 4; ++a) {
            p.T[0][a][1] = 1.0; p.R[0][a][1] = costs[a];
            p.T[1][a][1] = 1.0; p.R[1][a][1] = costs[a];
        }
        const std::vector<double> b0_vec = {1.0, 0.0};
        const Belief b0 = toBelief(b0_vec);
        const SparseModel m = p.toSparseModel();
        const PureOracleResult oracle = oracleExhaustivePurePolicies(
            p, b0_vec, 2, 0.1, ObjectiveSense::MinimizeCost
        );
        expectNear(oracle.best_objective, 2.0, 1e-12, "Test2 A=4 H=2 oracle==2.0");

        POMDPSolver_NLOPT nlopt_s(2, 0.1, ObjectiveSense::MinimizeCost);
        POMDPSolver_IPOPT ipopt_s(2, 0.1, ObjectiveSense::MinimizeCost);
        const SolveResult r1 = nlopt_s.solveStep(m, b0);
        const SolveResult r2 = ipopt_s.solveStep(m, b0);
        expect(r1.isUsable() && r2.isUsable(), "Test2 A=4 H=2 usable");
        expectNear(r1.objective_value, 2.0, 1e-5, "Test2 A=4 H=2 NLOPT obj");
        expectNear(r2.objective_value, 2.0, 1e-5, "Test2 A=4 H=2 IPOPT obj");
        expectNear(r1.max_simplex_residual, 0.0, 1e-6, "Test2 A=4 H=2 NLOPT simplex");
        expectNear(r2.max_simplex_residual, 0.0, 1e-6, "Test2 A=4 H=2 IPOPT simplex");
    }
}

// ============================================================================
// Test 3: Active Chance Constraint — Exact Mixed Randomized Optimal Policy
// ============================================================================
void testActiveChanceConstraintMixedOptimal() {
    std::cout << "--- Test 3: Active Chance Constraint (Exact Mixed Optimal Policy) ---" << std::endl;
    // 3 states: s0 (init), s1 (safe), s2 (violation)
    // Action 0 (aggressive): cost 0.0, transitions to s2(V) with prob 0.4, s1 with prob 0.6
    // Action 1 (conservative): cost 10.0, transitions to s1 with prob 1.0
    // epsilon = 0.1:
    //   Exact LP optimum under MinimizeCost:
    //     gamma_0 = 0.1 / 0.4 = 0.25, gamma_1 = 0.75
    //     J* = 0.25 * 0.0 + 0.75 * 10.0 = 7.5
    //     V* = 0.25 * 0.4 = 0.10
    RawPOMDP p = makeEmptyRawPOMDP(3, 2, 1, 1.0);
    p.VIO[2] = true;
    p.T[0][0][1] = 0.6; p.T[0][0][2] = 0.4;
    p.R[0][0][1] = 0.0; p.R[0][0][2] = 0.0;
    p.T[0][1][1] = 1.0; p.R[0][1][1] = 10.0;
    p.T[1][0][1] = 1.0; p.T[1][1][1] = 1.0;
    p.T[2][0][2] = 1.0; p.T[2][1][2] = 1.0;

    const std::vector<double> b0_vec = {1.0, 0.0, 0.0};
    const Belief b0 = toBelief(b0_vec);
    const Model dense_m = p.toDenseModel();
    const SparseModel sparse_m = p.toSparseModel();
    const double eps = 0.1;

    const SimplexLPOracleResult oracle = oracleExact1StepLP(
        p, b0_vec, eps, ObjectiveSense::MinimizeCost
    );
    expect(oracle.feasible, "Test3 LP oracle feasible");
    expectNear(oracle.best_objective, 7.5, 1e-12, "Test3 LP oracle obj==7.5");
    expectNear(oracle.best_gamma[0], 0.25, 1e-12, "Test3 LP oracle gamma[0]==0.25");
    expectNear(oracle.best_gamma[1], 0.75, 1e-12, "Test3 LP oracle gamma[1]==0.75");

    POMDPSolver_NLOPT nlopt_s(1, eps, ObjectiveSense::MinimizeCost);
    const SolveResult r_nlopt_d = nlopt_s.solveStep(dense_m, b0);
    const SolveResult r_nlopt_s = nlopt_s.solveStep(sparse_m, b0);

    POMDPSolver_IPOPT ipopt_lm(1, eps, ObjectiveSense::MinimizeCost);
    const SolveResult r_ipopt_lm = ipopt_lm.solveStep(sparse_m, b0);

    POMDPSolver_IPOPT ipopt_ex(1, eps, ObjectiveSense::MinimizeCost);
    ipopt_ex.setUseExactHessian(true);
    const SolveResult r_ipopt_ex = ipopt_ex.solveStep(sparse_m, b0);

    for (const auto& [name, r] : std::vector<std::pair<std::string, SolveResult>>{
             {"NLOPT-Dense", r_nlopt_d},
             {"NLOPT-Sparse", r_nlopt_s},
             {"IPOPT-LM", r_ipopt_lm},
             {"IPOPT-Exact", r_ipopt_ex}}) {
        expect(r.isUsable(), "Test3 " + name + " usable");
        expectNear(r.objective_value, oracle.best_objective, 1e-4, "Test3 " + name + " obj");
        expectNear(r.violation_probability, eps, 1e-5, "Test3 " + name + " vio==eps");
        expectNear(r.gamma[0], 0.25, 1e-4, "Test3 " + name + " gamma[0]");
        expectNear(r.gamma[1], 0.75, 1e-4, "Test3 " + name + " gamma[1]");
        expectNear(r.max_simplex_residual, 0.0, 1e-6, "Test3 " + name + " simplex");
    }
}

// ============================================================================
// Test 4: Cumulative Violation Deduplication + Sub-1e-6 Precision + t=0 Semantics
// ============================================================================
void testCumulativeViolationAndSubMicroPrecision() {
    std::cout << "--- Test 4: Cumulative Violation Deduplication & Sub-1e-6 Precision ---" << std::endl;
    // Part A: Multi-step deduplication against brute-force trajectory-tree Oracle.
    // 4 states: s0 (safe), s1 (safe), s2 (VIOLATION, transitions back to s2 or s0!), s3 (VIOLATION)
    {
        RawPOMDP p = makeEmptyRawPOMDP(4, 2, 1, 0.9);
        p.VIO[2] = true;
        p.VIO[3] = true;

        // Transitions with loops into and out of violation states!
        p.T[0][0] = {0.3, 0.4, 0.2, 0.1};
        p.T[0][1] = {0.5, 0.3, 0.15, 0.05};
        p.T[1][0] = {0.2, 0.5, 0.1, 0.2};
        p.T[1][1] = {0.1, 0.6, 0.25, 0.05};
        p.T[2][0] = {0.4, 0.0, 0.4, 0.2}; // leaves V and stays in V!
        p.T[2][1] = {0.2, 0.3, 0.3, 0.2};
        p.T[3][0] = {0.0, 0.5, 0.2, 0.3};
        p.T[3][1] = {0.5, 0.0, 0.0, 0.5};

        for (size_t s = 0; s < 4; ++s) {
            for (size_t a = 0; a < 2; ++a) {
                for (size_t s1 = 0; s1 < 4; ++s1) {
                    p.R[s][a][s1] = static_cast<double>(s + 1) * 1.5 - static_cast<double>(a) * 0.7 + 0.3 * static_cast<double>(s1);
                }
            }
        }

        const std::vector<double> b0_vec = {0.4, 0.3, 0.2, 0.1}; // Includes mass on V at t=0!
        const Belief b0 = toBelief(b0_vec);
        const SparseModel sm = p.toSparseModel();
        const Model dm = p.toDenseModel();

        const int H = 3;
        const std::vector<double> gamma = {0.35, 0.65, 0.8, 0.2, 0.15, 0.85};
        const OracleEval oracle = oracleEvaluatePolicy(p, b0_vec, H, gamma);

        double obj_s = 0.0, vio_s = 0.0, obj_d = 0.0, vio_d = 0.0;
        expect(evaluateObjectiveAndGrad(sm, b0, H, gamma.data(), obj_s, nullptr), "PartA sparse obj ok");
        expect(evaluateViolationAndGrad(sm, b0, H, gamma.data(), vio_s, nullptr), "PartA sparse vio ok");
        expect(evaluateObjectiveAndGrad(dm, b0, H, gamma.data(), obj_d, nullptr), "PartA dense obj ok");
        expect(evaluateViolationAndGrad(dm, b0, H, gamma.data(), vio_d, nullptr), "PartA dense vio ok");

        expectNear(obj_s, oracle.objective, 1e-12, "PartA sparse obj == path-tree oracle");
        expectNear(obj_d, oracle.objective, 1e-12, "PartA dense obj == path-tree oracle");
        expectNear(vio_s, oracle.cumulative_violation, 1e-12, "PartA sparse vio == path-tree oracle");
        expectNear(vio_d, oracle.cumulative_violation, 1e-12, "PartA dense vio == path-tree oracle");
    }

    // Part B: Regression test for old 1e-6 checkDifferentSmall truncation bug!
    // 12 states: s0 (init), s1 (safe), s2..s11 (10 violation states).
    // Action 0 (cheap, cost=0): transitions to each of s2..s11 with prob 5e-7 (total 5e-6!), else s1.
    // Action 1 (cost=10): transitions to s1 with prob 1.0 (total violation 0.0).
    // With epsilon = 2e-6:
    //   True violation of Action 0 is 5e-6 > 2e-6!
    //   Exact LP optimum: gamma[0] = 2e-6 / 5e-6 = 0.4, gamma[1] = 0.6, J* = 6.0!
    //   (Old buggy solver saw vio(a=0)=0.0 and illegally chose gamma=[1, 0]!)
    {
        RawPOMDP p = makeEmptyRawPOMDP(12, 2, 1, 1.0);
        for (size_t s = 2; s < 12; ++s) p.VIO[s] = true;

        p.T[0][0][1] = 1.0 - 10.0 * 5e-7;
        for (size_t s = 2; s < 12; ++s) {
            p.T[0][0][s] = 5e-7;
        }
        p.T[0][1][1] = 1.0;
        p.R[0][1][1] = 10.0;
        for (size_t s = 1; s < 12; ++s) {
            p.T[s][0][s] = 1.0;
            p.T[s][1][s] = 1.0;
        }

        const std::vector<double> b0_vec = {1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
        const Belief b0 = toBelief(b0_vec);
        const SparseModel m = p.toSparseModel();

        const double gamma_a0[2] = {1.0, 0.0};
        double vio_a0 = 0.0;
        expect(evaluateViolationAndGrad(m, b0, 1, gamma_a0, vio_a0, nullptr), "PartB eval vio ok");
        expectNear(vio_a0, 5e-6, 1e-12, "PartB exact sub-1e-6 cumulative violation == 5e-6");

        const double eps = 2e-6;
        POMDPSolver_NLOPT nlopt_s(1, eps, ObjectiveSense::MinimizeCost);
        nlopt_s.setFeasibilityTolerance(1e-7);
        nlopt_s.setFtolAbs(1e-10);
        const SolveResult rn = nlopt_s.solveStep(m, b0);

        POMDPSolver_IPOPT ipopt_s(1, eps, ObjectiveSense::MinimizeCost);
        ipopt_s.setTolerance(1e-9);
        ipopt_s.setFeasibilityTolerance(1e-7);
        const SolveResult ri = ipopt_s.solveStep(m, b0);

        expect(rn.isUsable(), "PartB NLOPT usable");
        expect(ri.isUsable(), "PartB IPOPT usable");
        expectNear(rn.violation_probability, eps, 2e-7, "PartB NLOPT respects 2e-6 cap");
        expectNear(ri.violation_probability, eps, 2e-7, "PartB IPOPT respects 2e-6 cap");
        expectNear(rn.gamma[0], 0.4, 2e-2, "PartB NLOPT gamma[0] near 0.4");
        expectNear(ri.gamma[0], 0.4, 1e-3, "PartB IPOPT gamma[0] near 0.4");
    }
}

} // namespace

int main() {
    testObjectiveDirectionBothSenses();
    testMultiStepHorizonMismatchAndDiscount();
    testActiveChanceConstraintMixedOptimal();
    testCumulativeViolationAndSubMicroPrecision();

    if (g_failures == 0) {
        std::cout << "[PASS] test_m0_oracle_and_objective: ALL CHECKS PASSED" << std::endl;
        return 0;
    }
    std::cerr << "[FAIL] test_m0_oracle_and_objective: " << g_failures << " failures" << std::endl;
    return 1;
}
