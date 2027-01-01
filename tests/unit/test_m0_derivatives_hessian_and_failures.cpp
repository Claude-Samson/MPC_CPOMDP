#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

#include "CPOMDPObjective.hpp"
#include "Model.hpp"
#include "POMDP_NLP.hpp"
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

SparseModel buildGeneralTestModel(size_t S, size_t A, double discount) {
    std::vector<std::vector<std::vector<double>>> T(S, std::vector<std::vector<double>>(A, std::vector<double>(S, 0.0)));
    std::vector<std::vector<std::vector<double>>> R(S, std::vector<std::vector<double>>(A, std::vector<double>(S, 0.0)));
    std::vector<std::vector<std::vector<double>>> OM(S, std::vector<std::vector<double>>(A, std::vector<double>(1, 1.0)));

    for (size_t s = 0; s < S; ++s) {
        for (size_t a = 0; a < A; ++a) {
            double row_sum = 0.0;
            for (size_t s1 = 0; s1 < S; ++s1) {
                const double w = 1.0 + static_cast<double>((s * 7 + a * 5 + s1 * 3) % 11);
                T[s][a][s1] = w;
                row_sum += w;
                R[s][a][s1] = std::sin(static_cast<double>(s + 1) * 0.7 + static_cast<double>(a + 1) * 1.1 + static_cast<double>(s1) * 0.3) * 5.0;
            }
            for (size_t s1 = 0; s1 < S; ++s1) {
                T[s][a][s1] /= row_sum;
            }
        }
    }

    std::vector<bool> ter(S, false);
    std::vector<bool> vio(S, false);
    if (S >= 2) vio[S - 1] = true;
    if (S >= 4) vio[S - 2] = true;

    return SparseModel(S, A, 1, T, R, OM, ter, vio, discount);
}

// ============================================================================
// Test 1: Analytical Gradients vs Central Finite Differences
// ============================================================================
void testAnalyticalGradientsAgainstFiniteDiff() {
    std::cout << "--- Test 1: Analytical Gradients vs Central Finite Differences ---" << std::endl;
    const double h_fd = 1e-7;

    for (const auto& [H, A] : std::vector<std::pair<int, size_t>>{{1, 2}, {2, 3}, {3, 2}, {4, 3}}) {
        const SparseModel m = buildGeneralTestModel(5, A, 0.85);
        Belief b0(5);
        b0 << 0.25, 0.35, 0.20, 0.15, 0.05;

        const size_t n = static_cast<size_t>(H) * A;
        std::vector<double> x(n, 0.0);
        for (int t = 0; t < H; ++t) {
            double s = 0.0;
            for (size_t a = 0; a < A; ++a) {
                x[static_cast<size_t>(t) * A + a] = 0.15 + 0.1 * static_cast<double>((t + a) % 5);
                s += x[static_cast<size_t>(t) * A + a];
            }
            for (size_t a = 0; a < A; ++a) x[static_cast<size_t>(t) * A + a] /= s;
        }

        double obj = 0.0, vio = 0.0;
        std::vector<double> grad_obj(n, 0.0), grad_vio(n, 0.0);
        expect(evaluateObjectiveAndGrad(m, b0, H, x.data(), obj, grad_obj.data()), "eval obj+grad");
        expect(evaluateViolationAndGrad(m, b0, H, x.data(), vio, grad_vio.data()), "eval vio+grad");

        std::vector<double> xp = x, xm = x;
        for (size_t i = 0; i < n; ++i) {
            xp[i] = x[i] + h_fd;
            xm[i] = x[i] - h_fd;
            double fp = 0.0, fm = 0.0, vp = 0.0, vm = 0.0;
            evaluateObjectiveAndGrad(m, b0, H, xp.data(), fp, nullptr);
            evaluateObjectiveAndGrad(m, b0, H, xm.data(), fm, nullptr);
            evaluateViolationAndGrad(m, b0, H, xp.data(), vp, nullptr);
            evaluateViolationAndGrad(m, b0, H, xm.data(), vm, nullptr);

            const double fd_obj = (fp - fm) / (2.0 * h_fd);
            const double fd_vio = (vp - vm) / (2.0 * h_fd);

            expectNear(grad_obj[i], fd_obj, 1e-7,
                       "dJ/dx[" + std::to_string(i) + "] H=" + std::to_string(H) + " A=" + std::to_string(A));
            expectNear(grad_vio[i], fd_vio, 1e-7,
                       "dV/dx[" + std::to_string(i) + "] H=" + std::to_string(H) + " A=" + std::to_string(A));

            xp[i] = x[i];
            xm[i] = x[i];
        }
    }
}

// ============================================================================
// Test 2: POMDP_NLP Exact Hessian & Limited-Memory Contract (General Dimensions!)
// ============================================================================
void testHessianCallbacksAndDimensions() {
    std::cout << "--- Test 2: POMDP_NLP Hessian Callback (General Dimensions & Limited-Memory) ---" << std::endl;
    const double h_fd = 1e-6;

    for (const auto& [H, A] : std::vector<std::pair<int, size_t>>{{1, 2}, {2, 3}, {3, 2}, {3, 4}}) {
        const SparseModel m = buildGeneralTestModel(5, A, 0.9);
        Belief b0(5);
        b0 << 0.3, 0.25, 0.2, 0.15, 0.1;

        const Index expected_n = static_cast<Index>(static_cast<size_t>(H) * A);
        const Index expected_m = static_cast<Index>(1 + H);

        // A) Limited-memory mode: nnz_h_lag == 0, eval_h returns false cleanly (NO assert(n==4) crash!)
        {
            POMDP_NLP nlp_lm(m, b0, H, 0.2, ObjectiveSense::MinimizeCost, false);
            Index n = 0, mc = 0, nnz_jac = 0, nnz_h = -1;
            TNLP::IndexStyleEnum style;
            expect(nlp_lm.get_nlp_info(n, mc, nnz_jac, nnz_h, style), "LM get_nlp_info");
            expect(n == expected_n && mc == expected_m, "LM dims match");
            expect(nnz_jac == 2 * expected_n, "LM nnz_jac == 2n");
            expect(nnz_h == 0, "LM nnz_h_lag == 0");

            std::vector<Number> x(static_cast<size_t>(n), 1.0 / static_cast<double>(A));
            std::vector<Number> lam(static_cast<size_t>(mc), 1.0);
            expect(!nlp_lm.eval_h(n, x.data(), true, 1.0, mc, lam.data(), true, 0, nullptr, nullptr, nullptr),
                   "LM eval_h returns false cleanly without asserting");
        }

        // B) Exact Hessian mode: verify structure + values against FD of Lagrangian gradient!
        for (ObjectiveSense sense : {ObjectiveSense::MinimizeCost, ObjectiveSense::MaximizeReward}) {
            POMDP_NLP nlp_ex(m, b0, H, 0.2, sense, true);
            Index n = 0, mc = 0, nnz_jac = 0, nnz_h = -1;
            TNLP::IndexStyleEnum style;
            expect(nlp_ex.get_nlp_info(n, mc, nnz_jac, nnz_h, style), "Exact get_nlp_info");
            expect(nnz_h == static_cast<Index>(exactHessianNNZ(H, A)), "Exact nnz_h matches formula");

            std::vector<Index> iRow(static_cast<size_t>(nnz_h), -1);
            std::vector<Index> jCol(static_cast<size_t>(nnz_h), -1);
            expect(nlp_ex.eval_h(n, nullptr, false, 1.0, mc, nullptr, false, nnz_h,
                                 iRow.data(), jCol.data(), nullptr),
                   "Exact eval_h structure");

            // All entries must be strictly lower-triangular (row > col) and in-bounds
            for (Index k = 0; k < nnz_h; ++k) {
                expect(iRow[static_cast<size_t>(k)] > jCol[static_cast<size_t>(k)] &&
                       iRow[static_cast<size_t>(k)] < n && jCol[static_cast<size_t>(k)] >= 0,
                       "Exact Hessian entry strictly lower triangular & in-bounds");
            }

            std::vector<Number> x(static_cast<size_t>(n), 0.0);
            for (Index i = 0; i < n; ++i) {
                x[static_cast<size_t>(i)] = 0.2 + 0.07 * static_cast<double>((i * 3) % 7);
            }
            const Number obj_factor = 1.3;
            std::vector<Number> lam(static_cast<size_t>(mc), 0.5);
            lam[0] = 2.7;

            std::vector<Number> h_vals(static_cast<size_t>(nnz_h), 0.0);
            expect(nlp_ex.eval_h(n, x.data(), true, obj_factor, mc, lam.data(), true, nnz_h,
                                 nullptr, nullptr, h_vals.data()),
                   "Exact eval_h values");

            // Build dense symmetric Hessian from returned sparse entries
            std::vector<std::vector<double>> H_mat(static_cast<size_t>(n), std::vector<double>(static_cast<size_t>(n), 0.0));
            for (Index k = 0; k < nnz_h; ++k) {
                const size_t r = static_cast<size_t>(iRow[static_cast<size_t>(k)]);
                const size_t c = static_cast<size_t>(jCol[static_cast<size_t>(k)]);
                H_mat[r][c] += h_vals[static_cast<size_t>(k)];
                H_mat[c][r] += h_vals[static_cast<size_t>(k)];
            }

            // Compute Lagrangian gradient helper: grad_L(y) = obj_factor * grad_f(y) + lam[0] * grad_g0(y) + sum_{t} lam[1+t] * e_t
            auto gradL = [&](const std::vector<Number>& y) {
                std::vector<Number> gf(static_cast<size_t>(n), 0.0);
                std::vector<Number> jac(static_cast<size_t>(nnz_jac), 0.0);
                nlp_ex.eval_grad_f(n, y.data(), true, gf.data());
                nlp_ex.eval_jac_g(n, y.data(), true, mc, nnz_jac, nullptr, nullptr, jac.data());
                std::vector<double> gL(static_cast<size_t>(n), 0.0);
                for (Index i = 0; i < n; ++i) {
                    const size_t t = static_cast<size_t>(i) / A;
                    gL[static_cast<size_t>(i)] =
                        obj_factor * gf[static_cast<size_t>(i)] +
                        lam[0] * jac[static_cast<size_t>(i)] +
                        lam[1 + t];
                }
                return gL;
            };

            std::vector<Number> xp = x, xm = x;
            for (Index j = 0; j < n; ++j) {
                xp[static_cast<size_t>(j)] = x[static_cast<size_t>(j)] + h_fd;
                xm[static_cast<size_t>(j)] = x[static_cast<size_t>(j)] - h_fd;
                const auto gp = gradL(xp);
                const auto gm = gradL(xm);
                for (Index i = 0; i < n; ++i) {
                    const double fd_hij = (gp[static_cast<size_t>(i)] - gm[static_cast<size_t>(i)]) / (2.0 * h_fd);
                    expectNear(H_mat[static_cast<size_t>(i)][static_cast<size_t>(j)], fd_hij, 1e-6,
                               "Hessian(" + std::to_string(i) + "," + std::to_string(j) + ") H=" +
                               std::to_string(H) + " A=" + std::to_string(A));
                }
                xp[static_cast<size_t>(j)] = x[static_cast<size_t>(j)];
                xm[static_cast<size_t>(j)] = x[static_cast<size_t>(j)];
            }
        }
    }
}

// ============================================================================
// Test 3: Failure Handling (Infeasible, InvalidInput, Iteration Limit, Bad Linear Solver, SparseBelief)
// ============================================================================
void testSolverFailureHandling() {
    std::cout << "--- Test 3: Solver Failure Handling & Status Classification ---" << std::endl;
    // Build a strictly infeasible problem: from s0, BOTH actions enter violation s1 with prob 0.8, eps = 0.05!
    std::vector<std::vector<std::vector<double>>> T(2, std::vector<std::vector<double>>(2, std::vector<double>(2, 0.0)));
    T[0][0] = {0.2, 0.8};
    T[0][1] = {0.2, 0.8};
    T[1][0] = {0.0, 1.0};
    T[1][1] = {0.0, 1.0};
    std::vector<std::vector<std::vector<double>>> R(2, std::vector<std::vector<double>>(2, std::vector<double>(2, 0.0)));
    R[0][0][1] = 1.0; R[0][1][1] = 2.0;
    std::vector<std::vector<std::vector<double>>> OM(2, std::vector<std::vector<double>>(2, std::vector<double>(1, 1.0)));
    std::vector<bool> ter = {false, true};
    std::vector<bool> vio = {false, true};

    const SparseModel infeas_m(2, 2, 1, T, R, OM, ter, vio, 1.0);
    Belief b0(2);
    b0 << 1.0, 0.0;

    // 3.1 Strictly infeasible -> MUST return Infeasible, feasible=false, empty gamma!
    {
        POMDPSolver_NLOPT nlopt_s(2, 0.05);
        const SolveResult rn = nlopt_s.solveStep(infeas_m, b0);
        expect(rn.status == SolverStatus::Infeasible, "Infeasible NLOPT status==Infeasible");
        expect(!rn.feasible && !rn.isUsable() && rn.gamma.empty(), "Infeasible NLOPT empty gamma");

        POMDPSolver_IPOPT ipopt_s(2, 0.05);
        const SolveResult ri = ipopt_s.solveStep(infeas_m, b0);
        expect(ri.status == SolverStatus::Infeasible, "Infeasible IPOPT status==Infeasible");
        expect(!ri.feasible && !ri.isUsable() && ri.gamma.empty(), "Infeasible IPOPT empty gamma");
    }

    // 3.2 Invalid belief inputs (NaN, negative, unnormalized, wrong size) -> InvalidInput!
    {
        POMDPSolver_NLOPT nlopt_s(1, 0.5);
        POMDPSolver_IPOPT ipopt_s(1, 0.5);

        Belief nan_b(2); nan_b << std::numeric_limits<double>::quiet_NaN(), 1.0;
        Belief neg_b(2); neg_b << -0.5, 1.5;
        Belief bad_sum(2); bad_sum << 0.2, 0.2;
        Belief wrong_sz(3); wrong_sz << 1.0, 0.0, 0.0;

        for (const Belief& bad : {nan_b, neg_b, bad_sum, wrong_sz}) {
            const SolveResult rn = nlopt_s.solveStep(infeas_m, bad);
            const SolveResult ri = ipopt_s.solveStep(infeas_m, bad);
            expect(rn.status == SolverStatus::InvalidInput && rn.gamma.empty(), "NLOPT InvalidInput");
            expect(ri.status == SolverStatus::InvalidInput && ri.gamma.empty(), "IPOPT InvalidInput");
        }
    }

    // 3.3 Non-converged (max_iter = 0 on feasible problem) -> NOT reported as Success!
    {
        const SparseModel m = buildGeneralTestModel(5, 3, 1.0);
        Belief b(5);
        b << 0.5, 0.5, 0.0, 0.0, 0.0;

        POMDPSolver_IPOPT ipopt_s(3, 1.0);
        ipopt_s.setMaxIterations(0);
        const SolveResult ri = ipopt_s.solveStep(m, b);
        expect(ri.status == SolverStatus::FeasibleNotConverged || ri.status == SolverStatus::Infeasible,
               "IPOPT max_iter=0 must not report Success");
        expect(!ri.converged, "IPOPT max_iter=0 converged==false");

        POMDPSolver_NLOPT nlopt_s(3, 1.0);
        nlopt_s.setMaxEvaluations(1);
        const SolveResult rn = nlopt_s.solveStep(m, b);
        expect(rn.status == SolverStatus::FeasibleNotConverged || rn.status == SolverStatus::Infeasible,
               "NLOPT max_eval=1 must not report Success");
        expect(!rn.converged, "NLOPT max_eval=1 converged==false");
    }

    // 3.4 Invalid / unavailable IPOPT linear solver -> Failed (NOT silent success!), operator() halts cleanly!
    {
        const SparseModel m = buildGeneralTestModel(3, 2, 1.0);
        Belief b(3);
        b << 1.0, 0.0, 0.0;
        for (const std::string& ls_name : {"nonexistent_solver_xyz", "ma27"}) {
            POMDPSolver_IPOPT bad_ls(2, 1.0);
            bad_ls.setLinearSolver(ls_name);
            const SolveResult r = bad_ls.solveStep(m, b);
            expect(r.status == SolverStatus::Failed && !r.isUsable() && r.gamma.empty(),
                   "IPOPT linear solver '" + ls_name + "' returns Failed with empty gamma");

            Belief b_ep = b;
            bad_ls(m, 0, b_ep);
            expect(!bad_ls.getLastEpisodeSucceeded(),
                   "IPOPT episode reports failure for linear solver '" + ls_name + "'");
        }
    }

    // 3.5 Dense Belief vs SparseBelief consistency in SolverNLOPT
    {
        const SparseModel m = buildGeneralTestModel(5, 3, 0.9);
        Belief b_dense(5);
        b_dense << 0.4, 0.0, 0.6, 0.0, 0.0;
        SparseBelief b_sparse(5);
        b_sparse.insert(0) = 0.4;
        b_sparse.insert(2) = 0.6;

        POMDPSolver_NLOPT nlopt_s(2, 0.8);
        const SolveResult rd = nlopt_s.solveStep(m, b_dense);
        const SolveResult rs = nlopt_s.solveStep(m, b_sparse);
        expect(rd.isUsable() && rs.isUsable(), "Dense & SparseBelief NLOPT usable");
        expectNear(rd.objective_value, rs.objective_value, 1e-8, "Dense vs SparseBelief obj match");
        expectNear(rd.violation_probability, rs.violation_probability, 1e-8, "Dense vs SparseBelief vio match");
    }

    // 3.6 Check getEpsilon() accessor works on both solvers (previously undefined symbol!)
    {
        POMDPSolver_NLOPT nlopt_s(2, 0.123);
        POMDPSolver_IPOPT ipopt_s(2, 0.456);
        expectNear(nlopt_s.getEpsilon(), 0.123, 1e-12, "NLOPT getEpsilon()");
        expectNear(ipopt_s.getEpsilon(), 0.456, 1e-12, "IPOPT getEpsilon()");
    }
}

} // namespace

int main() {
    testAnalyticalGradientsAgainstFiniteDiff();
    testHessianCallbacksAndDimensions();
    testSolverFailureHandling();

    if (g_failures == 0) {
        std::cout << "[PASS] test_m0_derivatives_hessian_and_failures: ALL CHECKS PASSED" << std::endl;
        return 0;
    }
    std::cerr << "[FAIL] test_m0_derivatives_hessian_and_failures: " << g_failures << " failures" << std::endl;
    return 1;
}
