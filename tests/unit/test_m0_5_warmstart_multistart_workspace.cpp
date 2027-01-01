#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

#include "CPOMDPObjective.hpp"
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

SparseModel buildNonConvexCoordinationModel() {
    // 4 states, 2 actions, H=2 non-convex coordination game:
    // From s0:
    //   a=0 -> s1 (cost 0)
    //   a=1 -> s2 (cost 0)
    // At step 2:
    //   s1: a=0 -> cost -10 (global opt via (0,0) = -10!), a=1 -> cost +8
    //   s2: a=0 -> cost +8, a=1 -> cost -6 (local opt via (1,1) = -6!)
    //   s3: absorbing safe
    // Notice at uniform gamma = [0.5, 0.5, 0.5, 0.5]:
    //   E[cost] = 0.25*(-10 + 8 + 8 - 6) = 0, and gradient along (1,1) vs (0,0) is a saddle/non-convex landscape!
    // Multi-start MUST find the global optimum J* = -10 via (0, 0)!
    std::vector<std::vector<std::vector<double>>> T(4, std::vector<std::vector<double>>(2, std::vector<double>(4, 0.0)));
    std::vector<std::vector<std::vector<double>>> R(4, std::vector<std::vector<double>>(2, std::vector<double>(4, 0.0)));
    std::vector<std::vector<std::vector<double>>> OM(4, std::vector<std::vector<double>>(2, std::vector<double>(1, 1.0)));

    T[0][0][1] = 1.0; R[0][0][1] = 0.0;
    T[0][1][2] = 1.0; R[0][1][2] = 0.0;

    T[1][0][3] = 1.0; R[1][0][3] = -10.0;
    T[1][1][3] = 1.0; R[1][1][3] = 8.0;

    T[2][0][3] = 1.0; R[2][0][3] = 8.0;
    T[2][1][3] = 1.0; R[2][1][3] = -6.0;

    T[3][0][3] = 1.0; T[3][1][3] = 1.0;

    std::vector<bool> ter = {false, false, false, true};
    std::vector<bool> vio(4, false);
    return SparseModel(4, 2, 1, T, R, OM, ter, vio, 1.0);
}

void testWorkspaceReuseAndModelSwitching() {
    std::cout << "--- Test 1: ObjectiveWorkspace Reuse & Model/Horizon Switching ---" << std::endl;
    const SparseModel m1 = buildNonConvexCoordinationModel();

    // Second model with different shape (3 states, 3 actions) and violation states
    std::vector<std::vector<std::vector<double>>> T(3, std::vector<std::vector<double>>(3, std::vector<double>(3, 0.0)));
    std::vector<std::vector<std::vector<double>>> R(3, std::vector<std::vector<double>>(3, std::vector<double>(3, 0.0)));
    std::vector<std::vector<std::vector<double>>> OM(3, std::vector<std::vector<double>>(3, std::vector<double>(1, 1.0)));
    for (size_t s = 0; s < 3; ++s) {
        for (size_t a = 0; a < 3; ++a) {
            T[s][a][0] = 0.5; T[s][a][1] = 0.3; T[s][a][2] = 0.2;
            R[s][a][0] = static_cast<double>(s + a + 1);
            R[s][a][1] = -static_cast<double>(a + 1);
            R[s][a][2] = 3.0;
        }
    }
    const SparseModel m2(3, 3, 1, T, R, OM, std::vector<bool>(3, false), std::vector<bool>{false, false, true}, 0.85);

    ObjectiveWorkspace ws;

    // Evaluate m1 (H=2, A=2)
    Belief b1(4); b1 << 1.0, 0.0, 0.0, 0.0;
    const std::vector<double> g1 = {0.3, 0.7, 0.6, 0.4};
    double obj_ws = 0.0, obj_ref = 0.0, vio_ws = 0.0, vio_ref = 0.0;
    std::vector<double> grad_ws(4), grad_ref(4), vgrad_ws(4), vgrad_ref(4);
    expect(evaluateObjectiveAndGrad(m1, b1, 2, g1.data(), obj_ws, grad_ws.data(), ws), "ws m1 obj");
    expect(evaluateObjectiveAndGrad(m1, b1, 2, g1.data(), obj_ref, grad_ref.data()), "ref m1 obj");
    expectNear(obj_ws, obj_ref, 1e-14, "ws vs ref m1 obj");
    for (size_t i = 0; i < 4; ++i) expectNear(grad_ws[i], grad_ref[i], 1e-14, "ws vs ref m1 grad");

    // Switch same workspace to m2 (H=3, A=3, discount=0.85, violation state 2)
    Belief b2(3); b2 << 0.4, 0.4, 0.2;
    const std::vector<double> g2 = {0.2, 0.5, 0.3, 0.1, 0.1, 0.8, 0.4, 0.4, 0.2};
    grad_ws.resize(9); grad_ref.resize(9); vgrad_ws.resize(9); vgrad_ref.resize(9);
    expect(evaluateObjectiveAndGrad(m2, b2, 3, g2.data(), obj_ws, grad_ws.data(), ws), "ws m2 obj");
    expect(evaluateObjectiveAndGrad(m2, b2, 3, g2.data(), obj_ref, grad_ref.data()), "ref m2 obj");
    expect(evaluateViolationAndGrad(m2, b2, 3, g2.data(), vio_ws, vgrad_ws.data(), ws), "ws m2 vio");
    expect(evaluateViolationAndGrad(m2, b2, 3, g2.data(), vio_ref, vgrad_ref.data()), "ref m2 vio");
    expectNear(obj_ws, obj_ref, 1e-14, "ws vs ref m2 obj");
    expectNear(vio_ws, vio_ref, 1e-14, "ws vs ref m2 vio");
    for (size_t i = 0; i < 9; ++i) {
        expectNear(grad_ws[i], grad_ref[i], 1e-14, "ws vs ref m2 grad");
        expectNear(vgrad_ws[i], vgrad_ref[i], 1e-14, "ws vs ref m2 vgrad");
    }

    // Exact Hessian with reused workspace
    const size_t nnz = exactHessianNNZ(3, 3);
    std::vector<double> h_ws(nnz), h_ref(nnz);
    expect(evaluateExactLagrangianHessian(m2, b2, 3, ObjectiveSense::MinimizeCost, g2.data(), 1.0, 2.5, h_ws.data(), ws), "ws m2 hess");
    expect(evaluateExactLagrangianHessian(m2, b2, 3, ObjectiveSense::MinimizeCost, g2.data(), 1.0, 2.5, h_ref.data()), "ref m2 hess");
    for (size_t i = 0; i < nnz; ++i) expectNear(h_ws[i], h_ref[i], 1e-14, "ws vs ref m2 hess");
}

void testShiftPolicyAndWarmStart() {
    std::cout << "--- Test 2: Warm-Start Policy Shifting & Solver Warm-Start ---" << std::endl;
    // H=3, A=2
    const std::vector<double> prev = {0.1, 0.9, 0.2, 0.8, 0.7, 0.3};
    const auto shifted_rep = shiftPolicyForWarmStart(prev, 3, 2, true);
    expect(shifted_rep.size() == 6, "shifted_rep size == 6");
    expectNear(shifted_rep[0], 0.2, 1e-12, "shift[0]=prev[2]");
    expectNear(shifted_rep[1], 0.8, 1e-12, "shift[1]=prev[3]");
    expectNear(shifted_rep[2], 0.7, 1e-12, "shift[2]=prev[4]");
    expectNear(shifted_rep[3], 0.3, 1e-12, "shift[3]=prev[5]");
    expectNear(shifted_rep[4], 0.7, 1e-12, "shift[4]=repeat last");
    expectNear(shifted_rep[5], 0.3, 1e-12, "shift[5]=repeat last");

    const auto shifted_uni = shiftPolicyForWarmStart(prev, 3, 2, false);
    expect(shifted_uni.size() == 6, "shifted_uni size == 6");
    expectNear(shifted_uni[4], 0.5, 1e-12, "shift_uni last step uniform");
    expectNear(shifted_uni[5], 0.5, 1e-12, "shift_uni last step uniform");

    // Invalid inputs return empty
    expect(shiftPolicyForWarmStart({0.5, 0.5}, 3, 2).empty(), "wrong size returns empty");
    expect(shiftPolicyForWarmStart({std::numeric_limits<double>::quiet_NaN(), 0.5}, 1, 2).empty(), "NaN returns empty");

    // Warm start on coordination model from near-global-optimum [0.95, 0.05, 0.95, 0.05]
    const SparseModel m = buildNonConvexCoordinationModel();
    Belief b0(4); b0 << 1.0, 0.0, 0.0, 0.0;
    const std::vector<double> near_opt = {0.95, 0.05, 0.95, 0.05};

    POMDPSolver_NLOPT nlopt_s(2, 0.05, ObjectiveSense::MinimizeCost);
    const SolveResult rn_warm = nlopt_s.solveStep(m, b0, near_opt);
    expect(rn_warm.isUsable() && rn_warm.status == SolverStatus::Success, "NLOPT warm start success");
    expectNear(rn_warm.objective_value, -10.0, 1e-5, "NLOPT warm start reaches global opt -10");

    POMDPSolver_IPOPT ipopt_s(2, 0.05, ObjectiveSense::MinimizeCost);
    ipopt_s.setUseExactHessian(true);
    const SolveResult ri_warm = ipopt_s.solveStep(m, b0, near_opt);
    expect(ri_warm.isUsable() && ri_warm.status == SolverStatus::Success, "IPOPT warm start success");
    expectNear(ri_warm.objective_value, -10.0, 1e-5, "IPOPT warm start reaches global opt -10");
}

void testDeterministicMultiStart() {
    std::cout << "--- Test 3: Deterministic Multi-Start Escapes Non-Convex Local Minimum ---" << std::endl;
    const SparseModel m = buildNonConvexCoordinationModel();
    Belief b0(4); b0 << 1.0, 0.0, 0.0, 0.0;
    // Deliberately pass a bad warm start trapped in the suboptimal local basin (1, 1) -> cost -6!
    const std::vector<double> bad_local_warm = {0.02, 0.98, 0.02, 0.98};

    POMDPSolver_NLOPT nlopt_s(2, 0.05, ObjectiveSense::MinimizeCost);
    const SolveResult rn_single_bad = nlopt_s.solveStep(m, b0, bad_local_warm);
    expect(rn_single_bad.isUsable(), "NLOPT single bad start feasible");
    expectNear(rn_single_bad.objective_value, -6.0, 1e-4, "NLOPT trapped at local min -6 from bad warm start");

    const SolveResult rn_ms1 = nlopt_s.solveStepMultiStart(m, b0, bad_local_warm, 4);
    const SolveResult rn_ms2 = nlopt_s.solveStepMultiStart(m, b0, bad_local_warm, 4);
    expect(rn_ms1.isUsable() && rn_ms1.status == SolverStatus::Success, "NLOPT multi-start success");
    expect(rn_ms1.starts_evaluated >= 2, "NLOPT multi-start ran multiple seeds");
    expectNear(rn_ms1.objective_value, -10.0, 1e-4, "NLOPT multi-start escapes local min to global opt -10");
    // Bit-for-bit deterministic repeatability
    expectNear(rn_ms1.objective_value, rn_ms2.objective_value, 1e-14, "NLOPT multi-start deterministic obj");
    for (size_t i = 0; i < rn_ms1.gamma.size(); ++i) {
        expectNear(rn_ms1.gamma[i], rn_ms2.gamma[i], 1e-14, "NLOPT multi-start deterministic gamma");
    }

    POMDPSolver_IPOPT ipopt_s(2, 0.05, ObjectiveSense::MinimizeCost);
    ipopt_s.setUseExactHessian(true);
    const SolveResult ri_ms1 = ipopt_s.solveStepMultiStart(m, b0, bad_local_warm, 4);
    const SolveResult ri_ms2 = ipopt_s.solveStepMultiStart(m, b0, bad_local_warm, 4);
    expect(ri_ms1.isUsable() && ri_ms1.status == SolverStatus::Success, "IPOPT multi-start success");
    expectNear(ri_ms1.objective_value, -10.0, 1e-4, "IPOPT multi-start escapes local min to global opt -10");
    expectNear(ri_ms1.objective_value, ri_ms2.objective_value, 1e-12, "IPOPT multi-start deterministic obj");

    // Infeasible model under multi-start MUST still cleanly return Infeasible with empty gamma
    std::vector<std::vector<std::vector<double>>> Ti(2, std::vector<std::vector<double>>(2, std::vector<double>(2, 0.0)));
    Ti[0][0] = {0.1, 0.9}; Ti[0][1] = {0.1, 0.9}; Ti[1][0] = {0.0, 1.0}; Ti[1][1] = {0.0, 1.0};
    std::vector<std::vector<std::vector<double>>> Ri(2, std::vector<std::vector<double>>(2, std::vector<double>(2, 0.0)));
    std::vector<std::vector<std::vector<double>>> OMi(2, std::vector<std::vector<double>>(2, std::vector<double>(1, 1.0)));
    const SparseModel infeas_m(2, 2, 1, Ti, Ri, OMi, std::vector<bool>{false, true}, std::vector<bool>{false, true}, 1.0);
    Belief bi(2); bi << 1.0, 0.0;
    const SolveResult rn_inf = nlopt_s.solveStepMultiStart(infeas_m, bi, {}, 3);
    const SolveResult ri_inf = ipopt_s.solveStepMultiStart(infeas_m, bi, {}, 3);
    expect(rn_inf.status == SolverStatus::Infeasible && rn_inf.gamma.empty(), "NLOPT multi-start infeasible clean");
    expect(ri_inf.status == SolverStatus::Infeasible && ri_inf.gamma.empty(), "IPOPT multi-start infeasible clean");
}

} // namespace

int main() {
    testWorkspaceReuseAndModelSwitching();
    testShiftPolicyAndWarmStart();
    testDeterministicMultiStart();

    if (g_failures == 0) {
        std::cout << "[PASS] test_m0_5_warmstart_multistart_workspace: ALL CHECKS PASSED" << std::endl;
        return 0;
    }
    std::cerr << "[FAIL] test_m0_5_warmstart_multistart_workspace: " << g_failures << " failures" << std::endl;
    return 1;
}
