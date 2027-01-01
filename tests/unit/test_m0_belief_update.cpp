#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "Model.hpp"
#include "SparseModel.hpp"
#include "utilities/Utils.hpp"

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

void buildTestModels(Model& dense_out, SparseModel& sparse_out) {
    // 3 states, 2 actions, 3 observations
    // Action 0 transition matrix T[s][0][s1]:
    //   s0 -> [0.7, 0.2, 0.1]
    //   s1 -> [0.1, 0.6, 0.3]
    //   s2 -> [0.0, 0.5, 0.5]
    // Observation matrix OM[s1][0][o]:
    //   s0 -> [0.8, 0.2, 0.0]
    //   s1 -> [0.3, 0.7, 0.0]
    //   s2 -> [0.1, 0.9, 0.0]
    // Note: observation o=2 has ZERO likelihood from EVERY state under action 0!
    std::vector<std::vector<std::vector<double>>> T(3, std::vector<std::vector<double>>(2, std::vector<double>(3, 0.0)));
    T[0][0] = {0.7, 0.2, 0.1};
    T[1][0] = {0.1, 0.6, 0.3};
    T[2][0] = {0.0, 0.5, 0.5};
    T[0][1] = {1.0, 0.0, 0.0};
    T[1][1] = {0.0, 1.0, 0.0};
    T[2][1] = {0.0, 0.0, 1.0};

    std::vector<std::vector<std::vector<double>>> R(3, std::vector<std::vector<double>>(2, std::vector<double>(3, 0.0)));

    std::vector<std::vector<std::vector<double>>> OM(3, std::vector<std::vector<double>>(2, std::vector<double>(3, 0.0)));
    OM[0][0] = {0.8, 0.2, 0.0};
    OM[1][0] = {0.3, 0.7, 0.0};
    OM[2][0] = {0.1, 0.9, 0.0};
    OM[0][1] = {0.5, 0.5, 0.0};
    OM[1][1] = {0.5, 0.5, 0.0};
    OM[2][1] = {0.0, 0.0, 1.0};

    std::vector<bool> ter(3, false);
    std::vector<bool> vio(3, false);

    dense_out = Model(3, 2, 3, T, R, OM, ter, vio, 1.0);
    sparse_out = SparseModel(3, 2, 3, T, R, OM, ter, vio, 1.0);
}

void testAnalyticalBayesianUpdate() {
    std::cout << "--- Test 1: Hand-Calculated Bayesian Belief Update ---" << std::endl;
    Model dm(3, 2, 3);
    SparseModel sm(3, 2, 3);
    buildTestModels(dm, sm);

    // Prior: b0 = [0.4, 0.5, 0.1]
    // Predicted belief under a=0:
    //   b^-(0) = 0.4*0.7 + 0.5*0.1 + 0.1*0.0 = 0.28 + 0.05 = 0.33
    //   b^-(1) = 0.4*0.2 + 0.5*0.6 + 0.1*0.5 = 0.08 + 0.30 + 0.05 = 0.43
    //   b^-(2) = 0.4*0.1 + 0.5*0.3 + 0.1*0.5 = 0.04 + 0.15 + 0.05 = 0.24
    // Check: 0.33 + 0.43 + 0.24 = 1.00.
    // Multiply by P(o=0 | s1, a=0) = [0.8, 0.3, 0.1]:
    //   u(0) = 0.33 * 0.8 = 0.264
    //   u(1) = 0.43 * 0.3 = 0.129
    //   u(2) = 0.24 * 0.1 = 0.024
    //   Z    = 0.264 + 0.129 + 0.024 = 0.417
    // Posterior:
    //   b1(0) = 0.264 / 0.417
    //   b1(1) = 0.129 / 0.417
    //   b1(2) = 0.024 / 0.417
    const double exp0 = 0.264 / 0.417;
    const double exp1 = 0.129 / 0.417;
    const double exp2 = 0.024 / 0.417;

    Belief b0(3);
    b0 << 0.4, 0.5, 0.1;

    SparseBelief sb0(3);
    sb0.insert(0) = 0.4;
    sb0.insert(1) = 0.5;
    sb0.insert(2) = 0.1;

    // 1) Dense Model + Dense Belief
    Belief bd_out(3);
    expect(tryUpdateBelief(dm, b0, 0, 0, &bd_out) == BeliefUpdateStatus::Success, "Dense tryUpdateBelief ok");
    expectNear(bd_out(0), exp0, 1e-12, "Dense b1(0)");
    expectNear(bd_out(1), exp1, 1e-12, "Dense b1(1)");
    expectNear(bd_out(2), exp2, 1e-12, "Dense b1(2)");
    expectNear(bd_out.sum(), 1.0, 1e-12, "Dense sum == 1");

    // 2) Sparse Model + Dense Belief
    Belief bs_out(3);
    expect(tryUpdateBelief(sm, b0, 0, 0, &bs_out) == BeliefUpdateStatus::Success, "Sparse+Dense tryUpdateBelief ok");
    expectNear(bs_out(0), exp0, 1e-12, "Sparse+Dense b1(0)");
    expectNear(bs_out(1), exp1, 1e-12, "Sparse+Dense b1(1)");
    expectNear(bs_out(2), exp2, 1e-12, "Sparse+Dense b1(2)");
    expectNear(bs_out.sum(), 1.0, 1e-12, "Sparse+Dense sum == 1");

    // 3) Sparse Model + Sparse Belief
    SparseBelief sbs_out(3);
    expect(tryUpdateBelief(sm, sb0, 0, 0, &sbs_out) == BeliefUpdateStatus::Success, "Sparse+Sparse tryUpdateBelief ok");
    expectNear(sbs_out.coeff(0), exp0, 1e-12, "Sparse+Sparse b1(0)");
    expectNear(sbs_out.coeff(1), exp1, 1e-12, "Sparse+Sparse b1(1)");
    expectNear(sbs_out.coeff(2), exp2, 1e-12, "Sparse+Sparse b1(2)");
    expectNear(sbs_out.sum(), 1.0, 1e-12, "Sparse+Sparse sum == 1");

    // 4) Aliasing safety (in-place update &b_alias == &b_alias)
    Belief b_alias = b0;
    expect(tryUpdateBelief(sm, b_alias, 0, 0, &b_alias) == BeliefUpdateStatus::Success, "In-place alias update ok");
    expectNear(b_alias(0), exp0, 1e-12, "Alias b1(0)");
    expectNear(b_alias(1), exp1, 1e-12, "Alias b1(1)");
    expectNear(b_alias(2), exp2, 1e-12, "Alias b1(2)");
}

void testZeroLikelihoodAndInvalidInputs() {
    std::cout << "--- Test 2: Zero-Likelihood & Invalid Input Handling ---" << std::endl;
    Model dm(3, 2, 3);
    SparseModel sm(3, 2, 3);
    buildTestModels(dm, sm);

    Belief b0(3);
    b0 << 0.4, 0.5, 0.1;

    // Zero-likelihood observation o=2 under a=0
    Belief out = b0;
    const BeliefUpdateStatus st_dense = tryUpdateBelief(dm, b0, 0, 2, &out);
    expect(st_dense == BeliefUpdateStatus::ZeroLikelihood, "Dense zero-likelihood status");
    // Output must remain untouched (no NaN pollution!)
    expectNear(out(0), 0.4, 1e-12, "Dense output preserved on ZeroLikelihood");
    expectNear(out(1), 0.5, 1e-12, "Dense output preserved on ZeroLikelihood");
    expectNear(out(2), 0.1, 1e-12, "Dense output preserved on ZeroLikelihood");

    const BeliefUpdateStatus st_sparse = tryUpdateBelief(sm, b0, 0, 2, &out);
    expect(st_sparse == BeliefUpdateStatus::ZeroLikelihood, "Sparse zero-likelihood status");

    SparseBelief sb0(3);
    sb0.insert(0) = 0.4;
    sb0.insert(1) = 0.5;
    sb0.insert(2) = 0.1;
    SparseBelief sb_out = sb0;
    expect(tryUpdateBelief(sm, sb0, 0, 2, &sb_out) == BeliefUpdateStatus::ZeroLikelihood,
           "SparseBelief zero-likelihood status");
    expectNear(sb_out.coeff(0), 0.4, 1e-12, "SparseBelief output preserved on ZeroLikelihood");

    // Legacy updateBelief MUST throw std::runtime_error on zero-likelihood (never NaN!)
    bool threw_zero = false;
    try {
        (void)updateBelief(sm, b0, 0, 2);
    } catch (const std::runtime_error&) {
        threw_zero = true;
    }
    expect(threw_zero, "updateBelief throws std::runtime_error on zero-likelihood");

    // Null output pointer
    expect(tryUpdateBelief(sm, b0, 0, 0, static_cast<Belief*>(nullptr)) == BeliefUpdateStatus::NullOutput,
           "Null output pointer returns NullOutput");

    // Out-of-range action / observation
    expect(tryUpdateBelief(sm, b0, 5, 0, &out) == BeliefUpdateStatus::InvalidInput, "Bad action -> InvalidInput");
    expect(tryUpdateBelief(sm, b0, 0, 5, &out) == BeliefUpdateStatus::InvalidInput, "Bad obs -> InvalidInput");

    // Wrong belief size
    Belief bad_size(2);
    bad_size << 0.5, 0.5;
    expect(tryUpdateBelief(sm, bad_size, 0, 0, &out) == BeliefUpdateStatus::InvalidInput, "Wrong size -> InvalidInput");

    // Negative belief entry
    Belief neg_b(3);
    neg_b << -0.1, 0.6, 0.5;
    expect(tryUpdateBelief(sm, neg_b, 0, 0, &out) == BeliefUpdateStatus::InvalidInput, "Negative belief -> InvalidInput");

    // NaN belief entry
    Belief nan_b(3);
    nan_b << std::numeric_limits<double>::quiet_NaN(), 0.5, 0.5;
    expect(tryUpdateBelief(sm, nan_b, 0, 0, &out) == BeliefUpdateStatus::InvalidInput, "NaN belief -> InvalidInput");

    // Legacy updateBelief throws std::invalid_argument on invalid input
    bool threw_invalid = false;
    try {
        (void)updateBelief(sm, neg_b, 0, 0);
    } catch (const std::invalid_argument&) {
        threw_invalid = true;
    }
    expect(threw_invalid, "updateBelief throws std::invalid_argument on invalid belief");
}

void testTinyProbabilityNoLossyPruning() {
    std::cout << "--- Test 3: SparseBelief Tiny Probability Conservation ---" << std::endl;
    // 2 states: s0 stays s0 w.p. 1-1e-5, goes s1 w.p. 1e-5; obs is uninformative [1.0].
    std::vector<std::vector<std::vector<double>>> T(2, std::vector<std::vector<double>>(1, std::vector<double>(2, 0.0)));
    T[0][0] = {1.0 - 1e-5, 1e-5};
    T[1][0] = {0.0, 1.0};
    std::vector<std::vector<std::vector<double>>> R(2, std::vector<std::vector<double>>(1, std::vector<double>(2, 0.0)));
    std::vector<std::vector<std::vector<double>>> OM(2, std::vector<std::vector<double>>(1, std::vector<double>(1, 1.0)));
    std::vector<bool> ter(2, false), vio(2, false);

    SparseModel sm(2, 1, 1, T, R, OM, ter, vio, 1.0);
    SparseBelief sb(2);
    sb.insert(0) = 1.0;

    SparseBelief sb_next(2);
    expect(tryUpdateBelief(sm, sb, 0, 0, &sb_next) == BeliefUpdateStatus::Success, "Tiny prob SparseBelief ok");
    expectNear(sb_next.coeff(1), 1e-5, 1e-12, "SparseBelief preserves 1e-5 mass (no 0.001 pruning)");
    expectNear(sb_next.sum(), 1.0, 1e-12, "SparseBelief sum == 1");
}

} // namespace

int main() {
    testAnalyticalBayesianUpdate();
    testZeroLikelihoodAndInvalidInputs();
    testTinyProbabilityNoLossyPruning();

    if (g_failures == 0) {
        std::cout << "[PASS] test_m0_belief_update: ALL CHECKS PASSED" << std::endl;
        return 0;
    }
    std::cerr << "[FAIL] test_m0_belief_update: " << g_failures << " failures" << std::endl;
    return 1;
}
