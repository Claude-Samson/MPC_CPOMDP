#include <cmath>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#include "interaction/AgentSelection.hpp"
#include "interaction/BayesianIntentEstimator.hpp"
#include "interaction/InteractionFactor.hpp"

using namespace MPC_POMDP::interaction;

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

AgentKinematicState makeVehicle(
    int64_t id, double t, double x, double y, double vx, double vy, double yaw
) {
    AgentKinematicState s;
    s.id = id;
    s.timestamp = t;
    s.x = x;
    s.y = y;
    s.vx = vx;
    s.vy = vy;
    s.yaw = yaw;
    s.length = 4.6;
    s.width = 1.9;
    s.confidence = 1.0;
    return s;
}

// ============================================================================
// Test 1: Acyclic Graphs (K=2 single edge, K=3 chain & star) -> BP == Exact Joint Oracle
// ============================================================================
void testAcyclicGraphsExactMatchToOracle() {
    std::cout << "--- Test 1: Acyclic Graphs (K=2 Edge, K=3 Chain, K=3 Star) BP == Exact Oracle ---" << std::endl;
    FactorizedBeliefEstimator est;

    // 1A) K=2 CarFollowing: Leader (node 1) strongly Braking -> Follower (node 0) shifts from KeepLane to Brake/Yield!
    {
        InteractionGraph g;
        g.timestamp = 1.0;
        g.nodes.push_back({10, {0.50, 0.15, 0.15, 0.15, 0.03, 0.02}}); // Follower unary: uncertain/KeepLane
        g.nodes.push_back({20, {0.05, 0.10, 0.02, 0.80, 0.02, 0.01}}); // Leader unary: clearly Braking!
        g.edges.push_back(est.makePairwiseFactor(0, 1, 10, 20, PairwiseRelationType::CarFollowing, 0.9));
        g.is_acyclic = g.computeIsAcyclic();
        expect(g.is_acyclic, "K=2 single edge is acyclic");

        const auto res_bp = est.infer(g, FactorInferenceMethod::DampedBeliefPropagation);
        const auto res_ind = est.infer(g, FactorInferenceMethod::Independent);
        const auto res_ex = est.computeExactJointOracle(g);

        expect(res_bp.stats.converged && res_bp.stats.is_exact && res_bp.stats.used_pairwise_factors,
               "K=2 BP reports converged, exact on tree, used_pairwise_factors=true");
        expect(!res_ind.stats.used_pairwise_factors && !res_ind.stats.is_exact,
               "K=2 Independent honestly reports used_pairwise_factors=false & is_exact=false");

        const auto err_bp = computeApproximationError(res_bp, res_ex);
        const auto err_ind = computeApproximationError(res_ind, res_ex);
        expectNear(err_bp.max_tv_distance, 0.0, 1e-9, "K=2 tree BP max TV == 0 vs Exact Oracle");
        expectNear(err_bp.max_abs_diff, 0.0, 1e-9, "K=2 tree BP max abs diff == 0");
        expect(err_ind.max_tv_distance > 0.15, "K=2 Independent misses strong car-following coupling");

        // Physical check: Follower P(Brake) MUST jump significantly when Leader is Braking
        const double p_brake_ind = res_ind.marginals[0].probability(ManeuverMode::Brake);
        const double p_brake_bp = res_bp.marginals[0].probability(ManeuverMode::Brake);
        expect(p_brake_bp > p_brake_ind + 0.25, "CarFollowing edge strongly boosts follower P(Brake)");

        // Check pairwise marginal matches exact oracle too!
        for (size_t r = 0; r < kNumManeuverModes; ++r) {
            for (size_t c = 0; c < kNumManeuverModes; ++c) {
                expectNear(res_bp.pairwise_marginals[0].joint_probs[r][c],
                           res_ex.pairwise_marginals[0].joint_probs[r][c],
                           1e-9, "K=2 pairwise marginal matches exact oracle");
            }
        }
    }

    // 1B) K=3 Chain (0 -- 1 -- 2): 3-vehicle platoon braking wave! Exact Oracle = 6^3 = 216 states
    {
        InteractionGraph g;
        g.timestamp = 2.0;
        g.nodes.push_back({1, {0.55, 0.12, 0.13, 0.14, 0.03, 0.03}}); // Rear follower
        g.nodes.push_back({2, {0.45, 0.15, 0.10, 0.24, 0.03, 0.03}}); // Middle vehicle
        g.nodes.push_back({3, {0.04, 0.08, 0.02, 0.82, 0.02, 0.02}}); // Front leader hard braking
        g.edges.push_back(est.makePairwiseFactor(0, 1, 1, 2, PairwiseRelationType::CarFollowing, 0.85));
        g.edges.push_back(est.makePairwiseFactor(1, 2, 2, 3, PairwiseRelationType::CarFollowing, 0.90));
        g.is_acyclic = g.computeIsAcyclic();
        expect(g.is_acyclic, "K=3 chain is acyclic");

        const auto res_bp = est.infer(g, FactorInferenceMethod::DampedBeliefPropagation);
        const auto res_ex = est.computeExactJointOracle(g);
        const auto err_bp = computeApproximationError(res_bp, res_ex);
        expectNear(err_bp.max_tv_distance, 0.0, 1e-8, "K=3 chain BP == Exact 216-state Oracle");
        // Multi-hop propagation: even node 0 (2 hops from leader 2) increases P(Brake)!
        expect(res_bp.marginals[0].probability(ManeuverMode::Brake) > 0.25,
               "K=3 chain propagates braking wave 2 hops from leader to rear follower");
    }

    // 1C) Empty-edge graph degenerates cleanly to Independent (exact)
    {
        InteractionGraph g;
        g.timestamp = 3.0;
        g.nodes.push_back({1, {0.4, 0.2, 0.1, 0.1, 0.1, 0.1}});
        g.nodes.push_back({2, {0.1, 0.3, 0.2, 0.2, 0.1, 0.1}});
        g.is_acyclic = g.computeIsAcyclic();

        const auto res_bp = est.infer(g, FactorInferenceMethod::DampedBeliefPropagation);
        const auto res_ex = est.computeExactJointOracle(g);
        expect(!res_bp.stats.used_pairwise_factors && res_bp.stats.is_exact,
               "0-edge graph honestly marks used_pairwise_factors=false, is_exact=true");
        expectNear(computeApproximationError(res_bp, res_ex).max_abs_diff, 0.0, 1e-14,
                   "0-edge BP == Exact Oracle");
    }
}

// ============================================================================
// Test 2: Cyclic Multi-Agent Graphs (K=3 Triangle & K=4 Ring) — Quantify Approx Error vs Exact Oracle
// ============================================================================
void testCyclicGraphsErrorQuantification() {
    std::cout << "--- Test 2: Cyclic Graphs (K=3 Triangle 6^3=216, K=4 Ring 6^4=1296) Approx vs Exact Oracle ---" << std::endl;
    FactorizedBeliefEstimator est;

    // 2A) K=3 Cyclic 3-Way Intersection Triangle (0-1, 1-2, 0-2)
    {
        InteractionGraph g;
        g.timestamp = 4.0;
        g.nodes.push_back({101, {0.30, 0.20, 0.35, 0.10, 0.03, 0.02}}); // Assertive vehicle A
        g.nodes.push_back({102, {0.25, 0.30, 0.20, 0.18, 0.04, 0.03}}); // Cautious vehicle B
        g.nodes.push_back({103, {0.28, 0.25, 0.22, 0.15, 0.06, 0.04}}); // Neutral vehicle C
        g.edges.push_back(est.makePairwiseFactor(0, 1, 101, 102, PairwiseRelationType::ConflictZone, 0.70, +0.3));
        g.edges.push_back(est.makePairwiseFactor(1, 2, 102, 103, PairwiseRelationType::MergeGap, 0.65));
        g.edges.push_back(est.makePairwiseFactor(0, 2, 101, 103, PairwiseRelationType::ConflictZone, 0.60, +0.2));
        g.is_acyclic = g.computeIsAcyclic();
        expect(!g.is_acyclic, "K=3 triangle graph detected as cyclic");

        const auto res_ex  = est.computeExactJointOracle(g);
        const auto res_bp  = est.infer(g, FactorInferenceMethod::DampedBeliefPropagation);
        const auto res_mf  = est.infer(g, FactorInferenceMethod::MeanField);
        const auto res_ind = est.infer(g, FactorInferenceMethod::Independent);

        // Honesty check: cyclic BP MUST NOT claim is_exact == true!
        expect(!res_bp.stats.is_exact && res_bp.stats.used_pairwise_factors && res_bp.stats.converged,
               "K=3 cyclic BP honestly marks is_exact=false while converging");
        expect(!res_mf.stats.is_exact && res_mf.stats.converged, "K=3 cyclic MeanField converges");

        const auto err_bp  = computeApproximationError(res_bp, res_ex);
        const auto err_mf  = computeApproximationError(res_mf, res_ex);
        const auto err_ind = computeApproximationError(res_ind, res_ex);

        std::cout << std::fixed << std::setprecision(5)
                  << "  [K=3 Cyclic Triangle | |Z|^K=216]\n"
                  << "    Independent: max_TV=" << err_ind.max_tv_distance << " mean_TV=" << err_ind.mean_tv_distance
                  << " max_KL=" << err_ind.max_kl_divergence << "\n"
                  << "    MeanField  : max_TV=" << err_mf.max_tv_distance << " mean_TV=" << err_mf.mean_tv_distance
                  << " max_KL=" << err_mf.max_kl_divergence << " iters=" << res_mf.stats.iterations << "\n"
                  << "    Damped BP  : max_TV=" << err_bp.max_tv_distance << " mean_TV=" << err_bp.mean_tv_distance
                  << " max_KL=" << err_bp.max_kl_divergence << " iters=" << res_bp.stats.iterations
                  << std::endl;

        expect(err_bp.max_tv_distance < 0.05, "K=3 cyclic Damped BP max TV < 0.05 vs Exact Oracle");
        expect(err_bp.mean_tv_distance < err_ind.mean_tv_distance,
               "K=3 cyclic Damped BP strictly outperforms Independent approximation");
        expect(err_bp.mean_kl_divergence < err_ind.mean_kl_divergence,
               "K=3 cyclic Damped BP KL strictly lower than Independent");
        for (const auto& b : res_bp.marginals) {
            expect(b.isValidProbabilityVector(1e-9), "K=3 cyclic BP marginal valid & normalized");
        }
    }

    // 2B) K=4 Cyclic Ring + Chord (6^4 = 1,296 exact joint states)
    {
        InteractionGraph g;
        g.timestamp = 5.0;
        g.nodes.push_back({1, {0.35, 0.20, 0.25, 0.10, 0.05, 0.05}});
        g.nodes.push_back({2, {0.20, 0.30, 0.20, 0.20, 0.05, 0.05}});
        g.nodes.push_back({3, {0.25, 0.15, 0.30, 0.15, 0.10, 0.05}});
        g.nodes.push_back({4, {0.30, 0.25, 0.10, 0.25, 0.05, 0.05}});
        g.edges.push_back(est.makePairwiseFactor(0, 1, 1, 2, PairwiseRelationType::CarFollowing, 0.65));
        g.edges.push_back(est.makePairwiseFactor(1, 2, 2, 3, PairwiseRelationType::ConflictZone, 0.60));
        g.edges.push_back(est.makePairwiseFactor(2, 3, 3, 4, PairwiseRelationType::MergeGap, 0.55));
        g.edges.push_back(est.makePairwiseFactor(3, 0, 4, 1, PairwiseRelationType::OncomingYield, 0.50));
        g.is_acyclic = g.computeIsAcyclic();
        expect(!g.is_acyclic, "K=4 ring graph detected as cyclic");

        const auto res_ex  = est.computeExactJointOracle(g);
        const auto res_bp  = est.infer(g, FactorInferenceMethod::DampedBeliefPropagation);
        const auto res_ind = est.infer(g, FactorInferenceMethod::Independent);
        const auto err_bp  = computeApproximationError(res_bp, res_ex);
        const auto err_ind = computeApproximationError(res_ind, res_ex);

        std::cout << std::fixed << std::setprecision(5)
                  << "  [K=4 Cyclic Ring | |Z|^K=1296]\n"
                  << "    Independent: max_TV=" << err_ind.max_tv_distance << " mean_TV=" << err_ind.mean_tv_distance << "\n"
                  << "    Damped BP  : max_TV=" << err_bp.max_tv_distance << " mean_TV=" << err_bp.mean_tv_distance
                  << " max_KL=" << err_bp.max_kl_divergence << " iters=" << res_bp.stats.iterations
                  << " time_us=" << std::setprecision(1) << res_bp.stats.inference_time_us
                  << " (Oracle time_us=" << res_ex.stats.inference_time_us << ")"
                  << std::endl;

        expect(res_bp.stats.converged && !res_bp.stats.is_exact, "K=4 cyclic BP converged & marked approximate");
        expect(err_bp.max_tv_distance < 0.05, "K=4 cyclic Damped BP max TV < 0.05");
        expect(err_bp.mean_tv_distance < err_ind.mean_tv_distance,
               "K=4 cyclic Damped BP strictly better than Independent");
    }
}

// ============================================================================
// Test 3: Scene-Driven Sparse Graph Construction & Complexity Scaling (K=1..6)
// ============================================================================
void testSceneGraphConstructionAndComplexityScaling() {
    std::cout << "--- Test 3: Scene-Driven Sparse Graph (K=3) & Complexity Scaling (K=1..6) ---" << std::endl;

    // 3A) 3-Agent Traffic Scene: Lead + Adjacent Merge + Crossing Conflict Box
    InteractionScene sc;
    sc.timestamp = 1.0;
    sc.ego = makeVehicle(0, 1.0, 0.0, 0.0, 10.0, 0.0, 0.0);
    ConflictZone cz;
    cz.zone_id = 1; cz.center_x = 26.0; cz.center_y = 0.0; cz.half_length_x = 6.0; cz.half_width_y = 6.0;
    sc.conflict_zones.push_back(cz);

    // Agent 10: lead in ego lane approaching box
    // Agent 20: adjacent lane merging beside Agent 10
    // Agent 30: cross-traffic approaching same box
    sc.agents.push_back(makeVehicle(10, 1.0, 18.0, 0.0, 8.0, 0.0, 0.0));
    sc.agents.push_back(makeVehicle(20, 1.0, 12.0, 3.5, 9.0, -0.5, -0.05));
    sc.agents.push_back(makeVehicle(30, 1.0, 26.0, -14.0, 0.0, 7.0, 1.5707963));

    AgentSelectionConfig sel_cfg;
    sel_cfg.top_k = 3;
    KeyAgentSelector selector(sel_cfg);
    const auto sel = selector.select(sc);
    expect(sel.selected_agents.size() == 3, "Scene Top-K selects K=3 key agents");

    BayesianIntentEstimator unary_est;
    std::vector<int64_t> ids;
    for (const auto& a : sel.selected_agents) ids.push_back(a.id);
    const auto unary_beliefs = unary_est.updateAgents(sc, ids);

    FactorizedBeliefEstimator fact_est;
    const auto graph = fact_est.buildInteractionGraph(sc, sel.selected_agents, unary_beliefs);
    expect(graph.numNodes() == 3, "Scene graph has 3 nodes");
    expect(graph.numEdges() >= 2, "Scene graph extracts >= 2 pairwise interaction edges");

    const auto res_bp = fact_est.infer(graph, FactorInferenceMethod::DampedBeliefPropagation);
    const auto res_ex = fact_est.computeExactJointOracle(graph);
    const auto err = computeApproximationError(res_bp, res_ex);
    expect(res_bp.stats.converged && err.max_tv_distance < 0.05,
           "3-Agent traffic scene BP converges within 0.05 TV of exact joint oracle");

    // 3B) Scaling benchmark across K = 1..6 (sparse chain + local merge edges, bounded degree)
    std::cout << "  [Scaling Table: Sparse Factorized BP vs Exact Joint Table]" << std::endl;
    for (size_t K = 1; K <= 6; ++K) {
        InteractionGraph g;
        g.timestamp = 10.0;
        for (size_t i = 0; i < K; ++i) {
            g.nodes.push_back({static_cast<int64_t>(i + 1), {0.35, 0.20, 0.15, 0.15, 0.10, 0.05}});
        }
        for (size_t i = 0; i + 1 < K; ++i) {
            g.edges.push_back(fact_est.makePairwiseFactor(
                i, i + 1, static_cast<int64_t>(i + 1), static_cast<int64_t>(i + 2),
                PairwiseRelationType::CarFollowing, 0.7
            ));
        }
        if (K >= 3) {
            g.edges.push_back(fact_est.makePairwiseFactor(0, 2, 1, 3, PairwiseRelationType::MergeGap, 0.5));
        }
        g.is_acyclic = g.computeIsAcyclic();

        const auto res = fact_est.infer(g, FactorInferenceMethod::DampedBeliefPropagation);
        expect(res.stats.converged, "Scaling K=" + std::to_string(K) + " BP converged");
        for (const auto& b : res.marginals) {
            expect(b.isValidProbabilityVector(1e-9), "Scaling K=" + std::to_string(K) + " normalized");
        }

        std::cout << "    K=" << K
                  << " edges=" << res.stats.num_edges
                  << " acyclic=" << (res.stats.is_acyclic_graph ? "yes" : "no")
                  << " iters=" << res.stats.iterations
                  << " bp_time_us=" << std::fixed << std::setprecision(1) << res.stats.inference_time_us
                  << " factorized_bytes=" << res.stats.factorized_memory_bytes
                  << " vs exact_joint_states=" << res.stats.exact_joint_states
                  << " (" << (res.stats.exact_joint_states * sizeof(double)) << " bytes)"
                  << std::endl;

        if (K >= 5) {
            // Factorized memory MUST be orders of magnitude smaller than exact 6^K table!
            expect(res.stats.factorized_memory_bytes * 10 < res.stats.exact_joint_states * sizeof(double),
                   "K>=5 factorized memory << exact joint table memory");
        }
    }
}

} // namespace

int main() {
    testAcyclicGraphsExactMatchToOracle();
    testCyclicGraphsErrorQuantification();
    testSceneGraphConstructionAndComplexityScaling();

    if (g_failures == 0) {
        std::cout << "[PASS] test_m3_factorized_belief_oracle: ALL CHECKS PASSED" << std::endl;
        return 0;
    }
    std::cerr << "[FAIL] test_m3_factorized_belief_oracle: " << g_failures << " failures" << std::endl;
    return 1;
}
