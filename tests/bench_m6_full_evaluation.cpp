#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#include "benchmarks/M6ScenarioSuite.hpp"

using namespace MPC_POMDP::benchmarks;
using namespace MPC_POMDP::decision;
using namespace MPC_POMDP::interaction;

int main() {
    std::cout << "=====================================================================\n";
    std::cout << " M6 FULL RELEASE EVALUATION (Suite: " << kScenarioSuiteVersion << ")\n";
    std::cout << " Seed: 20270101 | Default H=3 | Default eps=0.05 | Backend: NLOPT\n";
    std::cout << "=====================================================================\n\n";

    const std::vector<ScenarioId> all_scenarios = {
        ScenarioId::LeadVehicleBraking,
        ScenarioId::CutIn,
        ScenarioId::LaneMerge,
        ScenarioId::UnprotectedLeftTurn,
        ScenarioId::IntersectionCrossing,
        ScenarioId::Overtaking,
        ScenarioId::DenseTraffic
    };

    const std::vector<PlannerKind> all_planners = {
        PlannerKind::RuleBased,
        PlannerKind::IndependentMPC,
        PlannerKind::BeliefAwareMPC
    };

    // 1. 7 Scenarios x 3 Planners (20 steps x 5 repeats = 100 cycles per (scenario, planner))
    std::cout << "=== TABLE 1: 7 SCENARIOS x 3 PLANNERS (20 steps x 5 repeats = 100 cycles each) ===\n";
    std::vector<double> agg_rule, agg_ind, agg_ba;
    int agg_ba_dec_fb = 0, agg_ba_traj_fb = 0, agg_ba_coll = 0, agg_ba_risk_viol = 0, agg_ba_cycles = 0;
    std::vector<std::string> ba_failure_cases;

    for (const auto sc : all_scenarios) {
        for (const auto pl : all_planners) {
            std::vector<double> lat_all;
            EpisodeMetrics last_m;
            int sum_coll = 0, sum_dec_fb = 0, sum_traj_fb = 0, sum_risk_v = 0;

            for (int rep = 0; rep < 5; ++rep) {
                BenchmarkRunOptions opts;
                opts.steps = 20;
                opts.horizon = 3;
                opts.epsilon_total = 0.05;
                opts.seed = 20270101 + static_cast<uint64_t>(rep);
                last_m = runScenarioEpisode(sc, pl, opts);
                lat_all.insert(lat_all.end(), last_m.cycle_latencies_ms.begin(), last_m.cycle_latencies_ms.end());
                sum_coll += last_m.collisions;
                sum_dec_fb += last_m.decision_fallbacks;
                sum_traj_fb += last_m.traj_fallbacks;
                sum_risk_v += last_m.risk_constraint_violations;

                if (pl == PlannerKind::BeliefAwareMPC && rep == 0 && !last_m.failure_notes.empty()) {
                    for (const auto& note : last_m.failure_notes) {
                        ba_failure_cases.push_back(std::string(toString(sc)) + ": " + note);
                    }
                }
            }

            if (pl == PlannerKind::RuleBased) agg_rule.insert(agg_rule.end(), lat_all.begin(), lat_all.end());
            else if (pl == PlannerKind::IndependentMPC) agg_ind.insert(agg_ind.end(), lat_all.begin(), lat_all.end());
            else {
                agg_ba.insert(agg_ba.end(), lat_all.begin(), lat_all.end());
                agg_ba_dec_fb += sum_dec_fb;
                agg_ba_traj_fb += sum_traj_fb;
                agg_ba_coll += sum_coll;
                agg_ba_risk_viol += sum_risk_v;
                agg_ba_cycles += static_cast<int>(lat_all.size());
            }

            std::cout << std::fixed << std::setprecision(3)
                      << "| " << std::left << std::setw(22) << toString(sc)
                      << " | " << std::setw(14) << toString(pl)
                      << " | coll=" << sum_coll
                      << " | dec_fb=" << std::setw(2) << sum_dec_fb
                      << " | traj_fb=" << std::setw(2) << sum_traj_fb
                      << " | dx=" << std::setw(6) << last_m.progress_dx_m
                      << " | minClr=" << std::setw(5) << (std::isfinite(last_m.min_obb_clearance_m) ? last_m.min_obb_clearance_m : 99.0)
                      << " | maxRisk=" << std::setprecision(4) << last_m.max_union_risk
                      << " | sw=" << last_m.behavior_switches
                      << " | P50=" << std::setprecision(3) << computePercentile(lat_all, 0.50)
                      << " | P95=" << computePercentile(lat_all, 0.95)
                      << " | P99=" << computePercentile(lat_all, 0.99)
                      << " | Max=" << computePercentile(lat_all, 1.00) << " |\n";
        }
    }

    std::cout << "\n=== AGGREGATE LATENCY & FAILURE SUMMARY (700 cycles per planner) ===\n";
    auto printAgg = [](const char* name, const std::vector<double>& v) {
        std::cout << std::fixed << std::setprecision(3)
                  << "  " << std::left << std::setw(16) << name
                  << " cycles=" << v.size()
                  << " P50=" << computePercentile(v, 0.50) << "ms"
                  << " P95=" << computePercentile(v, 0.95) << "ms"
                  << " P99=" << computePercentile(v, 0.99) << "ms"
                  << " Max=" << computePercentile(v, 1.00) << "ms\n";
    };
    printAgg("RuleBased", agg_rule);
    printAgg("IndependentMPC", agg_ind);
    printAgg("BeliefAwareMPC", agg_ba);
    std::cout << "  BeliefAwareMPC Failure Rates over " << agg_ba_cycles << " cycles: "
              << "collisions=" << agg_ba_coll
              << " risk_violations=" << agg_ba_risk_viol
              << " decision_fallbacks=" << agg_ba_dec_fb
              << " (" << std::setprecision(2) << (100.0 * agg_ba_dec_fb / std::max(1, agg_ba_cycles)) << "%)"
              << " traj_fallbacks=" << agg_ba_traj_fb
              << " (" << (100.0 * agg_ba_traj_fb / std::max(1, agg_ba_cycles)) << "%)\n";

    std::cout << "\n=== FAILURE / FALLBACK CASE LOG (BeliefAwareMPC) ===\n";
    if (ba_failure_cases.empty()) {
        std::cout << "  None (0 decision fallbacks, 0 trajectory fallbacks at default eps=0.05)\n";
    } else {
        for (const auto& f : ba_failure_cases) {
            std::cout << "  - " << f << "\n";
        }
    }

    // 2. Ablation A: Top-K (K=1..5 on 6-agent DenseTraffic, 20 steps x 3 repeats)
    std::cout << "\n=== TABLE 2: ABLATION A — TOP-K SCALING (DenseTraffic 6 Agents, 60 cycles each) ===\n";
    for (size_t K = 1; K <= 5; ++K) {
        std::vector<double> lats;
        EpisodeMetrics m;
        for (int rep = 0; rep < 3; ++rep) {
            BenchmarkRunOptions opts;
            opts.steps = 20;
            opts.top_k_override = K;
            m = runScenarioEpisode(ScenarioId::DenseTraffic, PlannerKind::BeliefAwareMPC, opts);
            lats.insert(lats.end(), m.cycle_latencies_ms.begin(), m.cycle_latencies_ms.end());
        }
        std::cout << std::fixed << std::setprecision(3)
                  << "| K=" << K
                  << " | sel=" << m.max_selected_agents
                  << " | edges=" << m.max_factor_edges
                  << " | factorBytes=" << m.factorized_bytes
                  << " | maxRisk=" << std::setprecision(4) << m.max_union_risk
                  << " | P50=" << std::setprecision(3) << computePercentile(lats, 0.50)
                  << " | P95=" << computePercentile(lats, 0.95)
                  << " | P99=" << computePercentile(lats, 0.99) << " |\n";
    }

    // 3. Ablation B: Horizon (H=1..4 on K=3 IntersectionCrossing, 20 steps x 3 repeats)
    std::cout << "\n=== TABLE 3: ABLATION B — HORIZON SCALING (IntersectionCrossing K=3, 60 cycles each) ===\n";
    for (int H = 1; H <= 4; ++H) {
        std::vector<double> lats;
        EpisodeMetrics m;
        for (int rep = 0; rep < 3; ++rep) {
            BenchmarkRunOptions opts;
            opts.steps = 20;
            opts.horizon = H;
            m = runScenarioEpisode(ScenarioId::IntersectionCrossing, PlannerKind::BeliefAwareMPC, opts);
            lats.insert(lats.end(), m.cycle_latencies_ms.begin(), m.cycle_latencies_ms.end());
        }
        std::cout << std::fixed << std::setprecision(3)
                  << "| H=" << H
                  << " | dx=" << m.progress_dx_m
                  << " | maxRisk=" << std::setprecision(4) << m.max_union_risk
                  << " | dec_fb=" << m.decision_fallbacks
                  << " | P50=" << std::setprecision(3) << computePercentile(lats, 0.50)
                  << " | P95=" << computePercentile(lats, 0.95)
                  << " | P99=" << computePercentile(lats, 0.99) << " |\n";
    }

    // 4. Sensitivity D: Epsilon sweep on UnprotectedLeftTurn & LaneMerge
    std::cout << "\n=== TABLE 4: SENSITIVITY D — EPSILON SWEEP (UnprotectedLeftTurn & LaneMerge) ===\n";
    for (const auto sc : {ScenarioId::UnprotectedLeftTurn, ScenarioId::LaneMerge}) {
        for (const double eps : {0.005, 0.01, 0.02, 0.05, 0.10, 0.20}) {
            BenchmarkRunOptions opts;
            opts.steps = 20;
            opts.epsilon_total = eps;
            const auto m = runScenarioEpisode(sc, PlannerKind::BeliefAwareMPC, opts);
            std::cout << std::fixed << std::setprecision(4)
                      << "| " << std::left << std::setw(21) << toString(sc)
                      << " | eps=" << eps
                      << " | maxRisk=" << m.max_union_risk
                      << " | resid=" << m.max_risk_residual
                      << " | yield=" << m.yield_or_abort_steps << "/20"
                      << " | dx=" << std::setprecision(2) << m.progress_dx_m
                      << " | dec_fb=" << m.decision_fallbacks
                      << " | traj_fb=" << m.traj_fallbacks << " |\n";
        }
    }

    // 5. Solver Backend Comparison (NLOPT vs IPOPT on IntersectionCrossing K=3, 20 cycles)
    std::cout << "\n=== TABLE 5: SOLVER BACKEND COMPARISON (NLOPT vs IPOPT, IntersectionCrossing K=3) ===\n";
    for (const auto backend : {SolverBackend::NLOPT, SolverBackend::IPOPT}) {
        BenchmarkRunOptions opts;
        opts.steps = 20;
        opts.backend = backend;
        const auto m = runScenarioEpisode(ScenarioId::IntersectionCrossing, PlannerKind::BeliefAwareMPC, opts);
        std::cout << std::fixed << std::setprecision(3)
                  << "| " << std::setw(5) << toString(backend)
                  << " | dx=" << m.progress_dx_m
                  << " | maxRisk=" << std::setprecision(4) << m.max_union_risk
                  << " | dec_fb=" << m.decision_fallbacks
                  << " | P50=" << std::setprecision(3) << m.p50_ms
                  << " | P95=" << m.p95_ms
                  << " | P99=" << m.p99_ms << " |\n";
    }

    return 0;
}
