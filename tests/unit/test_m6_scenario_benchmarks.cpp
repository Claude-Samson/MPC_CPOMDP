#include <cmath>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#include "benchmarks/M6ScenarioSuite.hpp"

using namespace MPC_POMDP::benchmarks;
using namespace MPC_POMDP::decision;
using namespace MPC_POMDP::interaction;

namespace {

    int g_failures = 0;

    void expect(bool cond, const std::string& msg) {
        if (!cond) {
            std::cerr << "[FAIL] " << msg << "\n";
            ++g_failures;
        }
    }

} // namespace

int main() {
    std::cout << "=== M6 Scenario Benchmarks & Ablations (Suite " << kScenarioSuiteVersion << ") ===\n";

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

    std::cout << "\n--- Part 1: 7 Scenarios x 3 Planners (RuleBased vs IndependentMPC vs BeliefAwareMPC) ---\n";
    BenchmarkRunOptions base_opts;
    base_opts.steps = 12;
    base_opts.horizon = 3;
    base_opts.epsilon_total = 0.05;
    base_opts.seed = 20270101;

    int total_ba_steps = 0;
    int total_ba_collisions = 0;
    int total_ba_risk_viols = 0;
    std::vector<double> all_ba_latencies;

    for (const auto sc : all_scenarios) {
        for (const auto pl : all_planners) {
            const EpisodeMetrics m = runScenarioEpisode(sc, pl, base_opts);

            expect(m.steps == base_opts.steps, std::string(toString(sc)) + " " + toString(pl) + " ran all steps");
            if (pl != PlannerKind::RuleBased) {
                expect(m.risk_constraint_violations == 0,
                       std::string(toString(sc)) + " " + toString(pl) + " has 0 undetected risk violations");
            }
            if (pl == PlannerKind::BeliefAwareMPC) {
                expect(m.collisions == 0, std::string(toString(sc)) + " BeliefAwareMPC has 0 collisions");
                total_ba_steps += m.steps;
                total_ba_collisions += m.collisions;
                total_ba_risk_viols += m.risk_constraint_violations;
                all_ba_latencies.insert(all_ba_latencies.end(),
                                        m.cycle_latencies_ms.begin(),
                                        m.cycle_latencies_ms.end());
            }

            std::cout << std::fixed << std::setprecision(3)
                      << "  " << std::left << std::setw(22) << toString(sc)
                      << " | " << std::setw(14) << toString(pl)
                      << " | coll=" << m.collisions
                      << " dec_fb=" << m.decision_fallbacks
                      << " traj_fb=" << m.traj_fallbacks
                      << " dx=" << std::setw(6) << m.progress_dx_m << "m"
                      << " minClr=" << std::setw(6) << (std::isfinite(m.min_obb_clearance_m) ? m.min_obb_clearance_m : 99.0) << "m"
                      << " maxRisk=" << std::setprecision(4) << m.max_union_risk
                      << " sw=" << m.behavior_switches
                      << " P50=" << std::setprecision(3) << m.p50_ms << "ms"
                      << " P95=" << m.p95_ms << "ms\n";
        }
    }

    expect(total_ba_collisions == 0, "BeliefAwareMPC zero collisions across all 7 scenarios");
    expect(total_ba_risk_viols == 0, "BeliefAwareMPC zero risk violations across all 7 scenarios");
    std::cout << std::fixed << std::setprecision(3)
              << "  [Aggregate BeliefAwareMPC | " << total_ba_steps << " steps] "
              << "P50=" << computePercentile(all_ba_latencies, 0.50) << "ms"
              << " P95=" << computePercentile(all_ba_latencies, 0.95) << "ms"
              << " P99=" << computePercentile(all_ba_latencies, 0.99) << "ms"
              << " Max=" << computePercentile(all_ba_latencies, 1.00) << "ms\n";

    std::cout << "\n--- Part 2: Ablation A — Top-K Scaling (K=1..5 on 6-Agent DenseTraffic) ---\n";
    for (size_t K = 1; K <= 5; ++K) {
        BenchmarkRunOptions k_opts = base_opts;
        k_opts.steps = 8;
        k_opts.top_k_override = K;
        const EpisodeMetrics m = runScenarioEpisode(ScenarioId::DenseTraffic, PlannerKind::BeliefAwareMPC, k_opts);
        expect(m.max_selected_agents <= K, "DenseTraffic Top-K bound respected for K=" + std::to_string(K));
        expect(m.risk_constraint_violations == 0, "DenseTraffic K=" + std::to_string(K) + " zero risk violations");
        std::cout << std::fixed << std::setprecision(3)
                  << "  K=" << K << " sel=" << m.max_selected_agents
                  << " edges=" << m.max_factor_edges
                  << " bytes=" << m.factorized_bytes
                  << " maxRisk=" << std::setprecision(4) << m.max_union_risk
                  << " P50=" << std::setprecision(3) << m.p50_ms << "ms"
                  << " P95=" << m.p95_ms << "ms"
                  << " dec_fb=" << m.decision_fallbacks << "\n";
    }

    std::cout << "\n--- Part 3: Ablation B — Horizon Scaling (H=1..4 on K=3 IntersectionCrossing) ---\n";
    for (int H = 1; H <= 4; ++H) {
        BenchmarkRunOptions h_opts = base_opts;
        h_opts.steps = 8;
        h_opts.horizon = H;
        const EpisodeMetrics m = runScenarioEpisode(ScenarioId::IntersectionCrossing, PlannerKind::BeliefAwareMPC, h_opts);
        expect(m.risk_constraint_violations == 0, "Intersection H=" + std::to_string(H) + " zero risk violations");
        std::cout << std::fixed << std::setprecision(3)
                  << "  H=" << H
                  << " dx=" << m.progress_dx_m << "m"
                  << " maxRisk=" << std::setprecision(4) << m.max_union_risk
                  << " P50=" << std::setprecision(3) << m.p50_ms << "ms"
                  << " P95=" << m.p95_ms << "ms"
                  << " dec_fb=" << m.decision_fallbacks << "\n";
    }

    std::cout << "\n--- Part 4: Ablation C — Factor Graph Inference Mode (DenseTraffic K=3) ---\n";
    for (const auto fm : {FactorInferenceMethod::Independent,
                          FactorInferenceMethod::MeanField,
                          FactorInferenceMethod::DampedBeliefPropagation}) {
        BenchmarkRunOptions f_opts = base_opts;
        f_opts.steps = 8;
        f_opts.use_factor_method_override = true;
        f_opts.factor_method_override = fm;
        const EpisodeMetrics m = runScenarioEpisode(ScenarioId::DenseTraffic, PlannerKind::BeliefAwareMPC, f_opts);
        expect(m.risk_constraint_violations == 0, std::string("Factor mode ") + toString(fm) + " zero risk violations");
        std::cout << std::fixed << std::setprecision(3)
                  << "  Method=" << std::left << std::setw(24) << toString(fm)
                  << " edges=" << m.max_factor_edges
                  << " maxRisk=" << std::setprecision(4) << m.max_union_risk
                  << " P50=" << std::setprecision(3) << m.p50_ms << "ms"
                  << " P95=" << m.p95_ms << "ms\n";
    }

    std::cout << "\n--- Part 5: Sensitivity D — Risk Threshold Epsilon Sweep (UnprotectedLeftTurn) ---\n";
    for (const double eps : {0.005, 0.01, 0.02, 0.05, 0.10, 0.20}) {
        BenchmarkRunOptions e_opts = base_opts;
        e_opts.steps = 10;
        e_opts.epsilon_total = eps;
        const EpisodeMetrics m = runScenarioEpisode(ScenarioId::UnprotectedLeftTurn, PlannerKind::BeliefAwareMPC, e_opts);
        expect(m.risk_constraint_violations == 0, "Epsilon sweep eps=" + std::to_string(eps) + " zero undetected risk violations");
        std::cout << std::fixed << std::setprecision(4)
                  << "  eps=" << eps
                  << " maxRisk=" << m.max_union_risk
                  << " resid=" << m.max_risk_residual
                  << " yieldSteps=" << m.yield_or_abort_steps << "/" << m.steps
                  << " dx=" << std::setprecision(2) << m.progress_dx_m << "m"
                  << " dec_fb=" << m.decision_fallbacks
                  << " traj_fb=" << m.traj_fallbacks << "\n";
    }

    std::cout << "\n--- Part 6: Fixed-Seed Replay Determinism Verification ---\n";
    {
        BenchmarkRunOptions det_opts = base_opts;
        det_opts.steps = 8;
        const EpisodeMetrics r1 = runScenarioEpisode(ScenarioId::DenseTraffic, PlannerKind::BeliefAwareMPC, det_opts);
        const EpisodeMetrics r2 = runScenarioEpisode(ScenarioId::DenseTraffic, PlannerKind::BeliefAwareMPC, det_opts);
        expect(std::fabs(r1.progress_dx_m - r2.progress_dx_m) < 1e-12, "M6 DenseTraffic progress bit-reproducible");
        expect(std::fabs(r1.max_union_risk - r2.max_union_risk) < 1e-12, "M6 DenseTraffic max_union_risk bit-reproducible");
        expect(r1.behavior_switches == r2.behavior_switches &&
               r1.decision_fallbacks == r2.decision_fallbacks &&
               r1.traj_fallbacks == r2.traj_fallbacks,
               "M6 DenseTraffic decisions & fallbacks bit-reproducible");
    }

    if (g_failures > 0) {
        std::cerr << "[FAIL] test_m6_scenario_benchmarks: " << g_failures << " failures\n";
        return 1;
    }
    std::cout << "[PASS] test_m6_scenario_benchmarks: ALL CHECKS PASSED\n";
    return 0;
}
