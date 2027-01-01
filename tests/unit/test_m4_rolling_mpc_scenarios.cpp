#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#include "decision/MultiAgentCPOMDP.hpp"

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

    AgentKinematicState makeVehicle(
        int64_t id, double t, double x, double y, double vx, double vy, double yaw,
        int32_t lane_id = 0, TrafficPriority prio = TrafficPriority::Equal
    ) {
        AgentKinematicState s;
        s.id = id;
        s.timestamp = t;
        s.x = x;
        s.y = y;
        s.vx = vx;
        s.vy = vy;
        s.yaw = yaw;
        s.length = 4.5;
        s.width = 1.9;
        s.lane_id = lane_id;
        s.priority = prio;
        s.confidence = 0.95;
        return s;
    }

    double percentile(std::vector<double> vals, double p) {
        if (vals.empty()) return 0.0;
        std::sort(vals.begin(), vals.end());
        const size_t idx = std::min(vals.size() - 1, static_cast<size_t>(std::floor(p * static_cast<double>(vals.size() - 1))));
        return vals[idx];
    }

} // namespace

int main() {
    std::cout << "--- Scenario 1: Lead Vehicle Sudden Braking (K=1, Rolling Horizon + Warm Start) ---\n";
    {
        MultiAgentDecisionConfig cfg;
        cfg.horizon = 3;
        cfg.step_dt_s = 0.5;
        cfg.epsilon_total = 0.05;
        cfg.solver_backend = SolverBackend::NLOPT;
        cfg.enable_warm_start = true;
        cfg.enable_multi_start = true;
        cfg.selection_config.top_k = 1;
        cfg.extraction_mode = ActionExtractionMode::RiskSafeDeterministic;

        MultiAgentDecisionMPC mpc(cfg);

        double ego_x = 0.0, ego_v = 14.0;
        double lead_x = 18.0, lead_v = 14.0;
        const double dt = 0.25;

        bool saw_warm_start = false;
        bool reacted_safely_on_brake = false;
        double max_risk = 0.0;
        double final_brake_prob = 0.0;

        for (int step = 0; step < 10; ++step) {
            const double t = step * dt;
            // Lead brakes sharply starting at step 3
            const double lead_acc = (step >= 3) ? -4.5 : 0.0;
            if (step > 0) {
                lead_v = std::max(2.0, lead_v + lead_acc * dt);
                lead_x += lead_v * dt;
                // Simple closed-loop ego longitudinal response to chosen behavior
                double ego_acc = 0.0;
                if (mpc.lastExecutedBehavior() == EgoBehavior::Follow) ego_acc = -2.2;
                else if (mpc.lastExecutedBehavior() == EgoBehavior::Yield) ego_acc = -4.0;
                else if (mpc.lastExecutedBehavior() == EgoBehavior::Abort) ego_acc = -6.0;
                ego_v = std::max(0.0, ego_v + ego_acc * dt);
                ego_x += ego_v * dt;
            }

            InteractionScene scene;
            scene.timestamp = t;
            scene.ego = makeVehicle(0, t, ego_x, 0.0, ego_v, 0.0, 0.0, 0);
            scene.agents.push_back(makeVehicle(1, t, lead_x, 0.0, lead_v, 0.0, 0.0, 0));

            const DecisionResult res = mpc.step(scene);
            expect(res.feasible && !res.fallback_triggered, "Scenario 1 step " + std::to_string(step) + " feasible");
            expect(res.risk_report.union_bound_satisfied, "Scenario 1 step " + std::to_string(step) + " risk <= eps");
            expect(res.extracted_action_risk <= cfg.epsilon_total + cfg.feasibility_tol,
                   "Scenario 1 step " + std::to_string(step) + " deterministic risk <= eps");
            if (step > 0 && res.used_warm_start) saw_warm_start = true;
            max_risk = std::max(max_risk, res.extracted_action_risk);

            if (!res.agent_beliefs.empty()) {
                final_brake_prob = res.agent_beliefs[0].probability(ManeuverMode::Brake);
            }
            if (step >= 5 && (res.behavior == EgoBehavior::Follow || res.behavior == EgoBehavior::Yield)) {
                reacted_safely_on_brake = true;
            }
        }

        expect(saw_warm_start, "Scenario 1 rolling MPC reuses warm start");
        expect(final_brake_prob > 0.55, "Scenario 1 rolling belief tracks lead braking (P(Brake) > 0.55)");
        expect(reacted_safely_on_brake, "Scenario 1 ego transitions to Follow/Yield when lead brakes");
        std::cout << std::fixed << std::setprecision(4)
                  << "  [Lead Braking K=1] final P(Brake)=" << final_brake_prob
                  << " max_det_risk=" << max_risk << " last_behavior=" << toString(mpc.lastExecutedBehavior()) << "\n";
    }

    std::cout << "--- Scenario 2: Two-Agent Lane Merge (K=2, Responsive vs Independent + Warm-Start) ---\n";
    {
        auto runMergeEpisode = [&](PredictionMode mode, SolverBackend backend) {
            MultiAgentDecisionConfig cfg;
            cfg.horizon = 3;
            cfg.step_dt_s = 0.5;
            cfg.epsilon_total = 0.05;
            cfg.solver_backend = backend;
            cfg.enable_warm_start = true;
            cfg.enable_multi_start = true;
            cfg.selection_config.top_k = 2;
            cfg.response_config.prediction_mode = mode;
            cfg.extraction_mode = ActionExtractionMode::RiskSafeDeterministic;

            MultiAgentDecisionMPC mpc(cfg);
            mpc.setAgentCooperativenessPrior(2, 0.75);

            double ego_x = 0.0, ego_v = 12.0;
            double lead_x = 22.0, lead_v = 11.5;
            double adj_x = 7.0, adj_y = 3.5, adj_vx = 11.5, adj_vy = -0.8;
            const double dt = 0.25;

            int feasible_steps = 0;
            double max_union_risk = 0.0;
            bool used_pairwise_factors = false;
            std::vector<double> cycle_ms;

            for (int step = 0; step < 8; ++step) {
                const double t = step * dt;
                if (step > 0) {
                    const double ego_acc = (mpc.lastExecutedBehavior() == EgoBehavior::Yield) ? -2.8
                                         : (mpc.lastExecutedBehavior() == EgoBehavior::Follow ? -1.0 : 0.0);
                    ego_v = std::max(3.0, ego_v + ego_acc * dt);
                    ego_x += ego_v * dt;
                    lead_x += lead_v * dt;
                    // Adjacent vehicle actively merges into ego lane
                    adj_x += adj_vx * dt;
                    adj_y = std::max(0.2, adj_y + adj_vy * dt);
                }

                InteractionScene scene;
                scene.timestamp = t;
                scene.ego = makeVehicle(0, t, ego_x, 0.0, ego_v, 0.0, 0.0, 0);
                scene.agents.push_back(makeVehicle(1, t, lead_x, 0.0, lead_v, 0.0, 0.0, 0));
                scene.agents.push_back(makeVehicle(2, t, adj_x, adj_y, adj_vx, adj_vy, std::atan2(adj_vy, adj_vx), 1));

                const DecisionResult res = mpc.step(scene);
                if (res.feasible && !res.fallback_triggered) ++feasible_steps;
                expect(res.risk_report.union_bound_satisfied, "Scenario 2 union-bound satisfied");
                expect(res.extracted_action_risk <= cfg.epsilon_total + cfg.feasibility_tol,
                       "Scenario 2 extracted action risk <= eps");
                max_union_risk = std::max(max_union_risk, res.extracted_action_risk);
                if (res.belief_stats.used_pairwise_factors) used_pairwise_factors = true;
                cycle_ms.push_back(res.total_cycle_time_ms);
            }

            expect(feasible_steps == 8, "Scenario 2 all 8 rolling steps feasible");
            expect(used_pairwise_factors, "Scenario 2 K=2 uses M3 pairwise interaction factors");
            std::cout << std::fixed << std::setprecision(4)
                      << "  [Lane Merge K=2 | " << toString(mode) << " | " << toString(backend) << "] "
                      << "feasible=" << feasible_steps << "/8"
                      << " max_det_risk=" << max_union_risk
                      << " P50=" << percentile(cycle_ms, 0.50) << "ms"
                      << " P95=" << percentile(cycle_ms, 0.95) << "ms"
                      << " last=" << toString(mpc.lastExecutedBehavior()) << "\n";
        };

        runMergeEpisode(PredictionMode::Responsive, SolverBackend::NLOPT);
        runMergeEpisode(PredictionMode::Independent, SolverBackend::NLOPT);
        runMergeEpisode(PredictionMode::Responsive, SolverBackend::IPOPT);
    }

    std::cout << "--- Scenario 3: Three-Agent Unprotected Left Turn / Crossing (K=3, M3 Factorized Belief + M4 MPC) ---\n";
    {
        auto runThreeAgentIntersection = [&](SolverBackend backend) {
            MultiAgentDecisionConfig cfg;
            cfg.horizon = 3;
            cfg.step_dt_s = 0.5;
            cfg.epsilon_total = 0.05;
            cfg.solver_backend = backend;
            cfg.enable_warm_start = true;
            cfg.enable_multi_start = true;
            cfg.multi_start_count = 3;
            cfg.selection_config.top_k = 3;
            cfg.risk_strategy = RiskAllocationStrategy::CriticalityWeighted;
            cfg.extraction_mode = ActionExtractionMode::RiskSafeDeterministic;

            MultiAgentDecisionMPC mpc(cfg);
            mpc.setAgentCooperativenessPrior(1, 0.15); // Assertive oncoming
            mpc.setAgentCooperativenessPrior(2, 0.85); // Cooperative second oncoming
            mpc.setAgentCooperativenessPrior(3, 0.70); // Crossing vehicle

            double ego_x = 0.0, ego_v = 7.0;
            double on1_x = 34.0, on1_v = 11.0; // Assertive oncoming passes through first
            double on2_x = 52.0, on2_v = 9.0;  // Cooperative oncoming slows down
            double crs_y = -20.0, crs_v = 7.0; // Crossing vehicle yields near box
            const double dt = 0.25;

            bool yielded_during_assertive_conflict = false;
            int feasible_count = 0;
            int warm_start_steps = 0;
            double max_det_risk = 0.0;
            std::vector<double> cycle_ms;

            for (int step = 0; step < 8; ++step) {
                const double t = step * dt;
                if (step > 0) {
                    const double ego_acc = (mpc.lastExecutedBehavior() == EgoBehavior::Yield) ? -2.5
                                         : (mpc.lastExecutedBehavior() == EgoBehavior::Proceed ? 1.0 : 0.0);
                    ego_v = std::clamp(ego_v + ego_acc * dt, 1.5, 9.0);
                    ego_x += ego_v * dt;

                    // Oncoming 1 accelerates assertively toward conflict zone
                    on1_v = std::min(13.0, on1_v + 0.8 * dt);
                    on1_x -= on1_v * dt;

                    // Oncoming 2 decelerates cooperatively
                    on2_v = std::max(2.0, on2_v - 2.2 * dt);
                    on2_x -= on2_v * dt;

                    // Crossing vehicle slows down to yield
                    crs_v = std::max(1.0, crs_v - 2.0 * dt);
                    crs_y += crs_v * dt;
                }

                InteractionScene scene;
                scene.timestamp = t;
                scene.ego = makeVehicle(0, t, ego_x, 0.0, ego_v, 0.0, 0.0, 0);
                scene.conflict_zones.push_back(ConflictZone{1, "intersection", 18.0, 0.0, 5.0, 5.0, TrafficPriority::Equal});
                scene.agents.push_back(makeVehicle(1, t, on1_x, 3.5, -on1_v, 0.0, 3.14159265, 1, TrafficPriority::AgentHasPriority));
                scene.agents.push_back(makeVehicle(2, t, on2_x, 3.5, -on2_v, 0.0, 3.14159265, 1, TrafficPriority::Equal));
                scene.agents.push_back(makeVehicle(3, t, 18.0, crs_y, 0.0, crs_v, 1.57079633, 2, TrafficPriority::Equal));

                const DecisionResult res = mpc.step(scene);
                expect(res.feasible && !res.fallback_triggered,
                       std::string("K=3 ") + toString(backend) + " step " + std::to_string(step) + " feasible");
                expect(res.selected_agent_ids.size() == 3, "K=3 selects 3 key agents");
                expect(res.risk_report.per_agent.size() == 3, "K=3 risk report covers all 3 agents");
                expect(res.risk_report.union_bound_satisfied, "K=3 union bound satisfied");
                expect(res.extracted_action_risk <= cfg.epsilon_total + cfg.feasibility_tol,
                       "K=3 deterministic action risk <= epsilon_total");

                if (res.feasible && !res.fallback_triggered) ++feasible_count;
                if (res.used_warm_start) ++warm_start_steps;
                if (step <= 4 && res.behavior == EgoBehavior::Yield) yielded_during_assertive_conflict = true;
                max_det_risk = std::max(max_det_risk, res.extracted_action_risk);
                cycle_ms.push_back(res.total_cycle_time_ms);
            }

            expect(feasible_count == 8, std::string("K=3 ") + toString(backend) + " 8/8 feasible");
            expect(warm_start_steps == 7, std::string("K=3 ") + toString(backend) + " warm-starts 7/7 subsequent steps");
            expect(yielded_during_assertive_conflict,
                   std::string("K=3 ") + toString(backend) + " yields while assertive oncoming approaches conflict");

            std::cout << std::fixed << std::setprecision(4)
                      << "  [Intersection K=3 | " << toString(backend) << "] "
                      << "feasible=" << feasible_count << "/8"
                      << " warm_starts=" << warm_start_steps << "/7"
                      << " max_det_risk=" << max_det_risk
                      << " P50=" << percentile(cycle_ms, 0.50) << "ms"
                      << " P95=" << percentile(cycle_ms, 0.95) << "ms"
                      << " last=" << toString(mpc.lastExecutedBehavior()) << "\n";
        };

        runThreeAgentIntersection(SolverBackend::NLOPT);
        runThreeAgentIntersection(SolverBackend::IPOPT);
    }

    if (g_failures > 0) {
        std::cerr << "[FAIL] test_m4_rolling_mpc_scenarios: " << g_failures << " failures\n";
        return 1;
    }
    std::cout << "[PASS] test_m4_rolling_mpc_scenarios: ALL CHECKS PASSED\n";
    return 0;
}
