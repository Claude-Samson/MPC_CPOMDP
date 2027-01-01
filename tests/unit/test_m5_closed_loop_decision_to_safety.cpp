#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#include "adapters/TrajectoryPlannerAdapter.hpp"
#include "decision/MultiAgentCPOMDP.hpp"

using namespace MPC_POMDP::adapters;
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
        double len = 4.6, double wid = 1.9, int lane_id = 0,
        TrafficPriority prio = TrafficPriority::Equal
    ) {
        AgentKinematicState s;
        s.id = id;
        s.timestamp = t;
        s.x = x;
        s.y = y;
        s.vx = vx;
        s.vy = vy;
        s.yaw = yaw;
        s.length = len;
        s.width = wid;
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

    struct ClosedLoopRunSummary {
        std::vector<EgoBehavior> behaviors;
        std::vector<double> end_x;
        std::vector<double> end_y;
        int safe_steps = 0;
        double min_clearance_m = 1e9;
        double p50_total_ms = 0.0;
        double p95_total_ms = 0.0;
        size_t occupancies_checked = 0;
    };

    ClosedLoopRunSummary runIntersectionStack(const VehicleModelSpec& vehicle) {
        MultiAgentDecisionConfig dcfg;
        dcfg.horizon = 3;
        dcfg.step_dt_s = 0.5;
        dcfg.epsilon_total = 0.05;
        dcfg.solver_backend = SolverBackend::NLOPT;
        dcfg.enable_warm_start = true;
        dcfg.enable_multi_start = true;
        dcfg.selection_config.top_k = 3;
        dcfg.extraction_mode = ActionExtractionMode::RiskSafeDeterministic;

        MultiAgentDecisionMPC mpc(dcfg);
        mpc.setAgentCooperativenessPrior(1, 0.15);
        mpc.setAgentCooperativenessPrior(2, 0.80);
        mpc.setAgentCooperativenessPrior(3, 0.70);

        TrajectoryAdapterConfig acfg;
        acfg.horizon_s = 2.4;
        acfg.dt_s = 0.2;
        acfg.road_bounds = RoadBoundarySpec{-2.2, 5.7, 15.0};
        TrajectoryPlannerAdapter adapter(acfg, vehicle);

        ClosedLoopRunSummary sum;
        std::vector<double> total_ms;

        double ego_x = 0.0, ego_y = 0.0, ego_v = 7.0, ego_yaw = 0.0;
        double on1_x = 36.0, on1_v = 11.0;
        double on2_x = 54.0, on2_v = 8.5;
        double crs_y = -20.0, crs_v = 6.5;
        double bg_x = -25.0, bg_v = 5.0; // 4th agent (non-selected background vehicle)
        const double dt = 0.2;

        for (int step = 0; step < 8; ++step) {
            const double t = step * dt;
            InteractionScene scene;
            scene.timestamp = t;
            scene.ego = makeVehicle(0, t, ego_x, ego_y, ego_v * std::cos(ego_yaw), ego_v * std::sin(ego_yaw),
                                    ego_yaw, vehicle.length_m, vehicle.width_m, 0);
            scene.conflict_zones.push_back(ConflictZone{1, "intersection", 24.0, 0.0, 4.5, 4.5, TrafficPriority::Equal});
            scene.agents.push_back(makeVehicle(1, t, on1_x, 3.5, -on1_v, 0.0, 3.14159265, 4.6, 1.9, 1, TrafficPriority::AgentHasPriority));
            scene.agents.push_back(makeVehicle(2, t, on2_x, 3.5, -on2_v, 0.0, 3.14159265, 4.6, 1.9, 1, TrafficPriority::Equal));
            scene.agents.push_back(makeVehicle(3, t, 24.0, crs_y, 0.0, crs_v, 1.57079633, 4.6, 1.9, 2, TrafficPriority::Equal));
            scene.agents.push_back(makeVehicle(4, t, bg_x, 3.5, bg_v, 0.0, 0.0, 4.6, 1.9, 1, TrafficPriority::Equal));

            const DecisionResult dec = mpc.step(scene);
            const TrajectoryPlanResult plan = adapter.planAndVerify(scene, dec);

            expect(dec.feasible && !dec.fallback_triggered, "Full stack decision feasible at step " + std::to_string(step));
            std::string viol_msg;
            if (!plan.final_safety.violations.empty()) {
                viol_msg = std::string(" [") + toString(plan.final_safety.violations[0].type) + ": " +
                           plan.final_safety.violations[0].message + "]";
            }
            expect(plan.final_safety.safe, "Full stack Layer 5 safety verified at step " + std::to_string(step) + viol_msg);
            expect(plan.predicted_occupancies.size() == 4,
                   "Layer 5 checks ALL 4 scene agents (3 key + 1 non-selected background)");

            if (plan.final_safety.safe) ++sum.safe_steps;
            sum.behaviors.push_back(dec.behavior);
            sum.end_x.push_back(plan.trajectory.points.back().x);
            sum.end_y.push_back(plan.trajectory.points.back().y);
            sum.min_clearance_m = std::min(sum.min_clearance_m, plan.final_safety.min_obb_clearance_m);
            sum.occupancies_checked = plan.predicted_occupancies.size();
            total_ms.push_back(dec.total_cycle_time_ms + plan.total_time_ms);

            // Advance ego along step 1 of verified continuous trajectory!
            if (plan.trajectory.points.size() >= 2) {
                ego_x = plan.trajectory.points[1].x;
                ego_y = plan.trajectory.points[1].y;
                ego_v = plan.trajectory.points[1].v;
                ego_yaw = plan.trajectory.points[1].yaw;
            }
            on1_x -= on1_v * dt;
            on2_v = std::max(2.0, on2_v - 1.8 * dt);
            on2_x -= on2_v * dt;
            crs_v = std::max(1.0, crs_v - 1.8 * dt);
            crs_y += crs_v * dt;
            bg_x += bg_v * dt;
        }

        sum.p50_total_ms = percentile(total_ms, 0.50);
        sum.p95_total_ms = percentile(total_ms, 0.95);
        return sum;
    }

} // namespace

int main() {
    std::cout << "--- Scenario 1: Full Layer 1-5 Stack (PassengerCar, K=3 Key + 1 Non-Selected, Determinism) ---\n";
    {
        const auto run1 = runIntersectionStack(VehicleModelSpec::passengerCar());
        const auto run2 = runIntersectionStack(VehicleModelSpec::passengerCar());

        expect(run1.safe_steps == 8, "PassengerCar 8/8 steps pass Layer 5 independent safety verification");
        expect(run1.behaviors == run2.behaviors, "Full Layer 1-5 behavior sequence is 100% deterministic");
        expect(run1.end_x.size() == run2.end_x.size(), "Trajectory count deterministic");
        for (size_t i = 0; i < run1.end_x.size(); ++i) {
            expect(std::fabs(run1.end_x[i] - run2.end_x[i]) < 1e-12 &&
                   std::fabs(run1.end_y[i] - run2.end_y[i]) < 1e-12,
                   "Full Layer 1-5 continuous trajectory endpoints are bit-reproducible");
        }

        std::cout << std::fixed << std::setprecision(3)
                  << "  [Layer 1-5 PassengerCar | 3 Key + 1 BG] safe=" << run1.safe_steps << "/8"
                  << " checked_agents=" << run1.occupancies_checked
                  << " min_OBB_clearance=" << run1.min_clearance_m << "m"
                  << " total_P50=" << run1.p50_total_ms << "ms"
                  << " total_P95=" << run1.p95_total_ms << "ms\n";
    }

    std::cout << "--- Scenario 2: Full Layer 1-5 Stack (Articulated TractorSemitrailer, 8 Rolling Steps) ---\n";
    {
        const auto run_truck = runIntersectionStack(VehicleModelSpec::tractorSemitrailer());
        expect(run_truck.safe_steps == 8, "TractorSemitrailer 8/8 steps pass Layer 5 two-body footprint verification");

        std::cout << std::fixed << std::setprecision(3)
                  << "  [Layer 1-5 TractorSemitrailer | 3 Key + 1 BG] safe=" << run_truck.safe_steps << "/8"
                  << " checked_agents=" << run_truck.occupancies_checked
                  << " min_OBB_clearance=" << run_truck.min_clearance_m << "m"
                  << " total_P50=" << run_truck.p50_total_ms << "ms"
                  << " total_P95=" << run_truck.p95_total_ms << "ms\n";
    }

    if (g_failures > 0) {
        std::cerr << "[FAIL] test_m5_closed_loop_decision_to_safety: " << g_failures << " failures\n";
        return 1;
    }
    std::cout << "[PASS] test_m5_closed_loop_decision_to_safety: ALL CHECKS PASSED\n";
    return 0;
}
