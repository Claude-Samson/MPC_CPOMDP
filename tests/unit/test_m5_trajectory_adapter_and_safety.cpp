#include <cmath>
#include <iomanip>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include "adapters/SafetyVerifierAdapter.hpp"
#include "adapters/TrajectoryPlannerAdapter.hpp"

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

    void expectNear(double a, double b, double tol, const std::string& msg) {
        if (!std::isfinite(a) || !std::isfinite(b) || std::fabs(a - b) > tol) {
            std::cerr << "[FAIL] " << msg << " (got " << a << ", expected " << b << ")\n";
            ++g_failures;
        }
    }

    AgentKinematicState makeVehicle(
        int64_t id, double t, double x, double y, double vx, double vy, double yaw,
        double len = 4.6, double wid = 1.9, int lane_id = 0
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
        s.confidence = 0.95;
        return s;
    }

    Trajectory makeCleanStraightTrajectory(double x0, double y0, double v0, int steps = 10, double dt = 0.2) {
        Trajectory tr;
        tr.start_timestamp = 0.0;
        tr.label = "CleanStraight";
        for (int k = 0; k <= steps; ++k) {
            TrajectoryPoint pt;
            pt.t = k * dt;
            pt.x = x0 + v0 * pt.t;
            pt.y = y0;
            pt.v = v0;
            pt.yaw = 0.0;
            pt.trailer_yaw = 0.0;
            pt.a = 0.0;
            pt.kappa = 0.0;
            tr.points.push_back(pt);
        }
        return tr;
    }

    class FailingMockOptimizer final : public ITrajectoryOptimizer {
        public:
            OptimizerOutput optimize(
                const InteractionScene&,
                const BehaviorTrajectoryConstraints&,
                const VehicleModelSpec&,
                const std::vector<PredictedAgentOccupancy>&,
                double,
                double
            ) const override {
                OptimizerOutput out;
                out.converged = false;
                out.message = "Simulated QP solver divergence";
                return out;
            }
    };

    class RecklessMockOptimizer final : public ITrajectoryOptimizer {
        public:
            OptimizerOutput optimize(
                const InteractionScene& scene,
                const BehaviorTrajectoryConstraints&,
                const VehicleModelSpec&,
                const std::vector<PredictedAgentOccupancy>&,
                double horizon_s,
                double dt_s
            ) const override {
                OptimizerOutput out;
                out.converged = true;
                out.message = "Simulated reckless trajectory ignoring stop-line & obstacles";
                const int steps = std::max(1, static_cast<int>(std::round(horizon_s / dt_s)));
                const double v0 = scene.ego.speed().value_or(10.0);
                for (int k = 0; k <= steps; ++k) {
                    TrajectoryPoint pt;
                    pt.t = k * dt_s;
                    pt.x = scene.ego.x + v0 * pt.t + 0.5 * 2.5 * pt.t * pt.t;
                    pt.y = scene.ego.y;
                    pt.v = v0 + 2.5 * pt.t; // Speeds up into stop-line & exceeds speed limit
                    pt.yaw = 0.0;
                    pt.trailer_yaw = 0.0;
                    pt.a = 2.5;
                    pt.kappa = 0.0;
                    out.trajectory.points.push_back(pt);
                }
                return out;
            }
    };

} // namespace

int main() {
    std::cout << "--- Test 1: Exact SAT OBB Geometry & Articulated Footprint Extraction ---\n";
    {
        // Axis-aligned separated boxes: gap = (10 - 2.0) - (0 + 2.0) = 6.0 m
        OrientedBox2D a{0.0, 0.0, 0.0, 4.0, 2.0};
        OrientedBox2D b{10.0, 0.0, 0.0, 4.0, 2.0};
        expect(!obbOverlap(a, b), "Separated boxes do not overlap");
        expectNear(obbMinDistance(a, b), 6.0, 1e-9, "Exact axis-aligned OBB clearance == 6.0m");

        // Overlapping rotated boxes
        OrientedBox2D c{1.5, 0.5, 0.78539816, 4.0, 2.0};
        expect(obbOverlap(a, c), "Overlapping rotated boxes detected by SAT");
        expectNear(obbMinDistance(a, c), 0.0, 1e-9, "Overlapping OBB distance == 0.0");

        // PassengerCar vs TractorSemitrailer footprint extraction
        TrajectoryPoint pt;
        pt.x = 20.0;
        pt.y = 0.0;
        pt.yaw = 0.0;
        pt.trailer_yaw = 0.25; // Articulated trailer swung laterally!
        const auto car_bodies = IndependentSafetyVerifier::extractEgoFootprints(pt, VehicleModelSpec::passengerCar());
        const auto truck_bodies = IndependentSafetyVerifier::extractEgoFootprints(pt, VehicleModelSpec::tractorSemitrailer());
        expect(car_bodies.size() == 1, "PassengerCar has 1 OBB body");
        expect(truck_bodies.size() == 2, "TractorSemitrailer has 2 OBB bodies (tractor + semitrailer)");
        expect(truck_bodies[1].cx < truck_bodies[0].cx - 4.0, "Semitrailer center sits behind tractor");
        expect(std::fabs(truck_bodies[1].cy) > 0.5, "Articulated trailer exhibits lateral off-tracking");
    }

    std::cout << "--- Test 2: Layer 5 IndependentSafetyVerifier Negative Injection (All Violation Types) ---\n";
    {
        SafetyCheckConfig scfg;
        scfg.min_clearance_m = 0.6;
        scfg.min_ttc_s = 1.5;
        IndependentSafetyVerifier verifier(scfg);
        const auto car = VehicleModelSpec::passengerCar();
        const auto truck = VehicleModelSpec::tractorSemitrailer();
        RoadBoundarySpec road{-2.2, 5.7, 15.0};

        // Baseline clean trajectory passes
        const auto clean = makeCleanStraightTrajectory(0.0, 0.0, 10.0);
        const auto rep_clean = verifier.verify(clean, car, road, {});
        expect(rep_clean.safe, "Clean straight trajectory passes Layer 5 verifier");

        // 2a) Non-monotonic timestamps
        Trajectory bad_time = clean;
        bad_time.points[4].t = bad_time.points[3].t;
        expect(verifier.verify(bad_time, car, road, {}).hasViolation(SafetyViolationType::NonMonotonicTime),
               "Catches NonMonotonicTime");

        // 2b) State discontinuity (teleportation jump)
        Trajectory bad_jump = clean;
        bad_jump.points[5].x += 3.0;
        expect(verifier.verify(bad_jump, car, road, {}).hasViolation(SafetyViolationType::StateDiscontinuity),
               "Catches StateDiscontinuity");

        // 2c) Speed limit exceeded
        Trajectory bad_speed = makeCleanStraightTrajectory(0.0, 0.0, 18.0);
        expect(verifier.verify(bad_speed, car, road, {}).hasViolation(SafetyViolationType::SpeedLimitExceeded),
               "Catches SpeedLimitExceeded");

        // 2d) Curvature & accel dynamics limit exceeded
        Trajectory bad_dyn = clean;
        bad_dyn.points[3].kappa = 0.50; // > 0.22
        expect(verifier.verify(bad_dyn, car, road, {}).hasViolation(SafetyViolationType::DynamicsLimitExceeded),
               "Catches DynamicsLimitExceeded (curvature)");

        // 2e) Tractor-semitrailer jackknife articulation bound exceeded
        Trajectory bad_artic = clean;
        bad_artic.points[4].trailer_yaw = 0.95; // > 0.65 rad
        expect(verifier.verify(bad_artic, truck, road, {}).hasViolation(SafetyViolationType::ArticulationLimitExceeded),
               "Catches ArticulationLimitExceeded (jackknife)");

        // 2f) Road boundary exceeded by vehicle corner
        Trajectory bad_road = makeCleanStraightTrajectory(0.0, -1.8, 10.0); // half_w=0.95 -> corner at -2.75 < -2.2
        expect(verifier.verify(bad_road, car, road, {}).hasViolation(SafetyViolationType::RoadBoundaryExceeded),
               "Catches RoadBoundaryExceeded");

        // 2g) Collision / clearance violation against NON-SELECTED background agent
        InteractionScene bg_scene;
        bg_scene.timestamp = 0.0;
        bg_scene.ego = makeVehicle(0, 0.0, 0.0, 0.0, 10.0, 0.0, 0.0);
        // Non-selected stopped vehicle directly ahead at x = 14m (no belief passed!)
        bg_scene.agents.push_back(makeVehicle(99, 0.0, 14.0, 0.0, 0.0, 0.0, 0.0));
        const auto occ_bg = IndependentSafetyVerifier::buildSceneOccupancies(bg_scene, {}, 2.0, 0.2);
        expect(occ_bg.size() == 1 && !occ_bg[0].is_key_interactive,
               "Non-selected agent is preserved in predicted occupancies");
        const auto rep_bg = verifier.verify(clean, car, road, occ_bg);
        expect(!rep_bg.safe, "Trajectory crashing into non-selected agent is rejected");
        expect(rep_bg.hasViolation(SafetyViolationType::OccupancyCollisionOrClearance),
               "Catches OccupancyCollisionOrClearance against non-selected agent");
        expect(rep_bg.hasViolation(SafetyViolationType::LowTTC),
               "Catches LowTTC against closing obstacle");

        // 2h) Unstoppable before yield stop-line
        const auto rep_stop = verifier.verify(clean, car, road, {}, 12.0); // At v=10m/s, d_stop=7.7m, crosses 12m!
        expect(rep_stop.hasViolation(SafetyViolationType::UnstoppableBeforeStopLine),
               "Catches UnstoppableBeforeStopLine");
    }

    std::cout << "--- Test 3: Behavior Adapter, Optimizer Failure Fallback & Safety Rejection Fallback ---\n";
    {
        InteractionScene scene;
        scene.timestamp = 1.0;
        scene.ego = makeVehicle(0, 1.0, 0.0, 0.0, 8.0, 0.0, 0.0);
        scene.conflict_zones.push_back(ConflictZone{1, "box", 24.0, 0.0, 4.0, 4.0, TrafficPriority::Equal});
        scene.agents.push_back(makeVehicle(1, 1.0, 24.0, -14.0, 0.0, 7.0, 1.57079633)); // Crossing vehicle

        DecisionResult dec;
        dec.timestamp = 1.0;
        dec.behavior = EgoBehavior::Yield;
        dec.feasible = true;
        dec.solver_converged = true;

        TrajectoryAdapterConfig acfg;
        acfg.horizon_s = 3.0;
        acfg.dt_s = 0.2;
        acfg.road_bounds = RoadBoundarySpec{-2.2, 5.7, 15.0};

        // 3a) Normal primary kinematic optimizer -> Success + Layer 5 verified safe
        TrajectoryPlannerAdapter normal_adapter(acfg, VehicleModelSpec::passengerCar());
        const auto plan_ok = normal_adapter.planAndVerify(scene, dec);
        expect(plan_ok.status == TrajectoryPlannerStatus::Success, "Normal Yield trajectory succeeds");
        expect(!plan_ok.fallback_triggered, "Normal Yield does not trigger fallback");
        expect(plan_ok.final_safety.safe, "Normal Yield passes Layer 5 safety verifier");
        expect(plan_ok.constraints.yield_stop_line_x_m.has_value(), "Yield sets stop-line constraint");
        expect(plan_ok.final_safety.min_stoppability_margin_m >= -1e-3, "Yield trajectory stays stoppable before stop-line");

        // 3b) Failing optimizer -> deterministic MRM fallback verified safe
        TrajectoryPlannerAdapter fail_adapter(
            acfg, VehicleModelSpec::passengerCar(), std::make_shared<FailingMockOptimizer>()
        );
        const auto plan_fail = fail_adapter.planAndVerify(scene, dec);
        expect(plan_fail.status == TrajectoryPlannerStatus::OptimizerFailedFallbackUsed,
               "Optimizer failure triggers OptimizerFailedFallbackUsed");
        expect(plan_fail.fallback_triggered, "Optimizer failure sets fallback_triggered=true");
        expect(plan_fail.final_safety.safe, "MRM fallback trajectory passes Layer 5 safety verifier");

        // 3c) Unsafe primary optimizer -> Layer 5 rejects & triggers MRM fallback without relaxing epsilon
        TrajectoryPlannerAdapter reckless_adapter(
            acfg, VehicleModelSpec::passengerCar(), std::make_shared<RecklessMockOptimizer>()
        );
        const auto plan_reckless = reckless_adapter.planAndVerify(scene, dec);
        expect(plan_reckless.status == TrajectoryPlannerStatus::SafetyRejectedFallbackUsed,
               "Unsafe primary trajectory triggers SafetyRejectedFallbackUsed");
        expect(!plan_reckless.primary_safety.safe, "Primary reckless trajectory explicitly failed Layer 5");
        expect(plan_reckless.fallback_triggered, "Safety rejection triggers MRM fallback");
        expect(plan_reckless.final_safety.safe, "MRM fallback after safety rejection passes Layer 5");

        std::cout << std::fixed << std::setprecision(3)
                  << "  [Adapter Fallback Verification] "
                  << "Normal=" << toString(plan_ok.status)
                  << " (stop_margin=" << plan_ok.final_safety.min_stoppability_margin_m << "m)"
                  << " | FailOpt=" << toString(plan_fail.status)
                  << " | UnsafeOpt=" << toString(plan_reckless.status) << "\n";
    }

    std::cout << "--- Test 4: PassengerCar & Articulated TractorSemitrailer Swappability ---\n";
    {
        InteractionScene merge_scene;
        merge_scene.timestamp = 0.0;
        merge_scene.ego = makeVehicle(0, 0.0, 0.0, 0.0, 10.0, 0.0, 0.0, 6.2, 2.5);
        merge_scene.road.speed_limit = 15.0;
        merge_scene.agents.push_back(makeVehicle(1, 0.0, 35.0, 0.0, 9.0, 0.0, 0.0)); // Distant lead

        DecisionResult merge_dec;
        merge_dec.behavior = EgoBehavior::Merge;
        merge_dec.feasible = true;

        TrajectoryAdapterConfig acfg;
        acfg.horizon_s = 3.0;
        acfg.dt_s = 0.2;
        acfg.road_bounds = RoadBoundarySpec{-2.2, 5.7, 15.0};

        for (const auto& veh : {VehicleModelSpec::passengerCar(), VehicleModelSpec::tractorSemitrailer()}) {
            TrajectoryPlannerAdapter adapter(acfg, veh);
            const auto res = adapter.planAndVerify(merge_scene, merge_dec);
            expect(res.status == TrajectoryPlannerStatus::Success,
                   std::string(toString(veh.type)) + " Merge trajectory succeeds");
            expect(res.final_safety.safe,
                   std::string(toString(veh.type)) + " Merge passes Layer 5 full-footprint verifier");
            expect(res.trajectory.points.back().y > 0.5,
                   std::string(toString(veh.type)) + " Merge moves laterally toward target lane");
            std::cout << std::fixed << std::setprecision(4)
                      << "  [Vehicle=" << toString(veh.type) << " | Merge] "
                      << "end_y=" << res.trajectory.points.back().y << "m"
                      << " max_kappa=" << res.final_safety.max_curvature_inv_m
                      << " max_artic=" << res.final_safety.max_articulation_rad << "rad"
                      << " road_viol=" << res.final_safety.max_road_boundary_violation_m << "m\n";
        }
    }

    if (g_failures > 0) {
        std::cerr << "[FAIL] test_m5_trajectory_adapter_and_safety: " << g_failures << " failures\n";
        return 1;
    }
    std::cout << "[PASS] test_m5_trajectory_adapter_and_safety: ALL CHECKS PASSED\n";
    return 0;
}
