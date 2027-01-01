#include <cmath>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#include "decision/BehaviorAction.hpp"
#include "interaction/BayesianIntentEstimator.hpp"
#include "interaction/ResponseModel.hpp"

using namespace MPC_POMDP::decision;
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
    int64_t id, double t, double x, double y, double vx, double vy, double yaw,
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
    s.length = 4.6;
    s.width = 1.9;
    s.confidence = 1.0;
    s.priority = prio;
    return s;
}

// ============================================================================
// Test 1: Exhaustive Stochastic Validity Across All Contexts, Actions & dt
// ============================================================================
void testAllConditionalMatricesValidStochastic() {
    std::cout << "--- Test 1: All P(z' | z, a^E, c) Matrices Valid Row-Stochastic ---" << std::endl;
    ResponseTransitionModel model;
    int checked = 0;

    for (InteractionGeometry geom : {
             InteractionGeometry::NonInteractive,
             InteractionGeometry::LeadFollowing,
             InteractionGeometry::AdjacentMerge,
             InteractionGeometry::CrossingConflict,
             InteractionGeometry::OncomingConflict}) {
        for (TrafficPriority prio : {
                 TrafficPriority::Unknown,
                 TrafficPriority::EgoHasPriority,
                 TrafficPriority::AgentHasPriority,
                 TrafficPriority::Equal}) {
            for (double coop : {0.0, 0.5, 1.0}) {
                for (double strength : {0.0, 0.5, 1.0}) {
                    InteractionContext ctx;
                    ctx.geometry = geom;
                    ctx.agent_priority = prio;
                    ctx.agent_cooperativeness = coop;
                    ctx.interaction_strength = strength;

                    for (size_t a_idx = 0; a_idx < kNumEgoBehaviors; ++a_idx) {
                        const auto action = static_cast<EgoBehavior>(a_idx);
                        for (double dt : {0.0, 0.1, 0.2, 0.5, 1.0}) {
                            const auto m_ind = model.computeTransition(dt, action, ctx, PredictionMode::Independent);
                            const auto m_resp = model.computeTransition(dt, action, ctx, PredictionMode::Responsive);
                            expect(m_ind.isValidStochastic(1e-12), "Independent transition row-stochastic");
                            expect(m_resp.isValidStochastic(1e-12), "Responsive transition row-stochastic");
                            ++checked;
                        }
                    }
                }
            }
        }
    }
    std::cout << "  Verified " << checked << " (Independent + Responsive) transition matrix pairs." << std::endl;
}

// ============================================================================
// Test 2: Same Observation, Different Ego Actions -> Interpretable Response Differences
// ============================================================================
void testSameObservationDifferentEgoActions() {
    std::cout << "--- Test 2: Identical Observation Under Different Ego Behaviors ---" << std::endl;

    // Case A: Adjacent Merge geometry
    {
        InteractionScene sc;
        sc.timestamp = 0.2;
        sc.ego = makeVehicle(0, 0.2, 0.0, 0.0, 12.0, 0.0, 0.0);
        sc.road.ego_lane_center_y = 0.0;
        sc.road.lane_width = 3.5;
        sc.agents.push_back(makeVehicle(1, 0.2, 8.0, 3.5, 12.0, 0.0, 0.0, TrafficPriority::Equal));

        BayesianIntentConfig cfg_resp;
        cfg_resp.response_model.prediction_mode = PredictionMode::Responsive;
        BayesianIntentEstimator est_yield(cfg_resp);
        BayesianIntentEstimator est_proceed(cfg_resp);

        BayesianIntentConfig cfg_ind;
        cfg_ind.response_model.prediction_mode = PredictionMode::Independent;
        BayesianIntentEstimator est_ind_y(cfg_ind);
        BayesianIntentEstimator est_ind_p(cfg_ind);

        // Initialize at t=0.0 with identical observation
        InteractionScene sc0 = sc;
        sc0.timestamp = 0.0;
        sc0.ego.timestamp = 0.0;
        sc0.agents[0].timestamp = 0.0;
        est_yield.updateAgent(sc0, 1, EgoBehavior::Yield, 0.8);
        est_proceed.updateAgent(sc0, 1, EgoBehavior::Proceed, 0.8);
        est_ind_y.updateAgent(sc0, 1, EgoBehavior::Yield, 0.8);
        est_ind_p.updateAgent(sc0, 1, EgoBehavior::Proceed, 0.8);

        // Apply IDENTICAL ambiguous early-cue observations (hesitant lateral drift toward ego lane
        // with mild deceleration beside ego) while ego performs Yield vs Proceed
        AgentIntentBelief by, bp, bi_y, bi_p;
        for (int k = 1; k <= 4; ++k) {
            InteractionScene sk = sc;
            sk.frame_id = k;
            sk.timestamp = 0.2 * k;
            sk.ego.timestamp = sk.timestamp;
            sk.agents[0].timestamp = sk.timestamp;
            sk.ego.x = 12.0 * sk.timestamp;
            sk.agents[0].x = 8.0 + 11.2 * sk.timestamp;
            sk.agents[0].y = 3.5 - 0.70 * sk.timestamp;
            sk.agents[0].vx = 11.2;
            sk.agents[0].vy = -0.70;
            sk.agents[0].ax = -0.8;
            sk.agents[0].ay = 0.0;
            sk.agents[0].yaw = -0.065;

            by = est_yield.updateAgent(sk, 1, EgoBehavior::Yield, 0.85);
            bp = est_proceed.updateAgent(sk, 1, EgoBehavior::Proceed, 0.85);
            bi_y = est_ind_y.updateAgent(sk, 1, EgoBehavior::Yield, 0.85);
            bi_p = est_ind_p.updateAgent(sk, 1, EgoBehavior::Proceed, 0.85);
        }

        // Independent mode MUST be strictly invariant to ego action
        for (size_t z = 0; z < kNumManeuverModes; ++z) {
            expectNear(bi_y.mode_probabilities[z], bi_p.mode_probabilities[z], 1e-14,
                       "Independent mode invariant to ego_action");
        }

        // Responsive mode MUST produce interpretable differences under identical observations:
        // Ego Yield -> adjacent car much more likely to Merge than under Ego Proceed
        expect(by.probability(ManeuverMode::Merge) > bp.probability(ManeuverMode::Merge) + 0.08,
               "Merge geometry: Ego Yield raises P(Merge) vs Ego Proceed");
        // Ego Proceed -> cooperative adjacent car much more likely to Yield/Brake than under Ego Yield
        const double p_yield_brake_under_proceed =
            bp.probability(ManeuverMode::Yield) + bp.probability(ManeuverMode::Brake);
        const double p_yield_brake_under_yield =
            by.probability(ManeuverMode::Yield) + by.probability(ManeuverMode::Brake);
        expect(p_yield_brake_under_proceed > p_yield_brake_under_yield + 0.05,
               "Merge geometry: Ego Proceed raises P(Yield+Brake) vs Ego Yield");

        // Counterfactual 1-step prediction from identical state also clearly differentiates actions
        const auto pred_y = est_yield.predictNextBelief(sc0, 1, 0.5, EgoBehavior::Yield, 0.85);
        const auto pred_p = est_proceed.predictNextBelief(sc0, 1, 0.5, EgoBehavior::Proceed, 0.85);
        expect(pred_y[static_cast<size_t>(ManeuverMode::Merge)] >
               pred_p[static_cast<size_t>(ManeuverMode::Merge)] + 0.08,
               "Merge counterfactual predictNextBelief: Yield > Proceed on P(Merge)");
    }

    // Case B: Counterfactual predictNextBelief at CrossingConflict (Cooperative vs Assertive)
    {
        InteractionScene sc;
        sc.timestamp = 0.0;
        sc.ego = makeVehicle(0, 0.0, 0.0, 0.0, 8.0, 0.0, 0.0);
        ConflictZone cz;
        cz.center_x = 20.0; cz.center_y = 0.0; cz.half_length_x = 6.0; cz.half_width_y = 6.0;
        sc.conflict_zones.push_back(cz);
        sc.agents.push_back(makeVehicle(2, 0.0, 20.0, -15.0, 0.0, 8.0, 1.5707963, TrafficPriority::Equal));

        BayesianIntentConfig cfg;
        cfg.response_model.prediction_mode = PredictionMode::Responsive;
        BayesianIntentEstimator est(cfg);
        est.updateAgent(sc, 2, EgoBehavior::Keep, 0.8);

        const auto p_if_ego_yield = est.predictNextBelief(sc, 2, 0.5, EgoBehavior::Yield, 0.8);
        const auto p_if_ego_proceed_coop = est.predictNextBelief(sc, 2, 0.5, EgoBehavior::Proceed, 0.85);
        const auto p_if_ego_proceed_assert = est.predictNextBelief(sc, 2, 0.5, EgoBehavior::Proceed, 0.10);

        const size_t i_acc = static_cast<size_t>(ManeuverMode::Accelerate);
        const size_t i_yld = static_cast<size_t>(ManeuverMode::Yield);

        expect(p_if_ego_yield[i_acc] > p_if_ego_proceed_coop[i_acc] + 0.05,
               "Crossing: Ego Yield raises oncoming P(Accelerate) vs Ego Proceed (coop)");
        expect(p_if_ego_proceed_coop[i_yld] > p_if_ego_yield[i_yld] + 0.08,
               "Crossing: Ego Proceed raises cooperative oncoming P(Yield) vs Ego Yield");
        expect(p_if_ego_proceed_assert[i_acc] > p_if_ego_proceed_coop[i_acc] + 0.05,
               "Crossing: Assertive agent maintains higher P(Accelerate) than cooperative agent under Ego Proceed");
    }
}

// ============================================================================
// Test 3: Mode-Switching Hysteresis Suppresses Chatter Without Blocking True Switches
// ============================================================================
void testModeHysteresisAntiChatterAndResponsiveness() {
    std::cout << "--- Test 3: ModeHysteresisFilter Anti-Chatter & Emergency Responsiveness ---" << std::endl;
    ModeHysteresisConfig h_cfg;
    h_cfg.enabled = true;
    h_cfg.switch_margin = 0.12;
    h_cfg.min_switch_prob = 0.40;
    h_cfg.min_confirm_frames = 2;
    h_cfg.emergency_override_prob = 0.80;

    ModeHysteresisFilter hyst(h_cfg);
    ModeHysteresisConfig raw_cfg = h_cfg;
    raw_cfg.enabled = false;
    ModeHysteresisFilter raw(raw_cfg);

    // Phase 1: 12 frames of noisy oscillation around 0.48 vs 0.52 between KeepLane and Brake
    for (int k = 0; k < 12; ++k) {
        std::vector<double> p(kNumManeuverModes, 0.0);
        if (k % 2 == 0) {
            p[static_cast<size_t>(ManeuverMode::KeepLane)] = 0.52;
            p[static_cast<size_t>(ManeuverMode::Brake)] = 0.48;
        } else {
            p[static_cast<size_t>(ManeuverMode::KeepLane)] = 0.48;
            p[static_cast<size_t>(ManeuverMode::Brake)] = 0.52;
        }
        raw.update(p);
        hyst.update(p);
    }

    expect(raw.switchCount() == 11, "Raw MAP chatters 11 times on 0.48/0.52 oscillation");
    expect(hyst.switchCount() == 0, "Hysteresis has 0 spurious switches on 0.48/0.52 oscillation");
    expect(hyst.activeMode() == ManeuverMode::KeepLane, "Hysteresis stays stably in KeepLane");

    // Phase 2: Sustained genuine maneuver change (Merge = 0.62, KeepLane = 0.30) -> switches in 2 frames
    std::vector<double> p_merge(kNumManeuverModes, 0.02);
    p_merge[static_cast<size_t>(ManeuverMode::Merge)] = 0.62;
    p_merge[static_cast<size_t>(ManeuverMode::KeepLane)] = 0.30;
    hyst.update(p_merge);
    expect(hyst.activeMode() == ManeuverMode::KeepLane, "Frame 1 of moderate Merge awaits confirmation");
    hyst.update(p_merge);
    expect(hyst.activeMode() == ManeuverMode::Merge, "Frame 2 of sustained Merge switches cleanly");
    expect(hyst.switchCount() == 1, "Switch count == 1 after genuine Merge");

    // Phase 3: High-confidence emergency hard braking (Brake = 0.88) -> switches immediately (0 dwell lag!)
    std::vector<double> p_emerg(kNumManeuverModes, 0.02);
    p_emerg[static_cast<size_t>(ManeuverMode::Brake)] = 0.88;
    p_emerg[static_cast<size_t>(ManeuverMode::Merge)] = 0.04;
    hyst.update(p_emerg);
    expect(hyst.activeMode() == ManeuverMode::Brake, "Emergency override switches immediately to Brake");
    expect(hyst.switchCount() == 2, "Switch count == 2 after emergency Brake");
}

} // namespace

int main() {
    testAllConditionalMatricesValidStochastic();
    testSameObservationDifferentEgoActions();
    testModeHysteresisAntiChatterAndResponsiveness();

    if (g_failures == 0) {
        std::cout << "[PASS] test_m2_response_model_and_hysteresis: ALL CHECKS PASSED" << std::endl;
        return 0;
    }
    std::cerr << "[FAIL] test_m2_response_model_and_hysteresis: " << g_failures << " failures" << std::endl;
    return 1;
}
