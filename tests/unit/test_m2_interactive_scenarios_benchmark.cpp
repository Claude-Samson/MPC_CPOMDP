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

struct ScenarioStep {
    InteractionScene scene;
    EgoBehavior ego_action = EgoBehavior::Keep;
    ManeuverMode true_agent_mode = ManeuverMode::KeepLane;
};

struct BaselineMetrics {
    double mean_pred_nll = 0.0;
    double mean_pred_brier = 0.0;
    double mean_ade_m = 0.0;
    double mean_fde_m = 0.0;
    int raw_switches = 0;
    int hyst_switches = 0;
};

struct ComparisonReport {
    BaselineMetrics cv;
    BaselineMetrics independent;
    BaselineMetrics responsive;
};

// Evaluates 1-step-ahead predictive intent NLL / Brier AND 1.0s trajectory ADE / FDE
// comparing: (1) Constant-Velocity, (2) Independent Multi-Modal, (3) Responsive Multi-Modal.
ComparisonReport evaluateScenario(
    const std::string& name,
    const std::vector<ScenarioStep>& steps,
    const int64_t target_id,
    const double agent_cooperativeness,
    const size_t eval_start_idx,
    const size_t eval_end_idx,
    const double dt
) {
    BayesianIntentConfig cfg_ind;
    cfg_ind.response_model.prediction_mode = PredictionMode::Independent;
    BayesianIntentEstimator est_ind(cfg_ind);

    BayesianIntentConfig cfg_resp;
    cfg_resp.response_model.prediction_mode = PredictionMode::Responsive;
    BayesianIntentEstimator est_resp(cfg_resp);

    ComparisonReport rep;
    int intent_count = 0;
    int traj_count = 0;
    const int horizon_steps = 5; // 1.0s at dt=0.2s

    ManeuverMode prev_raw_resp = ManeuverMode::KeepLane;
    bool have_prev_raw = false;

    for (size_t k = 0; k < steps.size(); ++k) {
        const auto& st = steps[k];
        const auto b_ind = est_ind.updateAgent(st.scene, target_id, st.ego_action, agent_cooperativeness);
        const auto b_resp = est_resp.updateAgent(st.scene, target_id, st.ego_action, agent_cooperativeness);

        expect(b_ind.isValidProbabilityVector(1e-9), name + " independent belief normalized");
        expect(b_resp.isValidProbabilityVector(1e-9), name + " responsive belief normalized");

        if (have_prev_raw && b_resp.mapMode() != prev_raw_resp) {
            ++rep.responsive.raw_switches;
        }
        prev_raw_resp = b_resp.mapMode();
        have_prev_raw = true;
        rep.responsive.hyst_switches = b_resp.mode_switch_count;

        // Evaluate 1-step-ahead predicted belief against next frame's ground-truth intent!
        if (k >= eval_start_idx && k < eval_end_idx && k + 1 < steps.size()) {
            const ManeuverMode next_truth = steps[k + 1].true_agent_mode;

            AgentIntentBelief pred_ind_b;
            pred_ind_b.mode_probabilities = est_ind.predictNextBelief(
                st.scene, target_id, dt, st.ego_action, agent_cooperativeness
            );
            AgentIntentBelief pred_resp_b;
            pred_resp_b.mode_probabilities = est_resp.predictNextBelief(
                st.scene, target_id, dt, st.ego_action, agent_cooperativeness
            );
            // Constant-velocity baseline always predicts KeepLane=1.0
            AgentIntentBelief cv_b;
            cv_b.mode_probabilities.assign(kNumManeuverModes, 0.0);
            cv_b.mode_probabilities[static_cast<size_t>(ManeuverMode::KeepLane)] = 1.0;

            rep.cv.mean_pred_nll += computeIntentNLL(cv_b, next_truth, 1e-3);
            rep.cv.mean_pred_brier += computeIntentBrierScore(cv_b, next_truth);

            rep.independent.mean_pred_nll += computeIntentNLL(pred_ind_b, next_truth);
            rep.independent.mean_pred_brier += computeIntentBrierScore(pred_ind_b, next_truth);

            rep.responsive.mean_pred_nll += computeIntentNLL(pred_resp_b, next_truth);
            rep.responsive.mean_pred_brier += computeIntentBrierScore(pred_resp_b, next_truth);
            ++intent_count;

            // Trajectory rollout comparison over horizon_steps (1.0s)
            if (k + static_cast<size_t>(horizon_steps) < steps.size()) {
                const auto* ag = st.scene.findAgent(target_id);
                if (ag && ag->hasCompleteKinematics()) {
                    const double H_s = static_cast<double>(horizon_steps) * dt;
                    const auto tr_cv = predictConstantVelocityTrajectory(*ag, H_s, dt);
                    const auto tr_ind = predictBeliefWeightedTrajectory(st.scene, *ag, pred_ind_b.mode_probabilities, H_s, dt);
                    const auto tr_resp = predictBeliefWeightedTrajectory(st.scene, *ag, pred_resp_b.mode_probabilities, H_s, dt);

                    auto accumTrajErr = [&](const std::vector<PredictedPoint2D>& tr, BaselineMetrics& m) {
                        double ade = 0.0;
                        double fde = 0.0;
                        for (int h = 0; h < horizon_steps; ++h) {
                            const auto* gt = steps[k + 1 + static_cast<size_t>(h)].scene.findAgent(target_id);
                            const double err = std::hypot(tr[static_cast<size_t>(h)].x - gt->x,
                                                          tr[static_cast<size_t>(h)].y - gt->y);
                            ade += err;
                            if (h == horizon_steps - 1) fde = err;
                        }
                        m.mean_ade_m += ade / static_cast<double>(horizon_steps);
                        m.mean_fde_m += fde;
                    };

                    accumTrajErr(tr_cv, rep.cv);
                    accumTrajErr(tr_ind, rep.independent);
                    accumTrajErr(tr_resp, rep.responsive);
                    ++traj_count;
                }
            }
        }
    }

    if (intent_count > 0) {
        rep.cv.mean_pred_nll /= intent_count;
        rep.cv.mean_pred_brier /= intent_count;
        rep.independent.mean_pred_nll /= intent_count;
        rep.independent.mean_pred_brier /= intent_count;
        rep.responsive.mean_pred_nll /= intent_count;
        rep.responsive.mean_pred_brier /= intent_count;
    }
    if (traj_count > 0) {
        rep.cv.mean_ade_m /= traj_count; rep.cv.mean_fde_m /= traj_count;
        rep.independent.mean_ade_m /= traj_count; rep.independent.mean_fde_m /= traj_count;
        rep.responsive.mean_ade_m /= traj_count; rep.responsive.mean_fde_m /= traj_count;
    }

    std::cout << std::fixed << std::setprecision(4)
              << "  [" << name << "]\n"
              << "    CV         : NLL=" << rep.cv.mean_pred_nll << " Brier=" << rep.cv.mean_pred_brier
              << " ADE=" << rep.cv.mean_ade_m << "m FDE=" << rep.cv.mean_fde_m << "m\n"
              << "    Independent: NLL=" << rep.independent.mean_pred_nll << " Brier=" << rep.independent.mean_pred_brier
              << " ADE=" << rep.independent.mean_ade_m << "m FDE=" << rep.independent.mean_fde_m << "m\n"
              << "    Responsive : NLL=" << rep.responsive.mean_pred_nll << " Brier=" << rep.responsive.mean_pred_brier
              << " ADE=" << rep.responsive.mean_ade_m << "m FDE=" << rep.responsive.mean_fde_m << "m"
              << " (switches raw=" << rep.responsive.raw_switches << ", hyst=" << rep.responsive.hyst_switches << ")"
              << std::endl;
    return rep;
}

// ============================================================================
// Scenario 1: Two-Agent Lane Merge (Ego Yields Gap -> Adjacent Car Smoothly Merges)
// ============================================================================
void testTwoAgentLaneMerge() {
    std::cout << "--- Scenario 1: Two-Agent Lane Merge ---" << std::endl;
    const double dt = 0.2;
    std::vector<ScenarioStep> steps;
    double ego_x = 0.0, ego_v = 12.0;
    double ag_x = 10.0, ag_y = 3.5, ag_vx = 12.0;

    // Smooth S-curve merge over frames 6..20 (3.0s duration) into ego lane center y=0
    constexpr double kPi = 3.14159265358979323846;
    for (int k = 0; k < 26; ++k) {
        const double t = k * dt;
        const EgoBehavior ego_act = (k < 4) ? EgoBehavior::Keep : EgoBehavior::Yield;
        const bool merging = (k >= 6 && k <= 20);

        double ag_vy = 0.0;
        double ag_yaw = 0.0;
        if (merging) {
            const double tau = static_cast<double>(k - 6) / 14.0; // in [0, 1]
            // y(tau) = 3.5 * 0.5 * (1 + cos(pi * tau)), dy/dt = -3.5 * (pi / (2 * 2.8)) * sin(pi * tau)
            ag_y = 1.75 * (1.0 + std::cos(kPi * tau));
            ag_vy = -1.75 * (kPi / 2.8) * std::sin(kPi * tau);
            ag_yaw = std::atan2(ag_vy, ag_vx);
        } else if (k > 20) {
            ag_y = 0.0;
            ag_vy = 0.0;
            ag_yaw = 0.0;
        }

        if (k > 0) {
            if (ego_act == EgoBehavior::Yield) ego_v = std::max(8.0, ego_v - 1.5 * dt);
            ego_x += ego_v * dt;
            ag_x += ag_vx * dt;
        }

        ScenarioStep st;
        st.ego_action = ego_act;
        st.true_agent_mode = merging ? ManeuverMode::Merge : ManeuverMode::KeepLane;
        st.scene.frame_id = k;
        st.scene.timestamp = t;
        st.scene.ego = makeVehicle(0, t, ego_x, 0.0, ego_v, 0.0, 0.0);
        st.scene.agents.push_back(makeVehicle(1, t, ag_x, ag_y, ag_vx, ag_vy, ag_yaw));
        steps.push_back(st);
    }

    const auto rep = evaluateScenario("Two-Agent Merge", steps, 1, 0.6, 4, 20, dt);
    expect(rep.responsive.mean_pred_nll < rep.independent.mean_pred_nll,
           "Merge: Responsive NLL strictly better than Independent");
    expect(rep.responsive.mean_pred_brier < rep.independent.mean_pred_brier,
           "Merge: Responsive Brier strictly better than Independent");
    expect(rep.responsive.mean_ade_m < rep.cv.mean_ade_m,
           "Merge: Responsive ADE strictly better than Constant-Velocity");
    expect(rep.responsive.mean_ade_m < rep.independent.mean_ade_m,
           "Merge: Responsive ADE strictly better than Independent");
}

// ============================================================================
// Scenario 2: Unprotected Left Turn (Ego Proceeds -> Cooperative Oncoming Yields)
// ============================================================================
void testUnprotectedLeftTurn() {
    std::cout << "--- Scenario 2: Unprotected Left Turn (Cooperative Oncoming Yields) ---" << std::endl;
    const double dt = 0.2;
    std::vector<ScenarioStep> steps;

    ConflictZone cz;
    cz.zone_id = 1; cz.center_x = 22.0; cz.center_y = 0.0; cz.half_length_x = 6.0; cz.half_width_y = 6.0;

    double ego_x = 0.0, ego_v = 7.0;
    double opp_x = 46.0, opp_v = 10.0; // Approaching head-on (yaw = pi)

    for (int k = 0; k < 24; ++k) {
        const double t = k * dt;
        const EgoBehavior ego_act = (k < 4) ? EgoBehavior::Keep : EgoBehavior::Proceed;
        const bool yielding = (k >= 6);
        const double opp_a = yielding ? -2.0 : 0.0;
        if (k > 0) {
            ego_x += ego_v * dt;
            opp_v = std::max(0.5, opp_v + opp_a * dt);
            opp_x -= opp_v * dt;
        }

        ScenarioStep st;
        st.ego_action = ego_act;
        st.true_agent_mode = yielding ? ManeuverMode::Yield : ManeuverMode::KeepLane;
        st.scene.frame_id = k;
        st.scene.timestamp = t;
        st.scene.conflict_zones.push_back(cz);
        st.scene.ego = makeVehicle(0, t, ego_x, 0.0, ego_v, 0.0, 0.0);
        st.scene.agents.push_back(makeVehicle(2, t, opp_x, 0.0, -opp_v, 0.0, 3.14159265, TrafficPriority::Equal));
        steps.push_back(st);
    }

    const auto rep = evaluateScenario("Unprotected Left Turn", steps, 2, 0.85, 5, 18, dt);
    expect(rep.responsive.mean_pred_nll < rep.independent.mean_pred_nll,
           "Left Turn: Responsive NLL strictly better than Independent");
    expect(rep.responsive.mean_pred_brier < rep.independent.mean_pred_brier,
           "Left Turn: Responsive Brier strictly better than Independent");
    expect(rep.responsive.mean_ade_m < rep.cv.mean_ade_m,
           "Left Turn: Responsive ADE strictly better than Constant-Velocity");
}

// ============================================================================
// Scenario 3: Assertive Oncoming Push-Through (Priority Agent Accelerates)
// ============================================================================
void testOncomingPushThrough() {
    std::cout << "--- Scenario 3: Assertive Oncoming Push-Through ---" << std::endl;
    const double dt = 0.2;
    std::vector<ScenarioStep> steps;

    ConflictZone cz;
    cz.zone_id = 1; cz.center_x = 25.0; cz.center_y = 0.0; cz.half_length_x = 6.0; cz.half_width_y = 6.0;

    double ego_x = 0.0, ego_v = 7.0;
    double opp_x = 52.0, opp_v = 9.0;

    for (int k = 0; k < 22; ++k) {
        const double t = k * dt;
        // Ego yields (or tentatively proceeds) against an assertive priority oncoming car that accelerates through!
        const EgoBehavior ego_act = (k < 4) ? EgoBehavior::Keep : EgoBehavior::Yield;
        const bool pushing = (k >= 5);
        const double opp_a = pushing ? 2.2 : 0.0;
        if (k > 0) {
            if (ego_act == EgoBehavior::Yield) ego_v = std::max(0.0, ego_v - 2.0 * dt);
            ego_x += ego_v * dt;
            opp_v = std::min(18.0, opp_v + opp_a * dt);
            opp_x -= opp_v * dt;
        }

        ScenarioStep st;
        st.ego_action = ego_act;
        st.true_agent_mode = pushing ? ManeuverMode::Accelerate : ManeuverMode::KeepLane;
        st.scene.frame_id = k;
        st.scene.timestamp = t;
        st.scene.conflict_zones.push_back(cz);
        st.scene.ego = makeVehicle(0, t, ego_x, 0.0, ego_v, 0.0, 0.0);
        st.scene.agents.push_back(makeVehicle(3, t, opp_x, 0.0, -opp_v, 0.0, 3.14159265, TrafficPriority::AgentHasPriority));
        steps.push_back(st);
    }

    const auto rep = evaluateScenario("Oncoming Push-Through", steps, 3, 0.1, 4, 16, dt);
    expect(rep.responsive.mean_pred_nll < rep.independent.mean_pred_nll,
           "Oncoming Push: Responsive NLL strictly better than Independent");
    expect(rep.responsive.mean_pred_brier < rep.independent.mean_pred_brier,
           "Oncoming Push: Responsive Brier strictly better than Independent");
    expect(rep.responsive.mean_ade_m < rep.cv.mean_ade_m,
           "Oncoming Push: Responsive ADE strictly better than Constant-Velocity");
}

// ============================================================================
// Scenario 4: Car-Following & Sudden Braking Under Noisy Jitter
// ============================================================================
void testCarFollowingSuddenBrakingWithHysteresis() {
    std::cout << "--- Scenario 4: Car-Following & Sudden Braking (With Hysteresis) ---" << std::endl;
    const double dt = 0.2;
    std::vector<ScenarioStep> steps;

    double ego_x = 0.0, ego_v = 12.0;
    double lead_x = 22.0, lead_v = 12.0;

    for (int k = 0; k < 24; ++k) {
        const double t = k * dt;
        const bool braking = (k >= 10);
        // Add deterministic alternating mild accel jitter during cruising to stress chatter immunity
        const double jitter = (!braking) ? ((k % 2 == 0) ? 0.5 : -0.5) : 0.0;
        const double lead_a = (braking ? -3.5 : 0.0) + jitter;
        const EgoBehavior ego_act = braking ? EgoBehavior::Follow : EgoBehavior::Keep;
        if (k > 0) {
            ego_x += ego_v * dt;
            lead_v = std::max(0.5, lead_v + lead_a * dt);
            lead_x += lead_v * dt;
        }

        ScenarioStep st;
        st.ego_action = ego_act;
        st.true_agent_mode = braking ? ManeuverMode::Brake : ManeuverMode::KeepLane;
        st.scene.frame_id = k;
        st.scene.timestamp = t;
        st.scene.ego = makeVehicle(0, t, ego_x, 0.0, ego_v, 0.0, 0.0);
        auto lead = makeVehicle(4, t, lead_x, 0.0, lead_v, 0.0, 0.0);
        lead.ax = lead_a;
        lead.ay = 0.0;
        st.scene.agents.push_back(lead);
        steps.push_back(st);
    }

    const auto rep = evaluateScenario("Follow & Sudden Brake", steps, 4, 0.5, 10, 18, dt);
    expect(rep.responsive.mean_ade_m < rep.cv.mean_ade_m,
           "Follow+Brake: Responsive ADE strictly better than Constant-Velocity");
    expect(rep.responsive.mean_pred_nll < rep.cv.mean_pred_nll,
           "Follow+Brake: Responsive NLL strictly better than Constant-Velocity");
    expect(rep.responsive.hyst_switches <= 1,
           "Follow+Brake: Hysteresis transitions cleanly once (KeepLane -> Brake) without chatter");
}

} // namespace

int main() {
    testTwoAgentLaneMerge();
    testUnprotectedLeftTurn();
    testOncomingPushThrough();
    testCarFollowingSuddenBrakingWithHysteresis();

    if (g_failures == 0) {
        std::cout << "[PASS] test_m2_interactive_scenarios_benchmark: ALL CHECKS PASSED" << std::endl;
        return 0;
    }
    std::cerr << "[FAIL] test_m2_interactive_scenarios_benchmark: " << g_failures << " failures" << std::endl;
    return 1;
}
