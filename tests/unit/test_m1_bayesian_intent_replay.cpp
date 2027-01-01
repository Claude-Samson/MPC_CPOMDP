#include <cmath>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#include "interaction/BayesianIntentEstimator.hpp"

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
    double conf = 1.0, TrafficPriority prio = TrafficPriority::Equal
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
    s.confidence = conf;
    s.priority = prio;
    return s;
}

// ============================================================================
// Scenario 1: Lead Vehicle Braking (KeepLane -> Hard Brake)
// ============================================================================
void testScenarioLeadVehicleBraking() {
    std::cout << "--- Scenario 1: Lead Vehicle Braking Replay ---" << std::endl;
    const double dt = 0.2;
    std::vector<InteractionScene> frames;

    double ego_x = 0.0;
    double lead_x = 22.0;
    double lead_v = 12.0;

    for (int k = 0; k < 25; ++k) {
        const double t = static_cast<double>(k) * dt;
        // First 10 frames (0..1.8s): steady cruising at 12 m/s; then hard braking at -3.5 m/s^2
        const double lead_a = (k < 10) ? 0.0 : -3.5;
        if (k > 0) {
            ego_x += 12.0 * dt;
            lead_v = std::max(0.5, lead_v + lead_a * dt);
            lead_x += lead_v * dt;
        }

        InteractionScene sc;
        sc.frame_id = k;
        sc.timestamp = t;
        sc.road.ego_lane_center_y = 0.0;
        sc.ego = makeVehicle(0, t, ego_x, 0.0, 12.0, 0.0, 0.0);
        sc.agents.push_back(makeVehicle(10, t, lead_x, 0.0, lead_v, 0.0, 0.0));
        frames.push_back(sc);
    }

    AgentSelectionConfig sel_cfg;
    sel_cfg.top_k = 1;
    const auto trace1 = runDeterministicReplay(frames, sel_cfg);
    const auto trace2 = runDeterministicReplay(frames, sel_cfg);

    expect(trace1.size() == frames.size(), "Lead braking trace length matches");

    // Verify bit-for-bit deterministic replay & strict normalization every frame
    for (size_t k = 0; k < trace1.size(); ++k) {
        expect(trace1[k].selected_agent_ids.size() == 1 && trace1[k].selected_agent_ids[0] == 10,
               "Lead braking selects agent 10 at frame " + std::to_string(k));
        const auto& b1 = trace1[k].beliefs[0];
        const auto& b2 = trace2[k].beliefs[0];
        expect(b1.valid && b1.isValidProbabilityVector(1e-9), "Lead braking belief valid & normalized");
        for (size_t z = 0; z < kNumManeuverModes; ++z) {
            expectNear(b1.mode_probabilities[z], b2.mode_probabilities[z], 1e-15, "Lead braking replay exact");
        }
    }

    // Before braking (frame 9): MAP mode MUST be KeepLane
    expect(trace1[9].beliefs[0].mapMode() == ManeuverMode::KeepLane,
           "Lead braking frame 9 MAP == KeepLane");
    expect(trace1[9].beliefs[0].probability(ManeuverMode::KeepLane) > 0.7,
           "Lead braking frame 9 P(KeepLane) > 0.7");

    // After braking onset (frame 14, 0.8s into braking): MAP mode MUST switch to Brake!
    expect(trace1[14].beliefs[0].mapMode() == ManeuverMode::Brake,
           "Lead braking frame 14 MAP == Brake");
    expect(trace1[18].beliefs[0].probability(ManeuverMode::Brake) > 0.8,
           "Lead braking frame 18 P(Brake) > 0.8");
    expect(computeIntentBrierScore(trace1[18].beliefs[0], ManeuverMode::Brake) < 0.08,
           "Lead braking frame 18 Brier score < 0.08");
}

// ============================================================================
// Scenario 2: Adjacent Vehicle Cut-in (KeepLane -> Merge)
// ============================================================================
void testScenarioAdjacentCutIn() {
    std::cout << "--- Scenario 2: Adjacent Vehicle Cut-In Replay ---" << std::endl;
    const double dt = 0.2;
    std::vector<InteractionScene> frames;

    double ego_x = 0.0;
    double ag_x = 12.0;
    double ag_y = 3.5; // Left adjacent lane

    for (int k = 0; k < 20; ++k) {
        const double t = static_cast<double>(k) * dt;
        // Frames 0..5: steady parallel driving; Frames 6..19: lateral cut-in toward y=0 at vy=-1.2 m/s, yaw=-0.10 rad
        const double vy = (k < 6) ? 0.0 : -1.2;
        const double yaw = (k < 6) ? 0.0 : -0.10;
        if (k > 0) {
            ego_x += 12.0 * dt;
            ag_x += 12.0 * dt;
            ag_y = std::max(0.0, ag_y + vy * dt);
        }

        InteractionScene sc;
        sc.frame_id = k;
        sc.timestamp = t;
        sc.road.ego_lane_center_y = 0.0;
        sc.ego = makeVehicle(0, t, ego_x, 0.0, 12.0, 0.0, 0.0);
        sc.agents.push_back(makeVehicle(20, t, ag_x, ag_y, 12.0, vy, yaw));
        frames.push_back(sc);
    }

    AgentSelectionConfig sel_cfg;
    sel_cfg.top_k = 1;
    const auto trace = runDeterministicReplay(frames, sel_cfg);

    for (size_t k = 0; k < trace.size(); ++k) {
        expect(!trace[k].beliefs.empty() && trace[k].beliefs[0].isValidProbabilityVector(1e-9),
               "Cut-in belief normalized at frame " + std::to_string(k));
    }

    expect(trace[5].beliefs[0].mapMode() == ManeuverMode::KeepLane, "Cut-in frame 5 MAP == KeepLane");
    expect(trace[11].beliefs[0].mapMode() == ManeuverMode::Merge, "Cut-in frame 11 MAP == Merge");
    expect(trace[13].beliefs[0].probability(ManeuverMode::Merge) > 0.75, "Cut-in frame 13 P(Merge) > 0.75");
}

// ============================================================================
// Scenario 3: Intersection Cross-Traffic Yielding
// ============================================================================
void testScenarioIntersectionYielding() {
    std::cout << "--- Scenario 3: Intersection Cross-Traffic Yielding Replay ---" << std::endl;
    const double dt = 0.2;
    std::vector<InteractionScene> frames;

    ConflictZone cz;
    cz.zone_id = 1;
    cz.label = "four_way_box";
    cz.center_x = 30.0;
    cz.center_y = 0.0;
    cz.half_length_x = 6.0;
    cz.half_width_y = 6.0;

    double ego_x = 0.0;
    double cross_y = -24.0;
    double cross_vy = 8.0; // Moving in +y direction (yaw = +pi/2) toward intersection box at (30, 0)

    for (int k = 0; k < 22; ++k) {
        const double t = static_cast<double>(k) * dt;
        // Frames 0..4: cruising toward intersection; Frames 5..21: decelerating (-1.8 m/s^2) to yield before box
        const double ay = (k < 5) ? 0.0 : -1.8;
        if (k > 0) {
            ego_x += 9.0 * dt;
            cross_vy = std::max(0.5, cross_vy + ay * dt);
            cross_y += cross_vy * dt;
        }

        InteractionScene sc;
        sc.frame_id = k;
        sc.timestamp = t;
        sc.road.ego_lane_center_y = 0.0;
        sc.conflict_zones.push_back(cz);
        sc.ego = makeVehicle(0, t, ego_x, 0.0, 9.0, 0.0, 0.0);
        sc.agents.push_back(makeVehicle(30, t, 30.0, cross_y, 0.0, cross_vy, 1.5707963));
        frames.push_back(sc);
    }

    AgentSelectionConfig sel_cfg;
    sel_cfg.top_k = 1;
    const auto trace = runDeterministicReplay(frames, sel_cfg);

    for (size_t k = 0; k < trace.size(); ++k) {
        expect(trace[k].selected_agent_ids.size() == 1 && trace[k].selected_agent_ids[0] == 30,
               "Intersection selects crossing agent 30 at frame " + std::to_string(k));
        const auto& b = trace[k].beliefs[0];
        expect(b.valid && b.isValidProbabilityVector(1e-9), "Intersection belief valid & normalized");
        // Crucial check: perpendicular crossing traffic must NOT be misclassified as Merge!
        expect(b.probability(ManeuverMode::Merge) < 0.05,
               "Cross-traffic P(Merge) stays < 0.05 at frame " + std::to_string(k));
    }

    expect(trace[14].beliefs[0].mapMode() == ManeuverMode::Yield,
           "Intersection yielding frame 14 MAP == Yield");
    expect(trace[16].beliefs[0].probability(ManeuverMode::Yield) > 0.70,
           "Intersection yielding frame 16 P(Yield) > 0.70");
}

// ============================================================================
// Scenario 4: Missing, Stale, Low-Confidence, Expiration, & Zero-Likelihood Handling
// ============================================================================
void testDegradedObservationHandling() {
    std::cout << "--- Scenario 4: Missing / Stale / Low-Confidence / Zero-Likelihood Handling ---" << std::endl;
    BayesianIntentConfig cfg;
    cfg.max_stale_age_s = 0.5;
    cfg.max_missing_duration_s = 1.0;
    cfg.min_confidence = 0.2;
    cfg.full_confidence = 0.7;
    BayesianIntentEstimator est(cfg);

    // Frame 0 & 1: Establish strong Brake belief
    for (int k = 0; k < 5; ++k) {
        InteractionScene sc;
        sc.frame_id = k;
        sc.timestamp = 0.2 * static_cast<double>(k);
        sc.ego = makeVehicle(0, sc.timestamp, 0.0, 0.0, 12.0, 0.0, 0.0);
        auto a = makeVehicle(50, sc.timestamp, 20.0, 0.0, 10.0 - 0.7 * k, 0.0, 0.0);
        a.ax = -3.5;
        a.ay = 0.0;
        sc.agents.push_back(a);
        const auto b = est.updateAgent(sc, 50);
        expect(b.valid && b.isValidProbabilityVector(1e-9), "Degraded setup valid");
    }

    const auto b_before = *est.getBelief(50);
    expect(b_before.mapMode() == ManeuverMode::Brake, "Established Brake belief before degradation");

    // 4.1 Low-confidence contradictory observation (Accelerate, conf=0.3) -> tempered, should NOT instantly flip!
    {
        InteractionScene sc;
        sc.frame_id = 5;
        sc.timestamp = 1.0;
        sc.ego = makeVehicle(0, 1.0, 0.0, 0.0, 12.0, 0.0, 0.0);
        auto noisy = makeVehicle(50, 1.0, 20.0, 0.0, 7.5, 0.0, 0.0, 0.3);
        noisy.ax = 2.0;
        noisy.ay = 0.0;
        sc.agents.push_back(noisy);

        const auto b_low = est.updateAgent(sc, 50);
        expect(b_low.valid && b_low.isValidProbabilityVector(1e-9), "LowConfidence belief valid & normalized");
        expect(b_low.last_outcome == BeliefUpdateOutcome::LowConfidenceTempered, "Outcome == LowConfidenceTempered");
        expect(b_low.mapMode() == ManeuverMode::Brake, "Single low-conf spike does not flip Brake");
    }

    // 4.2 Stale observation (agent timestamp 0.2 while scene is 1.2 -> age 1.0s > 0.5s) -> prediction-only
    {
        InteractionScene sc;
        sc.frame_id = 6;
        sc.timestamp = 1.2;
        sc.ego = makeVehicle(0, 1.2, 0.0, 0.0, 12.0, 0.0, 0.0);
        sc.agents.push_back(makeVehicle(50, 0.2, 20.0, 0.0, 12.0, 0.0, 0.0));

        const auto b_stale = est.updateAgent(sc, 50);
        expect(b_stale.valid && b_stale.isValidProbabilityVector(1e-9), "Stale belief remains normalized");
        expect(b_stale.last_outcome == BeliefUpdateOutcome::StaleObservationPriorOnly,
               "Outcome == StaleObservationPriorOnly");
        expect(b_stale.entropy() >= b_before.entropy() - 1e-6, "Predict-only step increases/maintains uncertainty");
    }

    // 4.3 Missing observation within max_missing_duration_s -> MissingObservationPriorOnly
    {
        InteractionScene sc;
        sc.frame_id = 7;
        sc.timestamp = 1.6; // 0.6s since last valid obs at t=1.0 (<= 1.0s)
        sc.ego = makeVehicle(0, 1.6, 0.0, 0.0, 12.0, 0.0, 0.0);
        const auto b_miss = est.updateAgent(sc, 50);
        expect(b_miss.valid && b_miss.isValidProbabilityVector(1e-9), "Short missing belief remains valid");
        expect(b_miss.last_outcome == BeliefUpdateOutcome::MissingObservationPriorOnly,
               "Outcome == MissingObservationPriorOnly");
    }

    // 4.4 Prolonged missing (> max_missing_duration_s = 1.0s) -> ExpiredInvalid (still normalized, no NaN!)
    {
        InteractionScene sc;
        sc.frame_id = 8;
        sc.timestamp = 2.5; // 1.5s since last valid obs at t=1.0 (> 1.0s)
        sc.ego = makeVehicle(0, 2.5, 0.0, 0.0, 12.0, 0.0, 0.0);
        const auto b_exp = est.updateAgent(sc, 50);
        expect(!b_exp.valid && b_exp.isValidProbabilityVector(1e-9), "Expired belief marked invalid yet normalized");
        expect(b_exp.last_outcome == BeliefUpdateOutcome::ExpiredInvalid, "Outcome == ExpiredInvalid");
    }

    // 4.5 Extreme physical outlier (ax = -500 m/s^2 -> log-likelihood << -60) -> ZeroLikelihoodFallbackPrior (no NaN!)
    {
        InteractionScene sc;
        sc.frame_id = 9;
        sc.timestamp = 2.7;
        sc.ego = makeVehicle(0, 2.7, 0.0, 0.0, 12.0, 0.0, 0.0);
        auto outlier = makeVehicle(50, 2.7, 20.0, 0.0, 5.0, 0.0, 0.0);
        outlier.ax = -500.0;
        outlier.ay = 0.0;
        sc.agents.push_back(outlier);

        const auto b_out = est.updateAgent(sc, 50);
        expect(b_out.valid && b_out.isValidProbabilityVector(1e-9), "Zero-likelihood fallback produces valid belief (no NaN)");
        expect(b_out.last_outcome == BeliefUpdateOutcome::ZeroLikelihoodFallbackPrior,
               "Outcome == ZeroLikelihoodFallbackPrior");
    }

    // 4.6 Out-of-order past timestamp -> InvalidInputRejected without corrupting track
    {
        InteractionScene sc;
        sc.frame_id = 10;
        sc.timestamp = 1.0; // Earlier than last update 2.7!
        sc.ego = makeVehicle(0, 1.0, 0.0, 0.0, 12.0, 0.0, 0.0);
        const auto b_rej = est.updateAgent(sc, 50);
        expect(b_rej.last_outcome == BeliefUpdateOutcome::InvalidInputRejected, "Past timestamp rejected");
        expect(b_rej.isValidProbabilityVector(1e-9), "Rejected update does not corrupt belief");
    }
}

} // namespace

int main() {
    testScenarioLeadVehicleBraking();
    testScenarioAdjacentCutIn();
    testScenarioIntersectionYielding();
    testDegradedObservationHandling();

    if (g_failures == 0) {
        std::cout << "[PASS] test_m1_bayesian_intent_replay: ALL CHECKS PASSED" << std::endl;
        return 0;
    }
    std::cerr << "[FAIL] test_m1_bayesian_intent_replay: " << g_failures << " failures" << std::endl;
    return 1;
}
