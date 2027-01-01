#include <cmath>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

#include "interaction/AgentSelection.hpp"
#include "interaction/AgentState.hpp"
#include "interaction/InteractionScene.hpp"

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
    double len = 4.6, double wid = 1.9, double conf = 1.0,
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
    s.confidence = conf;
    s.priority = prio;
    return s;
}

void testStateValidationNoSilentZeroFill() {
    std::cout << "--- Test 1: AgentKinematicState Validation (No Silent Zero Fill) ---" << std::endl;
    // Missing vx/vy/yaw/length/width MUST report Missing, never Valid!
    AgentKinematicState partial;
    partial.id = 7;
    partial.timestamp = 1.0;
    partial.x = 15.0;
    partial.y = 0.0;
    expect(!partial.hasCompleteKinematics(), "Partial state lacks complete kinematics");
    expect(!partial.speed().has_value(), "Partial state speed is nullopt");
    expect(validateAgentState(partial, 1.0) == ObservationStatus::Missing,
           "Missing velocity/yaw/footprint classified as Missing");

    // Stale state (> 0.5s old) -> Stale
    AgentKinematicState stale = makeVehicle(8, 0.2, 10.0, 0.0, 10.0, 0.0, 0.0);
    expect(validateAgentState(stale, 1.0, 0.5) == ObservationStatus::Stale, "Old state -> Stale");

    // Future timestamp -> Stale
    AgentKinematicState future = makeVehicle(9, 1.5, 10.0, 0.0, 10.0, 0.0, 0.0);
    expect(validateAgentState(future, 1.0, 0.5) == ObservationStatus::Stale, "Future state -> Stale");

    // Negative footprint -> Invalid
    AgentKinematicState neg_dim = makeVehicle(10, 1.0, 10.0, 0.0, 10.0, 0.0, 0.0, -4.0, 1.9);
    expect(validateAgentState(neg_dim, 1.0) == ObservationStatus::Invalid, "Negative length -> Invalid");

    // NaN velocity -> Invalid
    AgentKinematicState nan_v = makeVehicle(11, 1.0, 10.0, 0.0, std::numeric_limits<double>::quiet_NaN(), 0.0, 0.0);
    expect(validateAgentState(nan_v, 1.0) == ObservationStatus::Invalid, "NaN vx -> Invalid");

    // Low confidence -> LowConfidence
    AgentKinematicState low_c = makeVehicle(12, 1.0, 10.0, 0.0, 10.0, 0.0, 0.0, 4.6, 1.9, 0.45);
    expect(validateAgentState(low_c, 1.0, 0.5, 0.2, 0.7) == ObservationStatus::LowConfidence,
           "Confidence 0.45 -> LowConfidence");
}

void testTopKKeyAgentSelection() {
    std::cout << "--- Test 2: Top-K Key Agent Selection (K=1, K=2, K=3 & Exclusions) ---" << std::endl;
    InteractionScene scene;
    scene.timestamp = 2.0;
    scene.frame_id = 20;
    scene.ego = makeVehicle(0, 2.0, 0.0, 0.0, 12.0, 0.0, 0.0);
    scene.road.ego_lane_center_y = 0.0;
    scene.road.lane_width = 3.5;

    ConflictZone cz;
    cz.zone_id = 1;
    cz.label = "intersection_box";
    cz.center_x = 25.0;
    cz.center_y = 0.0;
    cz.half_length_x = 6.0;
    cz.half_width_y = 4.0;
    scene.conflict_zones.push_back(cz);

    // Agent 101: close slower lead vehicle directly in ego lane (HIGH criticality)
    auto lead = makeVehicle(101, 2.0, 18.0, 0.0, 5.0, 0.0, 0.0);
    // Agent 102: cross-traffic vehicle entering conflict zone with AgentHasPriority (HIGH criticality)
    auto cross = makeVehicle(102, 2.0, 25.0, -14.0, 0.0, 7.0, 1.5707963, 4.5, 1.9, 1.0, TrafficPriority::AgentHasPriority);
    // Agent 103: adjacent lane car moving parallel far ahead (LOW criticality)
    auto parallel_far = makeVehicle(103, 2.0, 60.0, 7.0, 15.0, 0.0, 0.0);
    // Agent 104: far behind receding vehicle (VERY LOW criticality)
    auto behind_receding = makeVehicle(104, 2.0, -30.0, 0.0, 6.0, 0.0, 0.0);
    // Agent 105: stale observation (EXCLUDED)
    auto stale_agent = makeVehicle(105, 0.5, 5.0, 0.0, 0.0, 0.0, 0.0);
    // Agent 106: missing kinematics (EXCLUDED)
    AgentKinematicState missing_agent;
    missing_agent.id = 106;
    missing_agent.timestamp = 2.0;
    missing_agent.x = 6.0;
    missing_agent.y = 0.0;

    scene.agents = {parallel_far, behind_receding, stale_agent, cross, missing_agent, lead};

    // K = 1 baseline
    {
        AgentSelectionConfig cfg;
        cfg.top_k = 1;
        KeyAgentSelector selector(cfg);
        const AgentSelectionResult res = selector.select(scene);
        expect(res.ego_valid, "K=1 ego valid");
        expect(res.selected_agents.size() == 1, "K=1 selects exactly 1 agent");
        expect(res.non_selected_agents.size() == 5, "K=1 preserves 5 non-selected agents");
        const int64_t top_id = res.selected_agents[0].id;
        expect(top_id == 101 || top_id == 102, "K=1 selects one of the two critical conflict agents (101 or 102)");
    }

    // K = 2 selects BOTH critical agents (101 and 102), excluding stale (105) & missing (106)!
    {
        AgentSelectionConfig cfg;
        cfg.top_k = 2;
        KeyAgentSelector selector(cfg);
        const AgentSelectionResult res1 = selector.select(scene);
        const AgentSelectionResult res2 = selector.select(scene);

        expect(res1.selected_agents.size() == 2, "K=2 selects 2 agents");
        const bool has_101 = (res1.selected_agents[0].id == 101 || res1.selected_agents[1].id == 101);
        const bool has_102 = (res1.selected_agents[0].id == 102 || res1.selected_agents[1].id == 102);
        expect(has_101 && has_102, "K=2 selects both lead(101) and cross-conflict(102)");

        // Determinism check
        expect(res1.selected_agents[0].id == res2.selected_agents[0].id &&
               res1.selected_agents[1].id == res2.selected_agents[1].id,
               "Top-K selection is strictly deterministic");

        // Stale & missing MUST be ineligible
        for (const auto& sc : res1.all_scores) {
            if (sc.agent_id == 105) {
                expect(!sc.eligible && sc.obs_status == ObservationStatus::Stale, "Stale agent 105 excluded");
            }
            if (sc.agent_id == 106) {
                expect(!sc.eligible && sc.obs_status == ObservationStatus::Missing, "Missing agent 106 excluded");
            }
        }
    }

    // K = 3 selects up to 3 eligible agents (never selects stale 105 or missing 106)
    {
        AgentSelectionConfig cfg;
        cfg.top_k = 5;
        KeyAgentSelector selector(cfg);
        const AgentSelectionResult res = selector.select(scene);
        for (const auto& a : res.selected_agents) {
            expect(a.id != 105 && a.id != 106, "Invalid/stale/missing agents never selected even when K is large");
        }
    }
}

} // namespace

int main() {
    testStateValidationNoSilentZeroFill();
    testTopKKeyAgentSelection();

    if (g_failures == 0) {
        std::cout << "[PASS] test_m1_scene_and_selection: ALL CHECKS PASSED" << std::endl;
        return 0;
    }
    std::cerr << "[FAIL] test_m1_scene_and_selection: " << g_failures << " failures" << std::endl;
    return 1;
}
