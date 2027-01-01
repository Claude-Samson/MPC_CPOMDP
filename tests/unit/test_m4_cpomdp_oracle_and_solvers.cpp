#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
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

    void expectNear(double a, double b, double tol, const std::string& msg) {
        if (!std::isfinite(a) || !std::isfinite(b) || std::fabs(a - b) > tol) {
            std::cerr << "[FAIL] " << msg << " (got " << a << ", expected " << b
                      << ", diff=" << std::fabs(a - b) << ", tol=" << tol << ")\n";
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

    ConditionalTransitionMatrix makeStayTransition(double stay_prob) {
        ConditionalTransitionMatrix m;
        const double off = (1.0 - stay_prob) / static_cast<double>(kNumManeuverModes - 1);
        for (size_t r = 0; r < kNumManeuverModes; ++r) {
            for (size_t c = 0; c < kNumManeuverModes; ++c) {
                m.probs[r][c] = (r == c) ? stay_prob : off;
            }
        }
        return m;
    }

    /**
     * @brief Analytical K=2 active-chance-constraint problem with exact known optimal policy.
     *
     * Actions: [Proceed (cost 0.2), Yield (cost 1.2)]
     * Agent 0 (assertive): step risk(Proceed)=0.05, step risk(Yield)=0.002
     * Agent 1 (merging)  : step risk(Proceed)=0.03, step risk(Yield)=0.003
     * Total H=1 risk(Proceed) = 0.08, risk(Yield) = 0.005.
     * With epsilon_total = 0.05:
     *   Optimal mixed weight w(Proceed) = (0.05 - 0.005) / (0.08 - 0.005) = 0.045 / 0.075 = 0.60
     *   Optimal w(Yield) = 0.40
     *   Optimal H=1 expected cost = 0.60 * 0.2 + 0.40 * 1.2 = 0.60
     */
    MultiAgentProblemSpec makeAnalyticalTwoAgentProblem(int horizon, double epsilon_total) {
        MultiAgentProblemSpec spec;
        spec.timestamp = 0.0;
        spec.horizon = horizon;
        spec.discount = 0.95;
        spec.epsilon_total = epsilon_total;
        spec.active_actions = {EgoBehavior::Proceed, EgoBehavior::Yield};
        spec.ego_stage_cost = {0.20, 1.20};

        // Agent 0
        AgentDecisionModelSpec ag0;
        ag0.agent_id = 101;
        ag0.criticality_weight = 2.0;
        ag0.initial_belief = {0.0, 0.0, 1.0, 0.0, 0.0, 0.0}; // Accelerate
        ag0.transitions = {makeStayTransition(0.90), makeStayTransition(0.85)};
        ag0.step_violation_prob.resize(2);
        ag0.interaction_cost.resize(2);
        for (size_t z = 0; z < kNumManeuverModes; ++z) {
            ag0.step_violation_prob[0][z] = (z == static_cast<size_t>(ManeuverMode::Accelerate)) ? 0.05 : 0.02;
            ag0.step_violation_prob[1][z] = 0.002;
            ag0.interaction_cost[0][z] = 0.0;
            ag0.interaction_cost[1][z] = 0.0;
        }

        // Agent 1
        AgentDecisionModelSpec ag1;
        ag1.agent_id = 102;
        ag1.criticality_weight = 1.0;
        ag1.initial_belief = {0.0, 0.0, 0.0, 0.0, 1.0, 0.0}; // Merge
        ag1.transitions = {makeStayTransition(0.85), makeStayTransition(0.80)};
        ag1.step_violation_prob.resize(2);
        ag1.interaction_cost.resize(2);
        for (size_t z = 0; z < kNumManeuverModes; ++z) {
            ag1.step_violation_prob[0][z] = (z == static_cast<size_t>(ManeuverMode::Merge)) ? 0.03 : 0.015;
            ag1.step_violation_prob[1][z] = 0.003;
            ag1.interaction_cost[0][z] = 0.0;
            ag1.interaction_cost[1][z] = 0.0;
        }

        spec.agents = {ag0, ag1};
        return spec;
    }

    InteractionScene makeThreeAgentIntersectionScene() {
        InteractionScene scene;
        scene.timestamp = 1.0;
        scene.ego = makeVehicle(0, 1.0, 0.0, 0.0, 9.0, 0.0, 0.0, 0);
        scene.conflict_zones.push_back(ConflictZone{1, "intersection", 20.0, 0.0, 5.0, 5.0, TrafficPriority::Equal});

        // Agent 1: assertive oncoming vehicle
        scene.agents.push_back(makeVehicle(1, 1.0, 38.0, 3.5, -11.0, 0.0, 3.14159265, 1, TrafficPriority::AgentHasPriority));
        // Agent 2: crossing vehicle from right
        scene.agents.push_back(makeVehicle(2, 1.0, 20.0, -16.0, 0.0, 8.0, 1.57079633, 2, TrafficPriority::Equal));
        // Agent 3: adjacent-lane merging vehicle
        scene.agents.push_back(makeVehicle(3, 1.0, 8.0, 3.6, 8.5, -0.8, -0.09, 1, TrafficPriority::Equal));
        return scene;
    }

} // namespace

int main() {
    std::cout << "--- Test 1: Scene Action Masking (Inapplicable Behaviors Strictly Excluded) ---\n";
    {
        MultiAgentDecisionConfig cfg;
        cfg.auto_mask_actions = true;
        cfg.allow_merge_maneuver = false;
        cfg.allow_overtake_maneuver = false;
        MultiAgentCPOMDPBuilder builder(cfg);

        // Open-road scene with no agents and no conflict zones
        InteractionScene empty_scene;
        empty_scene.timestamp = 0.0;
        empty_scene.ego = makeVehicle(0, 0.0, 0.0, 0.0, 12.0, 0.0, 0.0, 0);
        const ActionMask m_open = builder.computeActionMask(empty_scene, {});
        expect(m_open.isAllowed(EgoBehavior::Keep), "Open road allows Keep");
        expect(m_open.isAllowed(EgoBehavior::Abort), "Open road allows Abort");
        expect(!m_open.isAllowed(EgoBehavior::Follow), "Open road masks Follow");
        expect(!m_open.isAllowed(EgoBehavior::Merge), "Open road masks Merge");
        expect(!m_open.isAllowed(EgoBehavior::Overtake), "Open road masks Overtake");
        expect(!m_open.isAllowed(EgoBehavior::Proceed), "Open road masks Proceed");

        // Lead-only scene -> enables Follow & Yield, still masks Merge/Overtake
        InteractionScene lead_scene = empty_scene;
        lead_scene.agents.push_back(makeVehicle(10, 0.0, 18.0, 0.0, 10.0, 0.0, 0.0, 0));
        const ActionMask m_lead = builder.computeActionMask(lead_scene, lead_scene.agents);
        expect(m_lead.isAllowed(EgoBehavior::Follow), "Lead scene allows Follow");
        expect(m_lead.isAllowed(EgoBehavior::Yield), "Lead scene allows Yield");
        expect(!m_lead.isAllowed(EgoBehavior::Merge), "Lead scene masks Merge when disallowed");
        expect(!m_lead.isAllowed(EgoBehavior::Overtake), "Lead scene masks Overtake when disallowed");

        // Solve K=0 open-road scene and verify masked actions have exact 0.0 probability
        MultiAgentDecisionMPC mpc(cfg);
        const DecisionResult res_open = mpc.step(empty_scene);
        expect(res_open.feasible && !res_open.fallback_triggered, "K=0 open-road solve succeeds");
        expect(res_open.behavior == EgoBehavior::Keep, "K=0 open-road selects Keep");
        expectNear(res_open.step0_action_probs[static_cast<size_t>(EgoBehavior::Merge)], 0.0, 1e-12, "Masked Merge prob == 0");
        expectNear(res_open.step0_action_probs[static_cast<size_t>(EgoBehavior::Overtake)], 0.0, 1e-12, "Masked Overtake prob == 0");
        expectNear(res_open.policy_expected_risk, 0.0, 1e-12, "K=0 open-road risk == 0");
    }

    std::cout << "--- Test 2: Exact Analytical & Independent Oracle vs NLOPT and IPOPT (K=2, H=1 & H=2) ---\n";
    {
        // H=1 analytical exact solution: w(Proceed)=0.60, w(Yield)=0.40, cost=0.60, risk=0.05
        const auto prob_h1 = makeAnalyticalTwoAgentProblem(1, 0.05);
        const auto oracle_h1 = MultiAgentPolicyOracle::findReferenceOptimalPolicy(prob_h1);
        expect(oracle_h1.feasible, "Oracle H=1 feasible");
        expectNear(oracle_h1.expected_cost, 0.60, 1e-9, "Oracle H=1 exact cost == 0.60");
        expectNear(oracle_h1.union_bound_risk, 0.05, 1e-9, "Oracle H=1 exact risk == 0.05");
        expectNear(oracle_h1.gamma[0], 0.60, 1e-9, "Oracle H=1 exact w(Proceed) == 0.60");

        for (SolverBackend backend : {SolverBackend::NLOPT, SolverBackend::IPOPT}) {
            MultiAgentDecisionConfig cfg;
            cfg.horizon = 1;
            cfg.epsilon_total = 0.05;
            cfg.solver_backend = backend;
            cfg.extraction_mode = ActionExtractionMode::DeterministicArgmax;
            MultiAgentDecisionMPC mpc(cfg);

            const DecisionResult res = mpc.solveProblem(prob_h1);
            expect(res.feasible && !res.fallback_triggered,
                   std::string(toString(backend)) + " H=1 analytical solve feasible");
            expectNear(res.expected_cost, 0.60, 1e-4,
                       std::string(toString(backend)) + " H=1 cost matches analytical 0.60");
            expectNear(res.policy_expected_risk, 0.05, 1e-4,
                       std::string(toString(backend)) + " H=1 union-bound risk matches 0.05");
            expectNear(res.gamma_policy[0], 0.60, 1e-3,
                       std::string(toString(backend)) + " H=1 w(Proceed) matches 0.60");
            expect(res.risk_report.per_agent.size() == 2, "Per-agent risk report has K=2 entries");
            expectNear(res.risk_report.per_agent[0].cumulative_risk + res.risk_report.per_agent[1].cumulative_risk,
                       res.risk_report.union_bound_risk, 1e-12,
                       "Union bound equals exact sum of per-agent cumulative risks");
            expect(res.risk_report.independent_union_risk <= res.risk_report.union_bound_risk + 1e-12,
                   "Independent union <= conservative Boole union bound");
        }

        // H=2 multi-step non-convex chance-constrained problem: compare NLOPT, IPOPT, and Oracle
        const auto prob_h2 = makeAnalyticalTwoAgentProblem(2, 0.07);
        const auto oracle_h2 = MultiAgentPolicyOracle::findReferenceOptimalPolicy(prob_h2, 60);
        expect(oracle_h2.feasible, "Oracle H=2 feasible");

        MultiAgentDecisionConfig cfg_nlopt;
        cfg_nlopt.horizon = 2;
        cfg_nlopt.epsilon_total = 0.07;
        cfg_nlopt.solver_backend = SolverBackend::NLOPT;
        cfg_nlopt.enable_multi_start = true;
        cfg_nlopt.multi_start_count = 4;

        MultiAgentDecisionConfig cfg_ipopt = cfg_nlopt;
        cfg_ipopt.solver_backend = SolverBackend::IPOPT;

        MultiAgentDecisionMPC mpc_nlopt(cfg_nlopt);
        MultiAgentDecisionMPC mpc_ipopt(cfg_ipopt);
        const DecisionResult res_nl = mpc_nlopt.solveProblem(prob_h2);
        const DecisionResult res_ip = mpc_ipopt.solveProblem(prob_h2);

        expect(res_nl.feasible && !res_nl.fallback_triggered, "NLOPT H=2 feasible");
        expect(res_ip.feasible && !res_ip.fallback_triggered, "IPOPT H=2 feasible");
        expectNear(res_nl.expected_cost, res_ip.expected_cost, 1e-3, "NLOPT vs IPOPT H=2 cost parity");
        expect(res_nl.expected_cost <= oracle_h2.expected_cost + 5e-3, "NLOPT H=2 cost <= oracle grid ref");
        expect(res_ip.expected_cost <= oracle_h2.expected_cost + 5e-3, "IPOPT H=2 cost <= oracle grid ref");
        expect(res_nl.policy_expected_risk <= 0.07 + 1e-4, "NLOPT H=2 satisfies union bound");
        expect(res_ip.policy_expected_risk <= 0.07 + 1e-4, "IPOPT H=2 satisfies union bound");

        std::cout << std::fixed << std::setprecision(5)
                  << "  [K=2, H=2 Active CC | eps=0.07]\n"
                  << "    Oracle Ref: cost=" << oracle_h2.expected_cost
                  << " union_risk=" << oracle_h2.union_bound_risk << "\n"
                  << "    NLOPT     : cost=" << res_nl.expected_cost
                  << " union_risk=" << res_nl.policy_expected_risk
                  << " time_ms=" << res_nl.solve_time_ms << "\n"
                  << "    IPOPT     : cost=" << res_ip.expected_cost
                  << " union_risk=" << res_ip.policy_expected_risk
                  << " time_ms=" << res_ip.solve_time_ms << "\n";
    }

    std::cout << "--- Test 3: NLOPT vs IPOPT Consistency on K=3 Intersection Scene (H=3) ---\n";
    {
        const InteractionScene scene = makeThreeAgentIntersectionScene();
        MultiAgentDecisionConfig cfg;
        cfg.horizon = 3;
        cfg.step_dt_s = 0.5;
        cfg.epsilon_total = 0.05;
        cfg.selection_config.top_k = 3;
        cfg.enable_multi_start = true;
        cfg.multi_start_count = 4;
        cfg.extraction_mode = ActionExtractionMode::RiskSafeDeterministic;

        // Build identical beliefs for both solvers
        std::vector<AgentIntentBelief> beliefs(3);
        auto makeBelief = [](int64_t id, std::vector<double> probs, ManeuverMode mode) {
            AgentIntentBelief b;
            b.agent_id = id;
            b.mode_probabilities = std::move(probs);
            b.timestamp = 1.0;
            b.valid = true;
            b.last_outcome = BeliefUpdateOutcome::Updated;
            b.stabilized_mode = mode;
            return b;
        };
        // Agent 1: strongly assertive Accelerate
        beliefs[0] = makeBelief(1, {0.10, 0.05, 0.75, 0.02, 0.03, 0.05}, ManeuverMode::Accelerate);
        // Agent 2: uncertain crossing KeepLane / Yield
        beliefs[1] = makeBelief(2, {0.45, 0.35, 0.10, 0.05, 0.02, 0.03}, ManeuverMode::KeepLane);
        // Agent 3: adjacent Merge
        beliefs[2] = makeBelief(3, {0.15, 0.10, 0.05, 0.05, 0.60, 0.05}, ManeuverMode::Merge);

        cfg.solver_backend = SolverBackend::NLOPT;
        MultiAgentDecisionMPC mpc_nl(cfg);
        const DecisionResult r_nl = mpc_nl.planWithBeliefs(scene, scene.agents, beliefs, {3.0, 2.0, 1.5});

        cfg.solver_backend = SolverBackend::IPOPT;
        MultiAgentDecisionMPC mpc_ip(cfg);
        const DecisionResult r_ip = mpc_ip.planWithBeliefs(scene, scene.agents, beliefs, {3.0, 2.0, 1.5});

        expect(r_nl.feasible && !r_nl.fallback_triggered, "K=3 NLOPT feasible");
        expect(r_ip.feasible && !r_ip.fallback_triggered, "K=3 IPOPT feasible");
        expectNear(r_nl.expected_cost, r_ip.expected_cost, 1e-2, "K=3 H=3 NLOPT vs IPOPT cost consistency");
        expect(r_nl.behavior == r_ip.behavior, "K=3 H=3 NLOPT and IPOPT extract identical behavior");
        expect(r_nl.behavior == EgoBehavior::Yield, "K=3 assertive intersection selects Yield");
        expect(r_nl.risk_report.union_bound_satisfied && r_ip.risk_report.union_bound_satisfied,
               "K=3 both solvers satisfy union-bound risk budget");
        expect(r_nl.extracted_action_risk <= cfg.epsilon_total + cfg.feasibility_tol,
               "K=3 NLOPT extracted action risk <= epsilon_total");
        expect(r_ip.extracted_action_risk <= cfg.epsilon_total + cfg.feasibility_tol,
               "K=3 IPOPT extracted action risk <= epsilon_total");
        expectNear(r_nl.risk_report.allocated_budget_sum, cfg.epsilon_total, 1e-12,
               "K=3 per-agent risk budgets sum strictly to epsilon_total");

        std::cout << std::fixed << std::setprecision(5)
                  << "  [K=3, H=3 Intersection | eps=0.05]\n"
                  << "    NLOPT: behavior=" << toString(r_nl.behavior)
                  << " cost=" << r_nl.expected_cost
                  << " pol_risk=" << r_nl.policy_expected_risk
                  << " det_risk=" << r_nl.extracted_action_risk
                  << " time_ms=" << r_nl.solve_time_ms << "\n"
                  << "    IPOPT: behavior=" << toString(r_ip.behavior)
                  << " cost=" << r_ip.expected_cost
                  << " pol_risk=" << r_ip.policy_expected_risk
                  << " det_risk=" << r_ip.extracted_action_risk
                  << " time_ms=" << r_ip.solve_time_ms << "\n";
    }

    std::cout << "--- Test 4: Action Extraction Semantics (Argmax vs RiskSafeDeterministic vs Seeded) ---\n";
    {
        // Optimal H=1 policy is mixed: 0.60 Proceed (det risk=0.08 > 0.05), 0.40 Yield (det risk=0.005 <= 0.05)
        const auto prob = makeAnalyticalTwoAgentProblem(1, 0.05);

        MultiAgentDecisionConfig cfg_argmax;
        cfg_argmax.horizon = 1;
        cfg_argmax.epsilon_total = 0.05;
        cfg_argmax.extraction_mode = ActionExtractionMode::DeterministicArgmax;
        MultiAgentDecisionMPC mpc_argmax(cfg_argmax);
        const DecisionResult r_argmax = mpc_argmax.solveProblem(prob);
        expect(r_argmax.behavior == EgoBehavior::Proceed, "DeterministicArgmax picks highest-prob Proceed (0.60)");
        expectNear(r_argmax.extracted_action_risk, 0.08, 1e-6,
                   "DeterministicArgmax honestly reports deterministic risk 0.08 > 0.05");

        MultiAgentDecisionConfig cfg_safe = cfg_argmax;
        cfg_safe.extraction_mode = ActionExtractionMode::RiskSafeDeterministic;
        MultiAgentDecisionMPC mpc_safe(cfg_safe);
        const DecisionResult r_safe = mpc_safe.solveProblem(prob);
        expect(r_safe.behavior == EgoBehavior::Yield,
               "RiskSafeDeterministic refuses risky argmax Proceed and selects risk-safe Yield");
        expect(r_safe.extracted_action_risk <= 0.05 + 1e-6,
               "RiskSafeDeterministic guarantees deterministic execution risk <= epsilon_total");

        // Stochastic seeded reproducibility & empirical distribution check
        MultiAgentDecisionConfig cfg_stoch = cfg_argmax;
        cfg_stoch.extraction_mode = ActionExtractionMode::StochasticSeededSample;
        cfg_stoch.stochastic_seed = 2027;
        MultiAgentDecisionMPC mpc_s1(cfg_stoch);
        MultiAgentDecisionMPC mpc_s2(cfg_stoch);
        int proceed_count = 0;
        const int N = 200;
        for (int k = 0; k < N; ++k) {
            const auto rs1 = mpc_s1.solveProblem(prob);
            const auto rs2 = mpc_s2.solveProblem(prob);
            expect(rs1.behavior == rs2.behavior, "StochasticSeededSample is deterministic for same seed");
            if (rs1.behavior == EgoBehavior::Proceed) ++proceed_count;
        }
        const double emp_p = static_cast<double>(proceed_count) / static_cast<double>(N);
        expect(emp_p > 0.45 && emp_p < 0.75, "StochasticSeededSample empirical frequency matches 0.60");
    }

    std::cout << "--- Test 5: Failure, Infeasibility, Invalid Scene & Timeout Fallback ---\n";
    {
        // 5a) Impossible chance constraint (min risk is 0.005, epsilon_total = 1e-4)
        const auto infeas_prob = makeAnalyticalTwoAgentProblem(1, 1e-4);
        for (SolverBackend backend : {SolverBackend::NLOPT, SolverBackend::IPOPT}) {
            MultiAgentDecisionConfig cfg;
            cfg.horizon = 1;
            cfg.epsilon_total = 1e-4;
            cfg.solver_backend = backend;
            MultiAgentDecisionMPC mpc(cfg);

            const DecisionResult r = mpc.solveProblem(infeas_prob);
            expect(r.fallback_triggered, std::string(toString(backend)) + " impossible constraint triggers fallback");
            expect(!r.feasible, std::string(toString(backend)) + " impossible constraint reports feasible=false");
            expect(r.fallback_reason == FallbackReason::ConstraintInfeasible ||
                   r.fallback_reason == FallbackReason::RiskVerificationFailed,
                   std::string(toString(backend)) + " reports explicit infeasibility reason");
            expect(r.behavior == EgoBehavior::Yield,
                   "Fallback selects safest admissible behavior (Yield when Abort not in active set)");
        }

        // 5b) Invalid ego state (NaN velocity) -> InvalidScene fallback to Abort
        InteractionScene bad_scene;
        bad_scene.timestamp = 1.0;
        bad_scene.ego = makeVehicle(0, 1.0, 0.0, 0.0, std::numeric_limits<double>::quiet_NaN(), 0.0, 0.0);
        MultiAgentDecisionMPC mpc_bad;
        const DecisionResult r_bad = mpc_bad.step(bad_scene);
        expect(r_bad.fallback_triggered, "NaN ego state triggers fallback");
        expect(r_bad.fallback_reason == FallbackReason::InvalidScene, "NaN ego triggers InvalidScene reason");
        expect(r_bad.behavior == EgoBehavior::Abort, "NaN ego falls back to Abort");

        // 5c) Empty active actions -> NoActiveActions fallback to Abort
        MultiAgentProblemSpec empty_act = makeAnalyticalTwoAgentProblem(1, 0.05);
        empty_act.active_actions.clear();
        empty_act.ego_stage_cost.clear();
        const DecisionResult r_empty = mpc_bad.solveProblem(empty_act);
        expect(r_empty.fallback_triggered && r_empty.fallback_reason == FallbackReason::NoActiveActions,
               "Empty active actions triggers NoActiveActions fallback");
        expect(r_empty.behavior == EgoBehavior::Abort, "Empty active actions falls back to Abort");

        // 5d) Hard solver timeout (tiny CPU time budget on K=3, H=3 IPOPT or NLOPT)
        MultiAgentDecisionConfig cfg_to;
        cfg_to.horizon = 3;
        cfg_to.epsilon_total = 0.05;
        cfg_to.solver_backend = SolverBackend::NLOPT;
        cfg_to.enable_multi_start = false;
        cfg_to.max_solve_time_sec = 1e-9; // Guaranteed timeout
        MultiAgentDecisionMPC mpc_to(cfg_to);
        const auto prob_h3 = makeAnalyticalTwoAgentProblem(3, 0.05);
        const DecisionResult r_to = mpc_to.solveProblem(prob_h3);
        expect(r_to.fallback_triggered, "Tiny max_solve_time_sec triggers fallback");
        expect(r_to.fallback_reason == FallbackReason::SolverTimeout ||
               r_to.fallback_reason == FallbackReason::ConstraintInfeasible ||
               r_to.fallback_reason == FallbackReason::SolverFailed,
               "Timeout reports explicit failure fallback reason");
    }

    if (g_failures > 0) {
        std::cerr << "[FAIL] test_m4_cpomdp_oracle_and_solvers: " << g_failures << " failures\n";
        return 1;
    }
    std::cout << "[PASS] test_m4_cpomdp_oracle_and_solvers: ALL CHECKS PASSED\n";
    return 0;
}
