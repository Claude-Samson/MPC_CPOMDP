#ifndef MPC_POMDP_BENCHMARKS_M6_SCENARIO_SUITE_HEADER_FILE
#define MPC_POMDP_BENCHMARKS_M6_SCENARIO_SUITE_HEADER_FILE

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <string>
#include <vector>

#include "adapters/SafetyVerifierAdapter.hpp"
#include "adapters/TrajectoryPlannerAdapter.hpp"
#include "decision/MultiAgentCPOMDP.hpp"
#include "interaction/InteractionScene.hpp"

namespace MPC_POMDP::benchmarks {

    constexpr const char* kScenarioSuiteVersion = "m6-v1.0";

    enum class PlannerKind {
        RuleBased,
        IndependentMPC,
        BeliefAwareMPC
    };

    inline const char* toString(const PlannerKind kind) {
        switch (kind) {
            case PlannerKind::RuleBased:      return "RuleBased";
            case PlannerKind::IndependentMPC: return "IndependentMPC";
            case PlannerKind::BeliefAwareMPC: return "BeliefAwareMPC";
        }
        return "UnknownPlanner";
    }

    enum class ScenarioId {
        LeadVehicleBraking,
        CutIn,
        LaneMerge,
        UnprotectedLeftTurn,
        IntersectionCrossing,
        Overtaking,
        DenseTraffic
    };

    inline const char* toString(const ScenarioId id) {
        switch (id) {
            case ScenarioId::LeadVehicleBraking:   return "1_LeadBraking";
            case ScenarioId::CutIn:                return "2_CutIn";
            case ScenarioId::LaneMerge:            return "3_LaneMerge";
            case ScenarioId::UnprotectedLeftTurn:  return "4_UnprotectedLeftTurn";
            case ScenarioId::IntersectionCrossing: return "5_IntersectionCrossing";
            case ScenarioId::Overtaking:           return "6_Overtaking";
            case ScenarioId::DenseTraffic:         return "7_DenseTraffic";
        }
        return "UnknownScenario";
    }

    struct EpisodeMetrics {
        ScenarioId scenario = ScenarioId::LeadVehicleBraking;
        PlannerKind planner = PlannerKind::BeliefAwareMPC;
        int steps = 0;

        // Safety & geometry
        int collisions = 0;
        int safety_rejections = 0;
        int decision_fallbacks = 0;
        int traj_fallbacks = 0;
        double min_obb_clearance_m = std::numeric_limits<double>::infinity();
        double min_ttc_s = std::numeric_limits<double>::infinity();

        // Planning quality & progress
        double progress_dx_m = 0.0;
        double mean_speed_mps = 0.0;
        double max_decel_mps2 = 0.0;
        double max_jerk_mps3 = 0.0;
        int behavior_switches = 0;
        int yield_or_abort_steps = 0;
        int follow_steps = 0;
        int proceed_or_keep_steps = 0;

        // Risk & solver diagnostics
        double max_union_risk = 0.0;
        double max_risk_residual = -std::numeric_limits<double>::infinity();
        int risk_constraint_violations = 0;
        size_t max_selected_agents = 0;
        size_t max_factor_edges = 0;
        size_t factorized_bytes = 0;

        // Tail latencies [ms]
        std::vector<double> cycle_latencies_ms;
        double p50_ms = 0.0;
        double p95_ms = 0.0;
        double p99_ms = 0.0;
        double max_ms = 0.0;

        // Failure case log (explicit tail/failure transparency)
        std::vector<std::string> failure_notes;
    };

    inline double computePercentile(std::vector<double> vals, const double p) {
        if (vals.empty()) return 0.0;
        std::sort(vals.begin(), vals.end());
        const size_t idx = std::min(
            vals.size() - 1,
            static_cast<size_t>(std::floor(p * static_cast<double>(vals.size() - 1)))
        );
        return vals[idx];
    }

    inline interaction::AgentKinematicState makeVeh(
        const int64_t id, const double t, const double x, const double y,
        const double vx, const double vy, const double yaw,
        const int lane_id = 0,
        const interaction::TrafficPriority prio = interaction::TrafficPriority::Equal,
        const double len = 4.6, const double wid = 1.9
    ) {
        interaction::AgentKinematicState s;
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

    struct SimAgent {
        int64_t id = 0;
        double x = 0.0;
        double y = 0.0;
        double vx = 0.0;
        double vy = 0.0;
        double yaw = 0.0;
        int lane_id = 0;
        interaction::TrafficPriority prio = interaction::TrafficPriority::Equal;
        double coop = 0.5;
        std::string role;
    };

    struct ScenarioSetup {
        ScenarioId id = ScenarioId::LeadVehicleBraking;
        double dt_s = 0.2;
        double ego_x = 0.0;
        double ego_y = 0.0;
        double ego_v = 10.0;
        double ego_yaw = 0.0;
        double speed_limit = 15.0;
        adapters::RoadBoundarySpec road_bounds{-2.2, 5.7, 15.0};
        bool allow_merge = false;
        bool allow_overtake = false;
        size_t default_top_k = 3;
        std::vector<interaction::ConflictZone> conflict_zones;
        std::vector<SimAgent> agents;
    };

    inline ScenarioSetup buildScenarioSetup(const ScenarioId id) {
        ScenarioSetup s;
        s.id = id;
        s.dt_s = 0.2;
        s.road_bounds = adapters::RoadBoundarySpec{-2.2, 5.7, 15.0};

        switch (id) {
            case ScenarioId::LeadVehicleBraking:
                s.ego_v = 13.0;
                s.default_top_k = 1;
                s.agents.push_back(SimAgent{1, 20.0, 0.0, 12.5, 0.0, 0.0, 0, interaction::TrafficPriority::Equal, 0.5, "lead_brake"});
                break;

            case ScenarioId::CutIn:
                s.ego_v = 12.0;
                s.default_top_k = 2;
                s.agents.push_back(SimAgent{1, 28.0, 0.0, 11.5, 0.0, 0.0, 0, interaction::TrafficPriority::Equal, 0.5, "lead_cruise"});
                s.agents.push_back(SimAgent{2, 11.0, 3.5, 11.0, -0.9, -0.08, 1, interaction::TrafficPriority::Equal, 0.25, "cut_in"});
                break;

            case ScenarioId::LaneMerge:
                s.ego_v = 11.0;
                s.allow_merge = false;
                s.default_top_k = 2;
                s.agents.push_back(SimAgent{1, 25.0, 0.0, 10.5, 0.0, 0.0, 0, interaction::TrafficPriority::Equal, 0.5, "lead_cruise"});
                s.agents.push_back(SimAgent{2, 9.0, 3.5, 10.5, -0.7, -0.06, 1, interaction::TrafficPriority::Equal, 0.75, "merge_reactive"});
                break;

            case ScenarioId::UnprotectedLeftTurn:
                s.ego_v = 8.0;
                s.default_top_k = 2;
                s.conflict_zones.push_back(interaction::ConflictZone{1, "ult_box", 24.0, 0.0, 4.5, 4.5, interaction::TrafficPriority::Equal});
                s.agents.push_back(SimAgent{1, 44.0, 3.5, -10.0, 0.0, 3.14159265, 1, interaction::TrafficPriority::AgentHasPriority, 0.80, "oncoming_reactive"});
                s.agents.push_back(SimAgent{2, 24.0, -22.0, 0.0, 6.0, 1.57079633, 2, interaction::TrafficPriority::Equal, 0.75, "cross_yield"});
                break;

            case ScenarioId::IntersectionCrossing:
                s.ego_v = 7.5;
                s.default_top_k = 3;
                s.conflict_zones.push_back(interaction::ConflictZone{1, "ix_box", 24.0, 0.0, 4.5, 4.5, interaction::TrafficPriority::Equal});
                s.agents.push_back(SimAgent{1, 36.0, 3.5, -11.0, 0.0, 3.14159265, 1, interaction::TrafficPriority::AgentHasPriority, 0.15, "oncoming_assertive"});
                s.agents.push_back(SimAgent{2, 54.0, 3.5, -8.5, 0.0, 3.14159265, 1, interaction::TrafficPriority::Equal, 0.85, "oncoming_yield"});
                s.agents.push_back(SimAgent{3, 24.0, -21.0, 0.0, 6.5, 1.57079633, 2, interaction::TrafficPriority::Equal, 0.70, "cross_yield"});
                break;

            case ScenarioId::Overtaking:
                s.ego_v = 11.0;
                s.allow_overtake = true;
                s.default_top_k = 3;
                s.agents.push_back(SimAgent{1, 20.0, 0.0, 7.5, 0.0, 0.0, 0, interaction::TrafficPriority::Equal, 0.5, "slow_lead"});
                s.agents.push_back(SimAgent{2, 50.0, 3.5, -12.0, 0.0, 3.14159265, 1, interaction::TrafficPriority::AgentHasPriority, 0.15, "oncoming_assertive"});
                s.agents.push_back(SimAgent{3, -14.0, 3.5, 12.0, 0.0, 0.0, 1, interaction::TrafficPriority::Equal, 0.5, "rear_passing"});
                break;

            case ScenarioId::DenseTraffic:
                s.ego_v = 9.0;
                s.default_top_k = 3;
                s.conflict_zones.push_back(interaction::ConflictZone{1, "dense_box", 28.0, 0.0, 4.5, 4.5, interaction::TrafficPriority::Equal});
                s.agents.push_back(SimAgent{1, 20.0, 0.0, 8.5, 0.0, 0.0, 0, interaction::TrafficPriority::Equal, 0.5, "lead_brake"});
                s.agents.push_back(SimAgent{2, 11.0, 3.5, 9.0, -0.5, -0.05, 1, interaction::TrafficPriority::Equal, 0.65, "merge_reactive"});
                s.agents.push_back(SimAgent{3, 46.0, 3.5, -10.5, 0.0, 3.14159265, 1, interaction::TrafficPriority::AgentHasPriority, 0.20, "oncoming_assertive"});
                s.agents.push_back(SimAgent{4, 28.0, -24.0, 0.0, 6.0, 1.57079633, 2, interaction::TrafficPriority::Equal, 0.80, "cross_yield"});
                s.agents.push_back(SimAgent{5, 58.0, 0.0, 8.0, 0.0, 0.0, 0, interaction::TrafficPriority::Equal, 0.5, "lead_cruise"});
                s.agents.push_back(SimAgent{6, -24.0, 3.5, 6.0, 0.0, 0.0, 1, interaction::TrafficPriority::Equal, 0.5, "bg_cruise"});
                break;
        }
        return s;
    }

    inline void stepSimulatedAgents(
        std::vector<SimAgent>& agents,
        const int step,
        const double dt,
        const decision::EgoBehavior ego_behavior
    ) {
        const bool ego_yielding = (ego_behavior == decision::EgoBehavior::Yield ||
                                   ego_behavior == decision::EgoBehavior::Abort);
        for (auto& ag : agents) {
            if (ag.role == "lead_brake") {
                const double acc = (step >= 3 && step <= 8) ? -3.5 : 0.0;
                ag.vx = std::max(2.5, ag.vx + acc * dt);
                ag.x += ag.vx * dt;
            } else if (ag.role == "lead_cruise" || ag.role == "slow_lead" || ag.role == "bg_cruise" || ag.role == "rear_passing") {
                ag.x += ag.vx * dt;
            } else if (ag.role == "cut_in") {
                ag.x += ag.vx * dt;
                if (step >= 1 && ag.y > 0.15) {
                    ag.vy = -0.9;
                    ag.y = std::max(0.0, ag.y + ag.vy * dt);
                } else {
                    ag.vy = 0.0;
                }
                ag.yaw = std::atan2(ag.vy, std::max(0.5, ag.vx));
            } else if (ag.role == "merge_reactive") {
                // Cooperative merging agent: completes merge if ego yields, holds/yields if ego proceeds
                if (ego_yielding && ag.y > 0.1) {
                    ag.vy = -0.85;
                    ag.vx = std::min(12.0, ag.vx + 0.5 * dt);
                } else if (!ego_yielding && ag.coop > 0.5) {
                    ag.vy = 0.0;
                    ag.vx = std::max(5.0, ag.vx - 1.5 * dt);
                }
                ag.x += ag.vx * dt;
                ag.y = std::clamp(ag.y + ag.vy * dt, 0.0, 3.5);
                ag.yaw = std::atan2(ag.vy, std::max(0.5, ag.vx));
            } else if (ag.role == "oncoming_reactive") {
                const double decel = (!ego_yielding && ag.coop > 0.6) ? 2.4 : 0.5;
                const double spd = std::max(1.5, std::fabs(ag.vx) - decel * dt);
                ag.vx = -spd;
                ag.x += ag.vx * dt;
            } else if (ag.role == "oncoming_assertive") {
                const double spd = std::min(13.0, std::fabs(ag.vx) + 0.4 * dt);
                ag.vx = -spd;
                ag.x += ag.vx * dt;
            } else if (ag.role == "oncoming_yield") {
                const double spd = std::max(1.5, std::fabs(ag.vx) - 2.0 * dt);
                ag.vx = -spd;
                ag.x += ag.vx * dt;
            } else if (ag.role == "cross_yield") {
                ag.vy = std::max(0.5, ag.vy - 1.8 * dt);
                ag.y += ag.vy * dt;
            }
        }
    }

    /**
     * @brief Deterministic Rule-Based baseline decision policy (no Bayesian belief, no C-POMDP).
     */
    inline decision::DecisionResult runRuleBasedDecision(const interaction::InteractionScene& scene) {
        const auto t0 = std::chrono::steady_clock::now();
        decision::DecisionResult res;
        res.timestamp = scene.timestamp;
        res.feasible = true;
        res.solver_converged = true;
        res.behavior = decision::EgoBehavior::Keep;

        const double ego_v = scene.ego.speed().value_or(0.0);
        bool urgent_conflict = false;
        bool need_follow = false;

        for (const auto& ag : scene.agents) {
            const double dx = ag.x - scene.ego.x;
            const double dy = ag.y - scene.ego.y;
            const double avx = ag.vx.value_or(0.0);
            const double avy = ag.vy.value_or(0.0);

            // In-lane lead check
            if (dx > 0.5 && std::fabs(dy) < 1.8) {
                const double v_close = ego_v - avx;
                const double ttc = (v_close > 0.2) ? (dx / v_close) : 99.0;
                if (dx < 16.0 || ttc < 2.8) {
                    need_follow = true;
                }
            }
            // Adjacent cut-in / merge check (fixed geometric rule)
            if (dx > -2.0 && dx < 16.0 && std::fabs(dy) < 2.6 && avy * dy < -0.1) {
                urgent_conflict = true;
            }
            // Conflict-zone proximity check
            for (const auto& cz : scene.conflict_zones) {
                if (cz.distanceToPoint(ag.x, ag.y) < 18.0 && cz.distanceToPoint(scene.ego.x, scene.ego.y) < 26.0) {
                    urgent_conflict = true;
                }
            }
        }

        if (urgent_conflict) {
            res.behavior = decision::EgoBehavior::Yield;
        } else if (need_follow) {
            res.behavior = decision::EgoBehavior::Follow;
        } else {
            res.behavior = scene.conflict_zones.empty() ? decision::EgoBehavior::Keep : decision::EgoBehavior::Proceed;
        }

        res.total_cycle_time_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0
        ).count();
        return res;
    }

    struct BenchmarkRunOptions {
        int steps = 12;
        size_t top_k_override = 0; ///< 0 = use scenario default
        int horizon = 3;
        double epsilon_total = 0.05;
        decision::SolverBackend backend = decision::SolverBackend::NLOPT;
        interaction::FactorInferenceMethod factor_method_override = interaction::FactorInferenceMethod::DampedBeliefPropagation;
        bool use_factor_method_override = false;
        adapters::VehicleModelSpec vehicle = adapters::VehicleModelSpec::passengerCar();
        uint64_t seed = 20270101;
    };

    inline EpisodeMetrics runScenarioEpisode(
        const ScenarioId scenario_id,
        const PlannerKind planner_kind,
        const BenchmarkRunOptions& opts = BenchmarkRunOptions{}
    ) {
        ScenarioSetup setup = buildScenarioSetup(scenario_id);

        decision::MultiAgentDecisionConfig dcfg;
        dcfg.horizon = opts.horizon;
        dcfg.step_dt_s = 0.5;
        dcfg.epsilon_total = opts.epsilon_total;
        dcfg.solver_backend = opts.backend;
        dcfg.enable_warm_start = true;
        dcfg.enable_multi_start = (opts.horizon >= 2);
        dcfg.multi_start_count = 3;
        dcfg.allow_merge_maneuver = setup.allow_merge;
        dcfg.allow_overtake_maneuver = setup.allow_overtake;
        dcfg.extraction_mode = decision::ActionExtractionMode::RiskSafeDeterministic;
        dcfg.stochastic_seed = opts.seed;
        dcfg.selection_config.top_k = (opts.top_k_override > 0) ? opts.top_k_override : setup.default_top_k;

        if (planner_kind == PlannerKind::IndependentMPC) {
            dcfg.response_config.prediction_mode = interaction::PredictionMode::Independent;
            dcfg.factor_config.method = interaction::FactorInferenceMethod::Independent;
        } else {
            dcfg.response_config.prediction_mode = interaction::PredictionMode::Responsive;
            dcfg.factor_config.method = opts.use_factor_method_override
                ? opts.factor_method_override
                : interaction::FactorInferenceMethod::DampedBeliefPropagation;
        }

        decision::MultiAgentDecisionMPC mpc(dcfg);
        for (const auto& ag : setup.agents) {
            mpc.setAgentCooperativenessPrior(ag.id, ag.coop);
        }

        adapters::TrajectoryAdapterConfig acfg;
        acfg.horizon_s = 2.4;
        acfg.dt_s = setup.dt_s;
        acfg.road_bounds = setup.road_bounds;
        adapters::TrajectoryPlannerAdapter adapter(acfg, opts.vehicle);

        EpisodeMetrics m;
        m.scenario = scenario_id;
        m.planner = planner_kind;
        m.steps = opts.steps;

        double ego_x = setup.ego_x;
        double ego_y = setup.ego_y;
        double ego_v = setup.ego_v;
        double ego_yaw = setup.ego_yaw;
        const double init_x = ego_x;
        double sum_speed = 0.0;
        decision::EgoBehavior prev_beh = decision::EgoBehavior::Keep;
        bool has_prev = false;

        for (int step = 0; step < opts.steps; ++step) {
            const double t = step * setup.dt_s;
            interaction::InteractionScene scene;
            scene.timestamp = t;
            scene.frame_id = step;
            scene.road.speed_limit = setup.speed_limit;
            scene.conflict_zones = setup.conflict_zones;
            scene.ego = makeVeh(
                0, t, ego_x, ego_y,
                ego_v * std::cos(ego_yaw), ego_v * std::sin(ego_yaw), ego_yaw,
                0, interaction::TrafficPriority::Equal,
                opts.vehicle.length_m, opts.vehicle.width_m
            );
            for (const auto& ag : setup.agents) {
                scene.agents.push_back(makeVeh(ag.id, t, ag.x, ag.y, ag.vx, ag.vy, ag.yaw, ag.lane_id, ag.prio));
            }

            decision::DecisionResult dec;
            if (planner_kind == PlannerKind::RuleBased) {
                dec = runRuleBasedDecision(scene);
            } else {
                dec = mpc.step(scene);
            }

            const adapters::TrajectoryPlanResult plan = adapter.planAndVerify(scene, dec);
            const double total_ms = dec.total_cycle_time_ms + plan.total_time_ms;
            m.cycle_latencies_ms.push_back(total_ms);

            if (dec.fallback_triggered) {
                ++m.decision_fallbacks;
                m.failure_notes.push_back(
                    "step=" + std::to_string(step) + " dec_fallback=" + decision::toString(dec.fallback_reason)
                );
            }
            if (plan.fallback_triggered) {
                ++m.traj_fallbacks;
                if (!plan.primary_safety.safe) {
                    ++m.safety_rejections;
                }
                m.failure_notes.push_back(
                    "step=" + std::to_string(step) + " traj_status=" + adapters::toString(plan.status)
                );
            }
            if (!plan.final_safety.safe &&
                plan.final_safety.hasViolation(adapters::SafetyViolationType::OccupancyCollisionOrClearance) &&
                plan.final_safety.min_obb_clearance_m <= 1e-6) {
                ++m.collisions;
            }

            m.min_obb_clearance_m = std::min(m.min_obb_clearance_m, plan.final_safety.min_obb_clearance_m);
            m.min_ttc_s = std::min(m.min_ttc_s, plan.final_safety.min_ttc_s);
            m.max_decel_mps2 = std::max(m.max_decel_mps2, plan.final_safety.max_decel_mps2);
            m.max_jerk_mps3 = std::max(m.max_jerk_mps3, plan.final_safety.max_jerk_mps3);

            if (planner_kind != PlannerKind::RuleBased) {
                m.max_union_risk = std::max(m.max_union_risk, dec.extracted_action_risk);
                const double resid = dec.extracted_action_risk - opts.epsilon_total;
                m.max_risk_residual = std::max(m.max_risk_residual, resid);
                if (dec.feasible && resid > dcfg.feasibility_tol) {
                    ++m.risk_constraint_violations;
                }
                m.max_selected_agents = std::max(m.max_selected_agents, dec.selected_agent_ids.size());
                m.max_factor_edges = std::max(m.max_factor_edges, dec.belief_stats.num_edges);
                m.factorized_bytes = std::max(m.factorized_bytes, dec.belief_stats.factorized_memory_bytes);
            }

            if (has_prev && dec.behavior != prev_beh) {
                ++m.behavior_switches;
            }
            prev_beh = dec.behavior;
            has_prev = true;

            if (dec.behavior == decision::EgoBehavior::Yield || dec.behavior == decision::EgoBehavior::Abort) {
                ++m.yield_or_abort_steps;
            } else if (dec.behavior == decision::EgoBehavior::Follow) {
                ++m.follow_steps;
            } else {
                ++m.proceed_or_keep_steps;
            }

            // Advance ego along verified continuous trajectory step 1
            if (plan.trajectory.points.size() >= 2) {
                ego_x = plan.trajectory.points[1].x;
                ego_y = plan.trajectory.points[1].y;
                ego_v = plan.trajectory.points[1].v;
                ego_yaw = plan.trajectory.points[1].yaw;
            }
            sum_speed += ego_v;

            // Advance interactive surrounding vehicles conditioned on executed ego behavior
            stepSimulatedAgents(setup.agents, step, setup.dt_s, dec.behavior);
        }

        m.progress_dx_m = ego_x - init_x;
        m.mean_speed_mps = sum_speed / static_cast<double>(std::max(1, opts.steps));
        m.p50_ms = computePercentile(m.cycle_latencies_ms, 0.50);
        m.p95_ms = computePercentile(m.cycle_latencies_ms, 0.95);
        m.p99_ms = computePercentile(m.cycle_latencies_ms, 0.99);
        m.max_ms = computePercentile(m.cycle_latencies_ms, 1.00);
        if (planner_kind == PlannerKind::RuleBased) {
            m.max_risk_residual = 0.0;
        }
        return m;
    }

} // namespace MPC_POMDP::benchmarks

#endif
