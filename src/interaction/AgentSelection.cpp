#include "interaction/AgentSelection.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace MPC_POMDP::interaction {

    KeyAgentSelector::KeyAgentSelector(const AgentSelectionConfig& config) {
        setConfig(config);
    }

    void KeyAgentSelector::setConfig(const AgentSelectionConfig& config) {
        if (config.prediction_horizon_s <= 0.0 || config.dt_s <= 0.0 ||
            config.max_interaction_range_m <= 0.0 || config.ttc_horizon_s <= 0.0) {
            throw std::invalid_argument("AgentSelectionConfig horizons/ranges must be > 0");
        }
        config_ = config;
    }

    AgentSelectionScore KeyAgentSelector::evaluateAgent(
        const InteractionScene& scene,
        const AgentKinematicState& agent
    ) const {
        AgentSelectionScore sc;
        sc.agent_id = agent.id;
        sc.obs_status = validateAgentState(
            agent, scene.timestamp, config_.max_stale_age_s, config_.min_confidence
        );

        if (sc.obs_status == ObservationStatus::Invalid ||
            sc.obs_status == ObservationStatus::Stale ||
            sc.obs_status == ObservationStatus::Missing) {
            sc.eligible = false;
            sc.reason = std::string("excluded: ") + toString(sc.obs_status);
            return sc;
        }

        const auto& ego = scene.ego;
        const double dx0 = agent.x - ego.x;
        const double dy0 = agent.y - ego.y;
        sc.current_distance_m = std::hypot(dx0, dy0);

        if (sc.current_distance_m > config_.max_interaction_range_m) {
            sc.eligible = false;
            sc.reason = "out_of_range";
            return sc;
        }

        const double ego_vx = *ego.vx;
        const double ego_vy = *ego.vy;
        const double ego_half_l = 0.5 * (*ego.length);
        const double ego_half_w = 0.5 * (*ego.width);

        const double ag_vx = *agent.vx;
        const double ag_vy = *agent.vy;
        const double ag_half_l = 0.5 * (*agent.length);
        const double ag_half_w = 0.5 * (*agent.width);

        const double combined_radius = 0.5 * (std::hypot(ego_half_l, ego_half_w) +
                                              std::hypot(ag_half_l, ag_half_w));
        const double ego_heading = scene.road.ego_lane_heading;
        const double cos_h = std::cos(ego_heading);
        const double sin_h = std::sin(ego_heading);

        // Constant-velocity rollout over [0, prediction_horizon_s]
        const int steps = std::max(1, static_cast<int>(std::ceil(config_.prediction_horizon_s / config_.dt_s)));
        double min_center_dist = std::numeric_limits<double>::infinity();
        double min_edge_dist = std::numeric_limits<double>::infinity();
        double t_min_dist = std::numeric_limits<double>::infinity();
        double ttc = std::numeric_limits<double>::infinity();
        bool corridor_hit = false;
        bool conflict_hit = false;

        for (int k = 0; k <= steps; ++k) {
            const double t = std::min(config_.prediction_horizon_s, static_cast<double>(k) * config_.dt_s);
            const double ex = ego.x + ego_vx * t;
            const double ey = ego.y + ego_vy * t;
            const double ax = agent.x + ag_vx * t;
            const double ay = agent.y + ag_vy * t;

            const double rx = ax - ex;
            const double ry = ay - ey;
            const double dist = std::hypot(rx, ry);
            const double edge_dist = std::max(0.0, dist - combined_radius);

            if (edge_dist < min_edge_dist) {
                min_edge_dist = edge_dist;
                min_center_dist = dist;
                t_min_dist = t;
            }

            // Transform relative position into ego lane frame
            const double s_lon = rx * cos_h + ry * sin_h;
            const double d_lat = -rx * sin_h + ry * cos_h;

            // Check whether agent enters ego's reachable forward corridor
            if (s_lon >= -ego_half_l - ag_half_l &&
                std::fabs(d_lat) <= config_.corridor_half_width_m + ag_half_w) {
                corridor_hit = true;
            }

            // Check approximate collision / footprint overlap for TTC
            if (edge_dist <= 0.5 && t < ttc) {
                ttc = t;
            }

            // Check spatiotemporal conflict-zone overlap with ego
            for (const auto& zone : scene.conflict_zones) {
                const bool agent_in_zone = zone.containsPoint(ax, ay, ag_half_w);
                if (agent_in_zone) {
                    // Check if ego also reaches the same conflict zone within the horizon
                    for (int ke = 0; ke <= steps; ++ke) {
                        const double te = std::min(config_.prediction_horizon_s, static_cast<double>(ke) * config_.dt_s);
                        if (std::fabs(te - t) <= 2.5 &&
                            zone.containsPoint(ego.x + ego_vx * te, ego.y + ego_vy * te, ego_half_w)) {
                            conflict_hit = true;
                            break;
                        }
                    }
                }
                if (conflict_hit) break;
            }
        }

        // Also compute analytical closing-rate TTC if approaching directly
        const double rvx = ag_vx - ego_vx;
        const double rvy = ag_vy - ego_vy;
        const double rel_dot = dx0 * rvx + dy0 * rvy;
        if (rel_dot < -1e-3 && sc.current_distance_m > 1e-3) {
            const double closing_speed = -rel_dot / sc.current_distance_m;
            const double gap = std::max(0.0, sc.current_distance_m - combined_radius);
            const double approx_ttc = gap / closing_speed;
            if ((corridor_hit || conflict_hit || min_edge_dist < 3.0) && approx_ttc < ttc) {
                ttc = approx_ttc;
            }
        }

        sc.min_predicted_distance_m = min_edge_dist;
        sc.time_to_min_distance_s = t_min_dist;
        sc.ttc_s = ttc;
        sc.enters_ego_corridor = corridor_hit;
        sc.overlaps_conflict_zone = conflict_hit;

        // Compute deterministic criticality score
        const double dist_term = 1.0 / (1.0 + 0.15 * min_edge_dist);
        const double ttc_term = (std::isfinite(ttc) && ttc <= config_.ttc_horizon_s)
            ? std::max(0.0, 1.0 - ttc / config_.ttc_horizon_s)
            : 0.0;
        const double corridor_term = corridor_hit ? 1.0 : 0.0;
        const double conflict_term = conflict_hit ? 1.0 : 0.0;
        double priority_term = 0.0;
        if (agent.priority == TrafficPriority::AgentHasPriority) {
            priority_term = 1.0;
        } else if (agent.priority == TrafficPriority::Equal) {
            priority_term = 0.5;
        }

        double raw_score = config_.w_min_distance * dist_term +
                           config_.w_ttc * ttc_term +
                           config_.w_corridor_overlap * corridor_term +
                           config_.w_conflict_zone * conflict_term +
                           config_.w_priority * priority_term;

        // Downweight vehicles clearly behind ego and NOT closing / NOT in conflict zone
        const double init_lon = dx0 * cos_h + dy0 * sin_h;
        if (init_lon < -(ego_half_l + ag_half_l + 1.0) && rel_dot >= 0.0 && !conflict_hit) {
            raw_score *= config_.behind_discount;
        }

        // Mild confidence weighting (still keeps low-confidence threats visible if score is high)
        raw_score *= (0.5 + 0.5 * agent.confidence);

        sc.total_score = raw_score;
        sc.eligible = (raw_score >= config_.min_score_threshold);
        sc.reason = sc.eligible ? "eligible" : "below_threshold";
        (void)min_center_dist;
        return sc;
    }

    AgentSelectionResult KeyAgentSelector::select(const InteractionScene& scene) const {
        AgentSelectionResult out;
        out.timestamp = scene.timestamp;

        const ObservationStatus ego_st = validateAgentState(
            scene.ego, scene.timestamp, config_.max_stale_age_s, 0.0, 0.0
        );
        out.ego_valid = (ego_st == ObservationStatus::Valid || ego_st == ObservationStatus::LowConfidence);
        if (!out.ego_valid) {
            out.non_selected_agents = scene.agents;
            return out;
        }

        out.all_scores.reserve(scene.agents.size());
        std::vector<std::pair<AgentSelectionScore, size_t>> ranked;
        ranked.reserve(scene.agents.size());

        for (size_t i = 0; i < scene.agents.size(); ++i) {
            const AgentSelectionScore sc = evaluateAgent(scene, scene.agents[i]);
            out.all_scores.push_back(sc);
            ranked.emplace_back(sc, i);
        }

        // Deterministic sort: eligible first, higher score first, smaller agent_id tie-breaker
        std::stable_sort(ranked.begin(), ranked.end(), [](const auto& a, const auto& b) {
            if (a.first.eligible != b.first.eligible) return a.first.eligible > b.first.eligible;
            if (std::fabs(a.first.total_score - b.first.total_score) > 1e-12) {
                return a.first.total_score > b.first.total_score;
            }
            return a.first.agent_id < b.first.agent_id;
        });

        for (const auto& [sc, idx] : ranked) {
            if (sc.eligible && out.selected_agents.size() < config_.top_k) {
                out.selected_agents.push_back(scene.agents[idx]);
            } else {
                out.non_selected_agents.push_back(scene.agents[idx]);
            }
        }

        return out;
    }

} // namespace MPC_POMDP::interaction
