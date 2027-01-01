#include "interaction/ResponseModel.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace MPC_POMDP::interaction {

    namespace {

        constexpr double kPi = 3.14159265358979323846;

        constexpr double kBaseOffDiag[kNumManeuverModes][kNumManeuverModes] = {
            // KeepLane, Yield, Accelerate, Brake, Merge, Turn
            {0.00, 0.20, 0.20, 0.25, 0.20, 0.15}, // from KeepLane
            {0.30, 0.00, 0.20, 0.30, 0.10, 0.10}, // from Yield
            {0.35, 0.15, 0.00, 0.25, 0.15, 0.10}, // from Accelerate
            {0.30, 0.35, 0.15, 0.00, 0.10, 0.10}, // from Brake
            {0.45, 0.15, 0.15, 0.15, 0.00, 0.10}, // from Merge
            {0.35, 0.25, 0.15, 0.20, 0.05, 0.00}  // from Turn
        };

    } // namespace

    ResponseTransitionModel::ResponseTransitionModel(const ResponseModelConfig& config) {
        setConfig(config);
    }

    void ResponseTransitionModel::setConfig(const ResponseModelConfig& config) {
        if (!std::isfinite(config.mode_switch_rate_hz) || config.mode_switch_rate_hz < 0.0 ||
            !std::isfinite(config.max_interaction_distance_m) || config.max_interaction_distance_m <= 0.0 ||
            !std::isfinite(config.response_gain) || config.response_gain < 0.0) {
            throw std::invalid_argument("Invalid ResponseModelConfig parameters");
        }
        config_ = config;
    }

    InteractionContext ResponseTransitionModel::extractContext(
        const InteractionScene& scene,
        const AgentKinematicState& agent,
        const double agent_cooperativeness
    ) const {
        InteractionContext ctx;
        ctx.agent_priority = agent.priority;
        ctx.agent_cooperativeness = std::clamp(agent_cooperativeness, 0.0, 1.0);

        const double dx = agent.x - scene.ego.x;
        const double dy = agent.y - scene.ego.y;
        ctx.distance_m = std::hypot(dx, dy);

        const double ego_h = scene.road.ego_lane_heading;
        const double cos_e = std::cos(ego_h);
        const double sin_e = std::sin(ego_h);
        ctx.longitudinal_gap_m = dx * cos_e + dy * sin_e;
        ctx.lateral_offset_m = -(agent.x - scene.ego.x) * sin_e +
                               (agent.y - scene.road.ego_lane_center_y) * cos_e;

        if (agent.yaw.has_value()) {
            ctx.heading_diff_rad = wrapAngleRad(*agent.yaw - ego_h);
        }

        for (const auto& zone : scene.conflict_zones) {
            const double d = zone.distanceToPoint(agent.x, agent.y);
            if (d < ctx.dist_to_conflict_zone_m) {
                ctx.dist_to_conflict_zone_m = d;
            }
        }

        if (ctx.distance_m > config_.max_interaction_distance_m) {
            ctx.geometry = InteractionGeometry::NonInteractive;
            ctx.interaction_strength = 0.0;
            return ctx;
        }

        // Smooth distance-based interaction coupling strength in [0, 1]
        const double dist_factor = std::clamp(
            1.0 - ctx.distance_m / config_.max_interaction_distance_m,
            0.0,
            1.0
        );
        const double zone_boost = (ctx.dist_to_conflict_zone_m < 30.0)
            ? std::clamp(1.0 - ctx.dist_to_conflict_zone_m / 30.0, 0.0, 1.0)
            : 0.0;
        ctx.interaction_strength = std::clamp(std::max(dist_factor, 0.85 * zone_boost), 0.0, 1.0);

        const double abs_hd = std::fabs(ctx.heading_diff_rad);
        if (abs_hd > 0.75 * kPi) {
            ctx.geometry = InteractionGeometry::OncomingConflict;
        } else if (abs_hd > 0.25 * kPi) {
            ctx.geometry = InteractionGeometry::CrossingConflict;
        } else {
            // Co-directional traffic
            const double half_lane = 0.5 * scene.road.lane_width;
            if (std::fabs(ctx.lateral_offset_m) <= half_lane && ctx.longitudinal_gap_m >= -2.0) {
                ctx.geometry = InteractionGeometry::LeadFollowing;
            } else if (std::fabs(ctx.lateral_offset_m) <= 2.2 * scene.road.lane_width &&
                       ctx.longitudinal_gap_m >= -25.0 && ctx.longitudinal_gap_m <= 45.0) {
                ctx.geometry = InteractionGeometry::AdjacentMerge;
            } else {
                ctx.geometry = InteractionGeometry::NonInteractive;
                ctx.interaction_strength *= 0.25;
            }
        }

        return ctx;
    }

    ConditionalTransitionMatrix ResponseTransitionModel::computeIndependentTransition(const double dt_s) const {
        ConditionalTransitionMatrix mat;
        const double safe_dt = std::max(0.0, dt_s);
        const double p_stay = (safe_dt == 0.0)
            ? 1.0
            : std::clamp(std::exp(-config_.mode_switch_rate_hz * safe_dt), 0.50, 0.995);
        const double p_switch = 1.0 - p_stay;

        for (size_t z = 0; z < kNumManeuverModes; ++z) {
            for (size_t zn = 0; zn < kNumManeuverModes; ++zn) {
                mat.probs[z][zn] = (z == zn) ? p_stay : (p_switch * kBaseOffDiag[z][zn]);
            }
        }
        return mat;
    }

    std::array<double, kNumManeuverModes> ResponseTransitionModel::computeResponseLogitBias(
        const decision::EgoBehavior ego_action,
        const InteractionContext& ctx
    ) const {
        std::array<double, kNumManeuverModes> u{};
        if (ctx.geometry == InteractionGeometry::NonInteractive || ctx.interaction_strength <= 1e-6) {
            return u;
        }

        auto idx = [](const ManeuverMode m) { return static_cast<size_t>(m); };
        const double coop = ctx.agent_cooperativeness; // 0=assertive, 1=cooperative
        const double assertiveness = 1.0 - coop;

        // Priority multiplier: if agent has right-of-way, it is more assertive; if ego has priority, more yielding.
        double yield_prio_mod = 1.0;
        double push_prio_mod = 1.0;
        if (ctx.agent_priority == TrafficPriority::EgoHasPriority) {
            yield_prio_mod = 1.25;
            push_prio_mod = 0.75;
        } else if (ctx.agent_priority == TrafficPriority::AgentHasPriority) {
            yield_prio_mod = 0.70;
            push_prio_mod = 1.30;
        }

        using EB = decision::EgoBehavior;

        switch (ctx.geometry) {
            case InteractionGeometry::AdjacentMerge: {
                if (ego_action == EB::Yield || ego_action == EB::Abort) {
                    // Ego yields gap -> adjacent vehicle strongly encouraged to Merge / Accelerate
                    u[idx(ManeuverMode::Merge)]      += 2.2 * push_prio_mod;
                    u[idx(ManeuverMode::Accelerate)] += 0.9 * push_prio_mod;
                    u[idx(ManeuverMode::Yield)]      -= 1.6;
                    u[idx(ManeuverMode::Brake)]      -= 1.4;
                } else if (ego_action == EB::Proceed || ego_action == EB::Merge) {
                    // Ego asserts lane/gap -> cooperative agent yields/brakes; assertive agent competes
                    u[idx(ManeuverMode::Yield)]      += (0.8 + 1.8 * coop) * yield_prio_mod;
                    u[idx(ManeuverMode::Brake)]      += (0.5 + 1.2 * coop) * yield_prio_mod;
                    u[idx(ManeuverMode::Merge)]      += (-1.5 * coop + 0.9 * assertiveness) * push_prio_mod;
                    u[idx(ManeuverMode::Accelerate)] += (-0.8 * coop + 0.8 * assertiveness) * push_prio_mod;
                } else if (ego_action == EB::Keep || ego_action == EB::Follow) {
                    u[idx(ManeuverMode::KeepLane)]   += 0.5;
                    u[idx(ManeuverMode::Merge)]      += 0.4 * assertiveness;
                    u[idx(ManeuverMode::Yield)]      += 0.4 * coop;
                } else if (ego_action == EB::Overtake) {
                    u[idx(ManeuverMode::Yield)]      += 0.9 * coop;
                    u[idx(ManeuverMode::KeepLane)]   += 0.6;
                    u[idx(ManeuverMode::Merge)]      -= 1.2 * coop;
                }
                break;
            }

            case InteractionGeometry::CrossingConflict:
            case InteractionGeometry::OncomingConflict: {
                if (ego_action == EB::Yield || ego_action == EB::Abort || ego_action == EB::Follow) {
                    // Ego yields before conflict zone -> conflicting vehicle proceeds/accelerates through
                    u[idx(ManeuverMode::Accelerate)] += 1.6 * push_prio_mod;
                    u[idx(ManeuverMode::KeepLane)]   += 1.2 * push_prio_mod;
                    u[idx(ManeuverMode::Yield)]      -= 1.8;
                    u[idx(ManeuverMode::Brake)]      -= 1.4;
                } else if (ego_action == EB::Proceed || ego_action == EB::Merge || ego_action == EB::Overtake) {
                    // Ego commits into conflict zone:
                    //   cooperative oncoming/crossing yields/brakes;
                    //   assertive/priority oncoming pushes through (Accelerate/KeepLane)!
                    u[idx(ManeuverMode::Yield)]      += (0.4 + 2.2 * coop) * yield_prio_mod;
                    u[idx(ManeuverMode::Brake)]      += (0.3 + 1.5 * coop) * yield_prio_mod;
                    u[idx(ManeuverMode::Accelerate)] += (-1.4 * coop + 1.6 * assertiveness) * push_prio_mod;
                    u[idx(ManeuverMode::KeepLane)]   += (-0.7 * coop + 0.9 * assertiveness) * push_prio_mod;
                } else if (ego_action == EB::Keep) {
                    u[idx(ManeuverMode::KeepLane)]   += 0.4;
                    u[idx(ManeuverMode::Yield)]      += 0.5 * coop;
                }
                break;
            }

            case InteractionGeometry::LeadFollowing: {
                if (ego_action == EB::Follow || ego_action == EB::Yield || ego_action == EB::Abort) {
                    // Safe ego following reduces disturbance; lead tends to keep speed or accelerate smoothly
                    u[idx(ManeuverMode::KeepLane)]   += 0.7;
                    u[idx(ManeuverMode::Accelerate)] += 0.4;
                } else if (ego_action == EB::Overtake) {
                    // Ego initiates overtaking -> cooperative lead stays steady or yields slightly
                    u[idx(ManeuverMode::KeepLane)]   += 0.8;
                    u[idx(ManeuverMode::Yield)]      += 0.9 * coop;
                    u[idx(ManeuverMode::Accelerate)] -= 0.7 * coop;
                } else if (ego_action == EB::Proceed || ego_action == EB::Merge) {
                    // Aggressive close approach from behind -> lead may accelerate away or brake defensively
                    u[idx(ManeuverMode::Accelerate)] += 0.6 * assertiveness;
                    u[idx(ManeuverMode::Brake)]      += 0.5 * coop;
                }
                break;
            }

            case InteractionGeometry::NonInteractive:
                break;
        }

        const double scale = config_.response_gain * ctx.interaction_strength;
        for (double& val : u) {
            val *= scale;
        }
        return u;
    }

    ConditionalTransitionMatrix ResponseTransitionModel::computeTransition(
        const double dt_s,
        const decision::EgoBehavior ego_action,
        const InteractionContext& context
    ) const {
        return computeTransition(dt_s, ego_action, context, config_.prediction_mode);
    }

    ConditionalTransitionMatrix ResponseTransitionModel::computeTransition(
        const double dt_s,
        const decision::EgoBehavior ego_action,
        const InteractionContext& context,
        const PredictionMode mode_override
    ) const {
        ConditionalTransitionMatrix base = computeIndependentTransition(dt_s);
        if (mode_override == PredictionMode::Independent || dt_s <= 0.0) {
            return base;
        }

        const auto bias = computeResponseLogitBias(ego_action, context);
        bool all_zero = true;
        for (const double b : bias) {
            if (std::fabs(b) > 1e-12) {
                all_zero = false;
                break;
            }
        }
        if (all_zero) {
            return base;
        }

        // Row-wise Boltzmann exponential tilting: P'(z'|z) proportional to P(z'|z) * exp(bias[z'])
        // Preserves strict positivity and exact row-stochastic sum == 1.0.
        double max_bias = bias[0];
        for (size_t i = 1; i < kNumManeuverModes; ++i) {
            max_bias = std::max(max_bias, bias[i]);
        }

        ConditionalTransitionMatrix tilted;
        for (size_t z = 0; z < kNumManeuverModes; ++z) {
            double row_sum = 0.0;
            for (size_t zn = 0; zn < kNumManeuverModes; ++zn) {
                const double w = base.probs[z][zn] * std::exp(bias[zn] - max_bias);
                tilted.probs[z][zn] = w;
                row_sum += w;
            }
            if (row_sum > 0.0 && std::isfinite(row_sum)) {
                for (size_t zn = 0; zn < kNumManeuverModes; ++zn) {
                    tilted.probs[z][zn] /= row_sum;
                }
            } else {
                tilted.probs[z] = base.probs[z];
            }
        }
        return tilted;
    }

    // ========================================================================
    // ModeHysteresisFilter
    // ========================================================================

    ModeHysteresisFilter::ModeHysteresisFilter(const ModeHysteresisConfig& config)
        : config_(config) {}

    void ModeHysteresisFilter::reset(const ManeuverMode initial_mode) {
        initialized_ = false;
        active_mode_ = initial_mode;
        pending_mode_ = initial_mode;
        pending_count_ = 0;
        switch_count_ = 0;
    }

    ManeuverMode ModeHysteresisFilter::update(const std::vector<double>& posterior) {
        if (posterior.size() != kNumManeuverModes) {
            return active_mode_;
        }

        size_t map_idx = 0;
        double map_p = -1.0;
        for (size_t i = 0; i < kNumManeuverModes; ++i) {
            if (posterior[i] > map_p) {
                map_p = posterior[i];
                map_idx = i;
            }
        }
        const ManeuverMode map_mode = static_cast<ManeuverMode>(map_idx);

        if (!initialized_) {
            initialized_ = true;
            active_mode_ = map_mode;
            pending_mode_ = map_mode;
            pending_count_ = 0;
            return active_mode_;
        }

        if (!config_.enabled) {
            if (map_mode != active_mode_) {
                active_mode_ = map_mode;
                ++switch_count_;
            }
            return active_mode_;
        }

        if (map_mode == active_mode_) {
            pending_mode_ = active_mode_;
            pending_count_ = 0;
            return active_mode_;
        }

        const double active_p = posterior[static_cast<size_t>(active_mode_)];

        // Immediate override for unambiguous high-probability maneuver (low safety lag)
        if (map_p >= config_.emergency_override_prob) {
            active_mode_ = map_mode;
            pending_mode_ = map_mode;
            pending_count_ = 0;
            ++switch_count_;
            return active_mode_;
        }

        // Standard hysteresis: require both margin and min_confirm_frames consecutive confirmations
        if (map_p >= config_.min_switch_prob && (map_p - active_p) >= config_.switch_margin) {
            if (pending_mode_ == map_mode) {
                ++pending_count_;
            } else {
                pending_mode_ = map_mode;
                pending_count_ = 1;
            }
            if (pending_count_ >= std::max(1, config_.min_confirm_frames)) {
                active_mode_ = map_mode;
                pending_mode_ = map_mode;
                pending_count_ = 0;
                ++switch_count_;
            }
        } else {
            pending_mode_ = active_mode_;
            pending_count_ = 0;
        }

        return active_mode_;
    }

    // ========================================================================
    // Trajectory Rollout Helpers (Intent-Weighted vs Constant-Velocity)
    // ========================================================================

    std::vector<PredictedPoint2D> predictConstantVelocityTrajectory(
        const AgentKinematicState& agent,
        const double horizon_s,
        const double dt_s
    ) {
        std::vector<PredictedPoint2D> traj;
        if (!agent.vx.has_value() || !agent.vy.has_value() || horizon_s <= 0.0 || dt_s <= 0.0) {
            return traj;
        }
        const int steps = std::max(1, static_cast<int>(std::round(horizon_s / dt_s)));
        traj.reserve(static_cast<size_t>(steps));
        for (int k = 1; k <= steps; ++k) {
            const double t = static_cast<double>(k) * dt_s;
            traj.push_back({t, agent.x + (*agent.vx) * t, agent.y + (*agent.vy) * t});
        }
        return traj;
    }

    std::vector<PredictedPoint2D> predictBeliefWeightedTrajectory(
        const InteractionScene& scene,
        const AgentKinematicState& agent,
        const std::vector<double>& mode_probabilities,
        const double horizon_s,
        const double dt_s
    ) {
        std::vector<PredictedPoint2D> traj;
        if (!agent.hasCompleteKinematics() || mode_probabilities.size() != kNumManeuverModes ||
            horizon_s <= 0.0 || dt_s <= 0.0) {
            return traj;
        }

        const int steps = std::max(1, static_cast<int>(std::round(horizon_s / dt_s)));
        traj.assign(static_cast<size_t>(steps), PredictedPoint2D{});

        const double v0 = std::hypot(*agent.vx, *agent.vy);
        const double yaw0 = *agent.yaw;
        const double cos0 = std::cos(yaw0);
        const double sin0 = std::sin(yaw0);

        const double ego_h = scene.road.ego_lane_heading;
        const double cos_e = std::cos(ego_h);
        const double sin_e = std::sin(ego_h);
        const double lat_unit_x = -sin_e;
        const double lat_unit_y = cos_e;
        const double init_lat_off = -(agent.x - scene.ego.x) * sin_e +
                                    (agent.y - scene.road.ego_lane_center_y) * cos_e;

        // Mode prototype longitudinal accelerations [m/s^2] & lateral/yaw rates
        constexpr double kModeAccel[kNumManeuverModes] = {
            0.0,  // KeepLane
            -1.8, // Yield
            2.2,  // Accelerate
            -3.5, // Brake
            0.0,  // Merge
            -0.5  // Turn
        };

        for (size_t z = 0; z < kNumManeuverModes; ++z) {
            const double pz = mode_probabilities[z];
            if (pz <= 1e-12) continue;

            double x = agent.x;
            double y = agent.y;
            double v = v0;
            double yaw = yaw0;
            double lat_off = init_lat_off;
            const double acc = kModeAccel[z];

            for (int k = 0; k < steps; ++k) {
                const double t = static_cast<double>(k + 1) * dt_s;
                const double v_next = std::max(0.0, v + acc * dt_s);
                const double v_mid = 0.5 * (v + v_next);

                if (z == static_cast<size_t>(ManeuverMode::Merge)) {
                    // Longitudinal progression along ego lane tangent + smooth lateral convergence
                    // to ego_lane_center_y (avoids double-counting yaw*sin(yaw0) + v_lat).
                    const double max_lat_step = 1.2 * dt_s;
                    double d_lat = 0.0;
                    if (std::fabs(lat_off) > 1e-6) {
                        const double step = std::min(std::fabs(lat_off), max_lat_step);
                        d_lat = (lat_off > 0.0) ? -step : step;
                        lat_off += d_lat;
                    }
                    const double v_lon_e = (*agent.vx) * cos_e + (*agent.vy) * sin_e;
                    x += v_lon_e * cos_e * dt_s + d_lat * lat_unit_x;
                    y += v_lon_e * sin_e * dt_s + d_lat * lat_unit_y;
                } else if (z == static_cast<size_t>(ManeuverMode::KeepLane)) {
                    // KeepLane follows the ego lane tangent (aligned lane-keeping, not unbounded drift)
                    const double v_lon_e = (*agent.vx) * cos_e + (*agent.vy) * sin_e;
                    if (std::fabs(wrapAngleRad(yaw0 - ego_h)) <= 0.75) {
                        x += v_lon_e * cos_e * dt_s;
                        y += v_lon_e * sin_e * dt_s;
                    } else {
                        x += v_mid * cos0 * dt_s;
                        y += v_mid * sin0 * dt_s;
                    }
                } else if (z == static_cast<size_t>(ManeuverMode::Turn)) {
                    const double yaw_rate = 0.35;
                    yaw += yaw_rate * dt_s;
                    x += v_mid * std::cos(yaw) * dt_s;
                    y += v_mid * std::sin(yaw) * dt_s;
                } else {
                    x += v_mid * cos0 * dt_s;
                    y += v_mid * sin0 * dt_s;
                }

                v = v_next;
                traj[static_cast<size_t>(k)].time_offset_s = t;
                traj[static_cast<size_t>(k)].x += pz * x;
                traj[static_cast<size_t>(k)].y += pz * y;
            }
        }

        return traj;
    }

} // namespace MPC_POMDP::interaction
