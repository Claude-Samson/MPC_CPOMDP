#include "adapters/TrajectoryPlannerAdapter.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <utility>

namespace MPC_POMDP::adapters {

    namespace {

        bool isEgoValid(const interaction::InteractionScene& scene) {
            const auto st = interaction::validateAgentState(scene.ego, scene.timestamp);
            return st == interaction::ObservationStatus::Valid ||
                   st == interaction::ObservationStatus::LowConfidence;
        }

        const interaction::AgentKinematicState* findClosestLeadAgent(
            const interaction::InteractionScene& scene
        ) {
            const double ego_yaw = scene.ego.yaw.value_or(scene.road.ego_lane_heading);
            const double ce = std::cos(ego_yaw);
            const double se = std::sin(ego_yaw);
            const double lane_half = 0.65 * scene.road.lane_width;

            const interaction::AgentKinematicState* best = nullptr;
            double best_lon = std::numeric_limits<double>::infinity();

            for (const auto& ag : scene.agents) {
                const auto st = interaction::validateAgentState(ag, scene.timestamp);
                if (st != interaction::ObservationStatus::Valid &&
                    st != interaction::ObservationStatus::LowConfidence) {
                    continue;
                }
                const double dx = ag.x - scene.ego.x;
                const double dy = ag.y - scene.ego.y;
                const double lon = dx * ce + dy * se;
                const double lat = std::fabs(-dx * se + dy * ce);
                if (lon > 0.5 && lat <= lane_half && lon < best_lon) {
                    best_lon = lon;
                    best = &ag;
                }
            }
            return best;
        }

        double maxVehicleHalfWidth(const VehicleModelSpec& vehicle) {
            double w = vehicle.width_m;
            if (vehicle.type == VehicleType::TractorSemitrailer) {
                w = std::max(w, vehicle.trailer_width_m);
            }
            return 0.5 * w;
        }

        Trajectory rolloutKinematicProfile(
            const interaction::InteractionScene& scene,
            const VehicleModelSpec& vehicle,
            const RoadBoundarySpec& road_bounds,
            const double target_y_m,
            const double target_speed_mps,
            const double max_speed_mps,
            const double decel_cap_mps2,
            const std::optional<double> stop_line_x_m,
            const double stop_line_margin_m,
            const std::optional<int64_t> follow_lead_id,
            const double desired_time_headway_s,
            const double min_follow_gap_m,
            const std::vector<PredictedAgentOccupancy>& occupancies,
            const double horizon_s,
            const double dt_s,
            const std::string& label
        ) {
            Trajectory traj;
            traj.start_timestamp = scene.timestamp;
            traj.label = label;

            const int steps = std::max(1, static_cast<int>(std::round(horizon_s / dt_s)));
            traj.points.reserve(static_cast<size_t>(steps + 1));

            const auto& lim = vehicle.limits;
            const double v_cap = std::min({max_speed_mps, lim.max_speed_mps, road_bounds.speed_limit_mps});
            const double eff_decel_cap = std::min(decel_cap_mps2, lim.max_decel_mps2);
            const double half_w = maxVehicleHalfWidth(vehicle);
            const double safe_y_min = road_bounds.y_min_m + half_w + 0.12;
            const double safe_y_max = road_bounds.y_max_m - half_w - 0.12;
            const double clamped_target_y = (safe_y_min <= safe_y_max)
                ? std::clamp(target_y_m, safe_y_min, safe_y_max)
                : 0.5 * (road_bounds.y_min_m + road_bounds.y_max_m);

            // Locate lead occupancy track if follow_lead_id is active
            const PredictedAgentOccupancy* lead_occ = nullptr;
            if (follow_lead_id.has_value()) {
                for (const auto& o : occupancies) {
                    if (o.agent_id == *follow_lead_id) {
                        lead_occ = &o;
                        break;
                    }
                }
            }

            TrajectoryPoint cur;
            cur.t = 0.0;
            cur.x = scene.ego.x;
            cur.y = scene.ego.y;
            cur.v = std::clamp(scene.ego.speed().value_or(0.0), 0.0, v_cap);
            cur.yaw = scene.ego.yaw.value_or(scene.road.ego_lane_heading);
            cur.trailer_yaw = cur.yaw;
            cur.a = std::clamp(scene.ego.ax.value_or(0.0), -eff_decel_cap, lim.max_accel_mps2);
            cur.kappa = 0.0;

            auto computeDesiredAccel = [&](const TrajectoryPoint& s, const size_t k) -> double {
                // 1. Speed tracking acceleration
                double a_des = std::clamp(1.2 * (target_speed_mps - s.v), -eff_decel_cap, lim.max_accel_mps2);

                // 2. Yield stop-line braking constraint
                if (stop_line_x_m.has_value()) {
                    const double front_x = s.x + 0.5 * vehicle.length_m * std::cos(s.yaw);
                    const double dist_to_stop = (*stop_line_x_m - stop_line_margin_m) - front_x;
                    if (dist_to_stop <= 0.05) {
                        a_des = std::min(a_des, -eff_decel_cap);
                    } else {
                        // Safe speed envelope v_allow = sqrt(2 * a_comfort * dist_to_stop)
                        const double a_req = -(s.v * s.v) / (2.0 * std::max(0.1, dist_to_stop));
                        // Smoothly blend braking when within comfort stopping range
                        if (dist_to_stop < (s.v * s.v) / (2.0 * std::max(0.5, 0.75 * lim.comfort_decel_mps2)) + 1.5) {
                            a_des = std::min(a_des, std::max(-eff_decel_cap, a_req - 0.35));
                        }
                    }
                }

                // 3. Lead-vehicle car-following headway controller
                if (lead_occ != nullptr && k < lead_occ->boxes.size()) {
                    const auto& lbox = lead_occ->boxes[k];
                    const double net_gap = (lbox.box.cx - 0.5 * lbox.box.length) -
                                           (s.x + 0.5 * vehicle.length_m);
                    const double lead_v = std::max(0.0, lbox.vx);
                    const double desired_gap = min_follow_gap_m + s.v * desired_time_headway_s;
                    const double v_close = s.v - lead_v;

                    if (net_gap <= min_follow_gap_m) {
                        a_des = std::min(a_des, -eff_decel_cap);
                    } else if (net_gap < desired_gap + 4.0) {
                        const double gap_err = net_gap - desired_gap;
                        const double a_follow = 0.65 * gap_err - 1.10 * v_close;
                        // Also guarantee kinematic braking before lead rear bumper if closing fast
                        double a_kin = a_follow;
                        if (v_close > 0.2) {
                            const double brake_dist = std::max(0.2, net_gap - 1.5);
                            a_kin = std::min(a_kin, -(v_close * v_close) / (2.0 * brake_dist) - 0.2);
                        }
                        a_des = std::min(a_des, std::clamp(a_kin, -eff_decel_cap, lim.max_accel_mps2));
                    }
                }

                return std::clamp(a_des, -eff_decel_cap, lim.max_accel_mps2);
            };

            // Initialize t=0 acceleration consistently to avoid step-0 jerk spikes
            cur.a = computeDesiredAccel(cur, 0);
            traj.points.push_back(cur);

            for (int k = 1; k <= steps; ++k) {
                const TrajectoryPoint& prev = traj.points.back();
                const double a_des = computeDesiredAccel(prev, static_cast<size_t>(k - 1));

                // Jerk-limited acceleration update
                const double max_da = (lim.max_jerk_mps3 * 0.90) * dt_s;
                double a_next = std::clamp(a_des, prev.a - max_da, prev.a + max_da);
                a_next = std::clamp(a_next, -eff_decel_cap, lim.max_accel_mps2);

                // Avoid reversing below v = 0 while strictly respecting jerk limit
                double v_next = prev.v + 0.5 * (prev.a + a_next) * dt_s;
                if (prev.v <= 1e-4 && a_next <= 0.0) {
                    v_next = 0.0;
                    a_next = std::clamp(0.0, prev.a - max_da, prev.a + max_da);
                } else if (v_next < 0.0) {
                    v_next = 0.0;
                    // Smoothly ramp deceleration toward zero without violating max_jerk
                    const double a_req = -2.0 * prev.v / dt_s - prev.a;
                    a_next = std::clamp(std::min(0.0, a_req), prev.a - max_da, prev.a + max_da);
                    a_next = std::clamp(a_next, -eff_decel_cap, 0.0);
                } else if (v_next > v_cap) {
                    v_next = v_cap;
                    a_next = std::clamp(0.0, prev.a - max_da, prev.a + max_da);
                }

                // Curvature-limited critically/overdamped lateral lane tracking toward clamped_target_y
                double kappa_des = 0.0;
                const double v_mid = 0.5 * (prev.v + v_next);
                if (v_mid > 0.3) {
                    const double ey = clamped_target_y - prev.y;
                    const double ref_yaw = scene.road.ego_lane_heading;
                    const double epsi = interaction::wrapAngleRad(ref_yaw - prev.yaw);
                    // Overdamped spatial PD (zeta > 1.1) prevents road-boundary overshoot during lane changes
                    const double kp_y = (vehicle.type == VehicleType::TractorSemitrailer) ? 0.020 : 0.022;
                    const double kd_psi = (vehicle.type == VehicleType::TractorSemitrailer) ? 0.36 : 0.36;
                    const double speed_kappa_cap = std::min(lim.max_curvature_inv_m * 0.85,
                                                            (v_mid > 6.0) ? 0.065 : lim.max_curvature_inv_m * 0.85);
                    kappa_des = std::clamp(kp_y * ey + kd_psi * epsi, -speed_kappa_cap, speed_kappa_cap);
                }

                const double max_dk = (lim.max_curvature_rate * 0.90) * dt_s;
                const double kappa_next = std::clamp(kappa_des, prev.kappa - max_dk, prev.kappa + max_dk);
                const double kappa_mid = 0.5 * (prev.kappa + kappa_next);

                const double yaw_rate = v_mid * kappa_mid;
                const double yaw_next = interaction::wrapAngleRad(prev.yaw + yaw_rate * dt_s);
                const double yaw_mid = prev.yaw + 0.5 * interaction::wrapAngleRad(yaw_next - prev.yaw);

                double trailer_yaw_next = yaw_next;
                if (vehicle.type == VehicleType::TractorSemitrailer) {
                    // Single-articulated semitrailer kinematics:
                    // d(psi_2)/dt = (v / L_2) * sin(psi_1 - psi_2) - (h / L_2) * d(psi_1)/dt * cos(psi_1 - psi_2)
                    const double diff = interaction::wrapAngleRad(yaw_mid - prev.trailer_yaw);
                    const double L2 = std::max(1.0, vehicle.trailer_wheelbase_m);
                    const double dpsi_trailer = (v_mid / L2) * std::sin(diff) -
                                                (vehicle.hitch_offset_from_rear_m / L2) * yaw_rate * std::cos(diff);
                    trailer_yaw_next = interaction::wrapAngleRad(prev.trailer_yaw + dpsi_trailer * dt_s);
                }

                TrajectoryPoint next;
                next.t = k * dt_s;
                next.x = prev.x + v_mid * std::cos(yaw_mid) * dt_s;
                next.y = prev.y + v_mid * std::sin(yaw_mid) * dt_s;
                next.v = v_next;
                next.yaw = yaw_next;
                next.a = a_next;
                next.kappa = kappa_next;
                next.trailer_yaw = trailer_yaw_next;

                traj.points.push_back(next);
            }

            return traj;
        }

    } // namespace

    // =========================================================================
    // KinematicTrajectoryOptimizer
    // =========================================================================

    OptimizerOutput KinematicTrajectoryOptimizer::optimize(
        const interaction::InteractionScene& scene,
        const BehaviorTrajectoryConstraints& constraints,
        const VehicleModelSpec& vehicle,
        const std::vector<PredictedAgentOccupancy>& occupancies,
        const double horizon_s,
        const double dt_s
    ) const {
        OptimizerOutput out;
        if (!isEgoValid(scene) || horizon_s <= 0.0 || dt_s <= 0.0) {
            out.converged = false;
            out.message = "Invalid ego state or horizon parameters";
            return out;
        }

        RoadBoundarySpec bounds;
        bounds.y_min_m = constraints.corridor_y_min_m;
        bounds.y_max_m = constraints.corridor_y_max_m;
        bounds.speed_limit_mps = constraints.max_speed_mps;

        out.trajectory = rolloutKinematicProfile(
            scene,
            vehicle,
            bounds,
            constraints.target_y_m,
            constraints.target_speed_mps,
            constraints.max_speed_mps,
            constraints.preferred_decel_mps2,
            constraints.yield_stop_line_x_m,
            0.60, // Built-in safety standoff ahead of stop-line
            constraints.follow_lead_agent_id,
            constraints.desired_time_headway_s,
            constraints.min_follow_gap_m,
            occupancies,
            horizon_s,
            dt_s,
            std::string("Primary_") + decision::toString(constraints.source_behavior)
        );
        out.converged = !out.trajectory.empty();
        out.message = out.converged ? "KinematicTrajectoryOptimizer converged" : "Failed to generate trajectory";
        return out;
    }

    // =========================================================================
    // TrajectoryPlannerAdapter
    // =========================================================================

    TrajectoryPlannerAdapter::TrajectoryPlannerAdapter(
        const TrajectoryAdapterConfig& config,
        const VehicleModelSpec& vehicle,
        std::shared_ptr<ITrajectoryOptimizer> optimizer
    ) : config_(config),
        vehicle_(vehicle),
        optimizer_(optimizer ? std::move(optimizer) : std::make_shared<KinematicTrajectoryOptimizer>()),
        verifier_(config.safety_config) {}

    void TrajectoryPlannerAdapter::setConfig(const TrajectoryAdapterConfig& config) {
        config_ = config;
        verifier_.setConfig(config.safety_config);
    }

    void TrajectoryPlannerAdapter::setOptimizer(std::shared_ptr<ITrajectoryOptimizer> optimizer) {
        if (optimizer) {
            optimizer_ = std::move(optimizer);
        }
    }

    BehaviorTrajectoryConstraints TrajectoryPlannerAdapter::translateDecision(
        const interaction::InteractionScene& scene,
        const decision::DecisionResult& dec
    ) const {
        BehaviorTrajectoryConstraints c;
        c.source_behavior = dec.behavior;
        c.from_decision_fallback = dec.fallback_triggered;
        c.corridor_y_min_m = config_.road_bounds.y_min_m;
        c.corridor_y_max_m = config_.road_bounds.y_max_m;
        c.max_speed_mps = std::min(config_.road_bounds.speed_limit_mps, vehicle_.limits.max_speed_mps);
        c.target_y_m = scene.road.ego_lane_center_y;
        c.preferred_decel_mps2 = vehicle_.limits.comfort_decel_mps2;
        c.desired_time_headway_s = config_.desired_time_headway_s;
        c.min_follow_gap_m = config_.min_follow_gap_m;
        c.active_conflict_zones = scene.conflict_zones;

        const double v0 = scene.ego.speed().value_or(0.0);
        const auto* lead = findClosestLeadAgent(scene);

        // Compute nearest upcoming conflict zone stop-line if any
        std::optional<double> conflict_stop_x;
        for (const auto& cz : scene.conflict_zones) {
            const double entry_x = cz.center_x - cz.half_length_x - config_.yield_stopline_standoff_m;
            if (entry_x > scene.ego.x) {
                if (!conflict_stop_x.has_value() || entry_x < *conflict_stop_x) {
                    conflict_stop_x = entry_x;
                }
            }
        }

        switch (dec.behavior) {
            case decision::EgoBehavior::Keep:
                c.target_speed_mps = std::min(c.max_speed_mps, std::max(v0, scene.road.speed_limit * 0.90));
                if (lead) {
                    c.follow_lead_agent_id = lead->id;
                }
                break;

            case decision::EgoBehavior::Proceed:
                c.target_speed_mps = std::min(c.max_speed_mps, std::max(v0, scene.road.speed_limit * 0.95));
                if (lead) {
                    c.follow_lead_agent_id = lead->id;
                }
                break;

            case decision::EgoBehavior::Follow:
                c.target_speed_mps = lead ? std::min(c.max_speed_mps, lead->speed().value_or(v0)) : v0;
                if (lead) {
                    c.follow_lead_agent_id = lead->id;
                }
                break;

            case decision::EgoBehavior::Yield:
                c.target_speed_mps = 0.0;
                c.preferred_decel_mps2 = std::min(vehicle_.limits.max_decel_mps2 * 0.85,
                                                  vehicle_.limits.comfort_decel_mps2 * 1.15);
                if (conflict_stop_x.has_value()) {
                    c.yield_stop_line_x_m = *conflict_stop_x;
                } else if (lead) {
                    c.follow_lead_agent_id = lead->id;
                } else {
                    // Stop cleanly within comfort stopping distance ahead
                    const double stop_dist = (v0 * v0) / (2.0 * std::max(1.0, vehicle_.limits.comfort_decel_mps2)) + 3.0;
                    c.yield_stop_line_x_m = scene.ego.x + 0.5 * vehicle_.length_m + stop_dist;
                }
                break;

            case decision::EgoBehavior::Merge:
                c.target_y_m = scene.road.ego_lane_center_y + config_.merge_lane_offset_m;
                c.merge_target_lane_y_m = c.target_y_m;
                c.target_speed_mps = std::min(c.max_speed_mps, std::max(v0, scene.road.speed_limit * 0.85));
                if (lead) {
                    c.follow_lead_agent_id = lead->id;
                }
                break;

            case decision::EgoBehavior::Overtake:
                c.target_y_m = scene.road.ego_lane_center_y + config_.overtake_lateral_offset_m;
                c.target_speed_mps = c.max_speed_mps;
                if (lead) {
                    c.overtake_target_agent_id = lead->id;
                }
                break;

            case decision::EgoBehavior::Abort:
            case decision::EgoBehavior::Count:
                c.target_y_m = scene.road.ego_lane_center_y;
                c.target_speed_mps = 0.0;
                c.preferred_decel_mps2 = vehicle_.limits.max_decel_mps2 * 0.90;
                if (lead) {
                    c.follow_lead_agent_id = lead->id;
                }
                if (conflict_stop_x.has_value()) {
                    c.yield_stop_line_x_m = *conflict_stop_x;
                }
                break;
        }

        return c;
    }

    Trajectory TrajectoryPlannerAdapter::generateFallbackStopTrajectory(
        const interaction::InteractionScene& scene,
        const BehaviorTrajectoryConstraints& constraints
    ) const {
        const auto* lead = findClosestLeadAgent(scene);
        const std::optional<int64_t> lead_id = lead ? std::optional<int64_t>(lead->id) : std::nullopt;
        const auto occupancies = IndependentSafetyVerifier::buildSceneOccupancies(
            scene, {}, config_.horizon_s, config_.dt_s
        );

        return rolloutKinematicProfile(
            scene,
            vehicle_,
            config_.road_bounds,
            scene.road.ego_lane_center_y,
            0.0, // Minimum-Risk-Maneuver: bring vehicle smoothly to rest in safe lane
            std::min(config_.road_bounds.speed_limit_mps, vehicle_.limits.max_speed_mps),
            vehicle_.limits.max_decel_mps2 * 0.90,
            constraints.yield_stop_line_x_m,
            0.50,
            lead_id,
            config_.desired_time_headway_s,
            config_.min_follow_gap_m,
            occupancies,
            config_.horizon_s,
            config_.dt_s,
            "Fallback_MRM_SafeStop"
        );
    }

    TrajectoryPlanResult TrajectoryPlannerAdapter::planAndVerify(
        const interaction::InteractionScene& scene,
        const decision::DecisionResult& dec
    ) const {
        const auto t0 = std::chrono::steady_clock::now();
        TrajectoryPlanResult result;
        result.timestamp = scene.timestamp;

        if (!isEgoValid(scene) || config_.horizon_s <= 0.0 || config_.dt_s <= 0.0) {
            result.status = TrajectoryPlannerStatus::InvalidInput;
            result.fallback_triggered = true;
            result.fallback_reason = "Invalid ego kinematic state or trajectory horizon configuration";
            result.total_time_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t0
            ).count();
            return result;
        }

        // 1. Translate Layer 3 behavior decision -> Layer 4 continuous constraints
        result.constraints = translateDecision(scene, dec);

        // 2. Build predicted occupancies for ALL scene agents (key interactive + non-selected)
        result.predicted_occupancies = IndependentSafetyVerifier::buildSceneOccupancies(
            scene, dec.agent_beliefs, config_.horizon_s, config_.dt_s
        );

        // 3. Run primary continuous trajectory optimizer
        const OptimizerOutput opt_out = optimizer_->optimize(
            scene,
            result.constraints,
            vehicle_,
            result.predicted_occupancies,
            config_.horizon_s,
            config_.dt_s
        );

        // 4. Independent Layer 5 safety verification on primary trajectory
        if (opt_out.converged) {
            result.primary_safety = verifier_.verify(
                opt_out.trajectory,
                vehicle_,
                config_.road_bounds,
                result.predicted_occupancies,
                result.constraints.yield_stop_line_x_m
            );
            if (result.primary_safety.safe) {
                result.trajectory = opt_out.trajectory;
                result.final_safety = result.primary_safety;
                result.status = TrajectoryPlannerStatus::Success;
                result.fallback_triggered = false;
                result.total_time_ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - t0
                ).count();
                return result;
            }
        }

        // 5. Primary optimizer failed OR Layer 5 safety verifier rejected primary trajectory:
        //    NEVER relax C-POMDP epsilon; execute deterministic MRM safe-stop fallback and verify it.
        result.fallback_triggered = true;
        result.fallback_reason = !opt_out.converged
            ? ("Primary trajectory optimizer failed: " + opt_out.message)
            : ("Layer 5 independent safety verifier rejected primary trajectory (" +
               std::to_string(result.primary_safety.violations.size()) + " violations)");

        const Trajectory fb_traj = generateFallbackStopTrajectory(scene, result.constraints);
        const SafetyVerificationReport fb_safety = verifier_.verify(
            fb_traj,
            vehicle_,
            config_.road_bounds,
            result.predicted_occupancies,
            result.constraints.yield_stop_line_x_m
        );

        result.trajectory = fb_traj;
        result.final_safety = fb_safety;
        if (fb_safety.safe) {
            result.status = !opt_out.converged
                ? TrajectoryPlannerStatus::OptimizerFailedFallbackUsed
                : TrajectoryPlannerStatus::SafetyRejectedFallbackUsed;
        } else {
            result.status = TrajectoryPlannerStatus::FallbackAlsoUnsafe;
        }

        result.total_time_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0
        ).count();
        return result;
    }

} // namespace MPC_POMDP::adapters
