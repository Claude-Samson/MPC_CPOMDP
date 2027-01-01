#include "adapters/SafetyVerifierAdapter.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <sstream>
#include <unordered_map>

#include "interaction/ResponseModel.hpp"

namespace MPC_POMDP::adapters {

    namespace {

        double dot2(const Point2D& a, const Point2D& b) {
            return a.x * b.x + a.y * b.y;
        }

        Point2D sub2(const Point2D& a, const Point2D& b) {
            return Point2D{a.x - b.x, a.y - b.y};
        }

        double pointToSegmentDistSq(const Point2D& p, const Point2D& a, const Point2D& b) {
            const Point2D ab = sub2(b, a);
            const Point2D ap = sub2(p, a);
            const double ab_len_sq = dot2(ab, ab);
            if (ab_len_sq <= 1e-18) {
                return dot2(ap, ap);
            }
            const double t = std::clamp(dot2(ap, ab) / ab_len_sq, 0.0, 1.0);
            const Point2D proj{a.x + t * ab.x, a.y + t * ab.y};
            const Point2D d = sub2(p, proj);
            return dot2(d, d);
        }

        bool satOverlapCorners(const std::array<Point2D, 4>& ca, const std::array<Point2D, 4>& cb) {
            auto testAxes = [&](const std::array<Point2D, 4>& poly) -> bool {
                for (size_t i = 0; i < 2; ++i) {
                    const Point2D edge = sub2(poly[(i + 1) % 4], poly[i]);
                    const Point2D axis{-edge.y, edge.x}; // Normal
                    const double norm = std::hypot(axis.x, axis.y);
                    if (norm <= 1e-15) continue;
                    const Point2D n{axis.x / norm, axis.y / norm};

                    double min_a = std::numeric_limits<double>::infinity();
                    double max_a = -std::numeric_limits<double>::infinity();
                    for (const auto& p : ca) {
                        const double proj = dot2(p, n);
                        min_a = std::min(min_a, proj);
                        max_a = std::max(max_a, proj);
                    }

                    double min_b = std::numeric_limits<double>::infinity();
                    double max_b = -std::numeric_limits<double>::infinity();
                    for (const auto& p : cb) {
                        const double proj = dot2(p, n);
                        min_b = std::min(min_b, proj);
                        max_b = std::max(max_b, proj);
                    }

                    if (max_a < min_b || max_b < min_a) {
                        return false; // Separating axis found
                    }
                }
                return true;
            };

            return testAxes(ca) && testAxes(cb);
        }

        const PredictedOccupancyBox* findNearestBox(
            const PredictedAgentOccupancy& occ,
            const double t,
            const double max_dt_match
        ) {
            const PredictedOccupancyBox* best = nullptr;
            double best_diff = max_dt_match;
            for (const auto& b : occ.boxes) {
                const double diff = std::fabs(b.time_offset_s - t);
                if (diff <= best_diff) {
                    best_diff = diff;
                    best = &b;
                }
            }
            return best;
        }

    } // namespace

    // =========================================================================
    // OrientedBox2D & Exact SAT Geometry
    // =========================================================================

    std::array<Point2D, 4> OrientedBox2D::corners() const {
        const double hl = 0.5 * length;
        const double hw = 0.5 * width;
        const double c = std::cos(yaw);
        const double s = std::sin(yaw);

        auto toWorld = [&](const double lx, const double ly) {
            return Point2D{cx + lx * c - ly * s, cy + lx * s + ly * c};
        };

        return {
            toWorld(+hl, +hw),
            toWorld(+hl, -hw),
            toWorld(-hl, -hw),
            toWorld(-hl, +hw)
        };
    }

    bool obbOverlap(const OrientedBox2D& a, const OrientedBox2D& b, const double margin_m) {
        if (margin_m <= 0.0) {
            return satOverlapCorners(a.corners(), b.corners());
        }
        return obbMinDistance(a, b) <= margin_m;
    }

    double obbMinDistance(const OrientedBox2D& a, const OrientedBox2D& b) {
        const auto ca = a.corners();
        const auto cb = b.corners();
        if (satOverlapCorners(ca, cb)) {
            return 0.0;
        }

        double min_dist_sq = std::numeric_limits<double>::infinity();
        for (size_t i = 0; i < 4; ++i) {
            for (size_t j = 0; j < 4; ++j) {
                min_dist_sq = std::min(min_dist_sq, pointToSegmentDistSq(ca[i], cb[j], cb[(j + 1) % 4]));
                min_dist_sq = std::min(min_dist_sq, pointToSegmentDistSq(cb[i], ca[j], ca[(j + 1) % 4]));
            }
        }
        return std::sqrt(std::max(0.0, min_dist_sq));
    }

    // =========================================================================
    // IndependentSafetyVerifier (Layer 5)
    // =========================================================================

    IndependentSafetyVerifier::IndependentSafetyVerifier(const SafetyCheckConfig& config)
        : config_(config) {}

    std::vector<OrientedBox2D> IndependentSafetyVerifier::extractEgoFootprints(
        const TrajectoryPoint& pt,
        const VehicleModelSpec& vehicle
    ) {
        std::vector<OrientedBox2D> bodies;
        bodies.reserve(vehicle.type == VehicleType::TractorSemitrailer ? 2 : 1);

        // Body 0: Passenger car or tractor
        bodies.push_back(OrientedBox2D{pt.x, pt.y, pt.yaw, vehicle.length_m, vehicle.width_m});

        if (vehicle.type == VehicleType::TractorSemitrailer) {
            // Fifth-wheel hitch behind tractor center
            const double hx = pt.x - vehicle.hitch_offset_from_rear_m * std::cos(pt.yaw);
            const double hy = pt.y - vehicle.hitch_offset_from_rear_m * std::sin(pt.yaw);

            // Trailer geometric center behind hitch along trailer_yaw
            const double center_behind_hitch = 0.5 * vehicle.trailer_length_m - vehicle.trailer_front_overhang_m;
            const double tx = hx - center_behind_hitch * std::cos(pt.trailer_yaw);
            const double ty = hy - center_behind_hitch * std::sin(pt.trailer_yaw);

            bodies.push_back(OrientedBox2D{
                tx, ty, pt.trailer_yaw, vehicle.trailer_length_m, vehicle.trailer_width_m
            });
        }
        return bodies;
    }

    std::vector<PredictedAgentOccupancy> IndependentSafetyVerifier::buildSceneOccupancies(
        const interaction::InteractionScene& scene,
        const std::vector<interaction::AgentIntentBelief>& key_beliefs,
        const double horizon_s,
        const double dt_s
    ) {
        std::vector<PredictedAgentOccupancy> out;
        if (horizon_s <= 0.0 || dt_s <= 0.0) {
            return out;
        }

        std::unordered_map<int64_t, const interaction::AgentIntentBelief*> belief_map;
        for (const auto& b : key_beliefs) {
            if (b.valid && b.isValidProbabilityVector()) {
                belief_map[b.agent_id] = &b;
            }
        }

        for (const auto& ag : scene.agents) {
            const auto obs_status = interaction::validateAgentState(ag, scene.timestamp);
            if (obs_status != interaction::ObservationStatus::Valid &&
                obs_status != interaction::ObservationStatus::LowConfidence) {
                continue;
            }

            const double ag_len = ag.length.value_or(4.5);
            const double ag_wid = ag.width.value_or(1.9);
            const double ag_vx = ag.vx.value_or(0.0);
            const double ag_vy = ag.vy.value_or(0.0);
            const double ag_yaw0 = ag.yaw.value_or(std::atan2(ag_vy, ag_vx));

            PredictedAgentOccupancy occ;
            occ.agent_id = ag.id;

            auto it = belief_map.find(ag.id);
            std::vector<interaction::PredictedPoint2D> rollout;
            if (it != belief_map.end()) {
                occ.is_key_interactive = true;
                rollout = interaction::predictBeliefWeightedTrajectory(
                    scene, ag, it->second->mode_probabilities, horizon_s, dt_s
                );
            } else {
                occ.is_key_interactive = false;
                rollout = interaction::predictConstantVelocityTrajectory(ag, horizon_s, dt_s);
            }

            occ.boxes.reserve(rollout.size());
            for (size_t k = 0; k < rollout.size(); ++k) {
                double yaw_k = ag_yaw0;
                double vx_k = ag_vx;
                double vy_k = ag_vy;
                if (k > 0) {
                    const double dt = rollout[k].time_offset_s - rollout[k - 1].time_offset_s;
                    if (dt > 1e-6) {
                        vx_k = (rollout[k].x - rollout[k - 1].x) / dt;
                        vy_k = (rollout[k].y - rollout[k - 1].y) / dt;
                        if (std::hypot(vx_k, vy_k) > 0.25) {
                            yaw_k = std::atan2(vy_k, vx_k);
                        }
                    }
                }
                occ.boxes.push_back(PredictedOccupancyBox{
                    rollout[k].time_offset_s,
                    ag.id,
                    OrientedBox2D{rollout[k].x, rollout[k].y, yaw_k, ag_len, ag_wid},
                    vx_k,
                    vy_k,
                    1.0
                });
            }
            out.push_back(std::move(occ));
        }

        return out;
    }

    SafetyVerificationReport IndependentSafetyVerifier::verify(
        const Trajectory& trajectory,
        const VehicleModelSpec& vehicle,
        const RoadBoundarySpec& road_bounds,
        const std::vector<PredictedAgentOccupancy>& occupancies,
        const std::optional<double> active_stop_line_x
    ) const {
        SafetyVerificationReport report;

        auto addViolation = [&](
            const SafetyViolationType type,
            const size_t step,
            const double t,
            const int64_t agent_id,
            const double measured,
            const double limit,
            const std::string& msg
        ) {
            report.violations.push_back(SafetyViolationDetail{
                type, step, t, agent_id, measured, limit, msg
            });
        };

        if (trajectory.points.size() < 2) {
            addViolation(
                SafetyViolationType::EmptyOrInvalidTrajectory, 0, 0.0, -1,
                static_cast<double>(trajectory.points.size()), 2.0,
                "Trajectory must contain at least 2 points"
            );
            report.safe = false;
            return report;
        }

        const auto& lim = vehicle.limits;
        const double effective_v_max = std::min(lim.max_speed_mps, road_bounds.speed_limit_mps);
        const size_t N = trajectory.points.size();

        // 1. Validate finiteness, monotonicity, dynamics, continuity, road boundaries, stoppability
        for (size_t k = 0; k < N; ++k) {
            const auto& pt = trajectory.points[k];
            if (!std::isfinite(pt.t) || !std::isfinite(pt.x) || !std::isfinite(pt.y) ||
                !std::isfinite(pt.v) || !std::isfinite(pt.yaw) || !std::isfinite(pt.a) ||
                !std::isfinite(pt.kappa) || !std::isfinite(pt.trailer_yaw)) {
                addViolation(
                    SafetyViolationType::EmptyOrInvalidTrajectory, k, pt.t, -1,
                    0.0, 0.0, "Non-finite trajectory state"
                );
                report.safe = false;
                return report;
            }

            report.max_speed_mps = std::max(report.max_speed_mps, pt.v);
            if (pt.a > 0.0) report.max_accel_mps2 = std::max(report.max_accel_mps2, pt.a);
            if (pt.a < 0.0) report.max_decel_mps2 = std::max(report.max_decel_mps2, -pt.a);
            report.max_curvature_inv_m = std::max(report.max_curvature_inv_m, std::fabs(pt.kappa));

            if (pt.v < lim.min_speed_mps - config_.dynamics_tol ||
                pt.v > effective_v_max + config_.dynamics_tol) {
                addViolation(
                    SafetyViolationType::SpeedLimitExceeded, k, pt.t, -1,
                    pt.v, effective_v_max, "Trajectory speed exceeds allowed speed limit"
                );
            }

            if (pt.a > lim.max_accel_mps2 + config_.dynamics_tol ||
                pt.a < -lim.max_decel_mps2 - config_.dynamics_tol) {
                addViolation(
                    SafetyViolationType::DynamicsLimitExceeded, k, pt.t, -1,
                    pt.a, (pt.a > 0.0 ? lim.max_accel_mps2 : -lim.max_decel_mps2),
                    "Longitudinal acceleration/deceleration exceeds vehicle limit"
                );
            }

            if (std::fabs(pt.kappa) > lim.max_curvature_inv_m + config_.dynamics_tol) {
                addViolation(
                    SafetyViolationType::DynamicsLimitExceeded, k, pt.t, -1,
                    std::fabs(pt.kappa), lim.max_curvature_inv_m,
                    "Path curvature exceeds vehicle steering limit"
                );
            }

            if (vehicle.type == VehicleType::TractorSemitrailer) {
                const double artic = std::fabs(interaction::wrapAngleRad(pt.yaw - pt.trailer_yaw));
                report.max_articulation_rad = std::max(report.max_articulation_rad, artic);
                if (artic > lim.max_articulation_rad + config_.dynamics_tol) {
                    addViolation(
                        SafetyViolationType::ArticulationLimitExceeded, k, pt.t, -1,
                        artic, lim.max_articulation_rad,
                        "Articulation angle exceeds jackknife safety bound"
                    );
                }
            }

            // Timing, jerk, curvature-rate & kinematic continuity vs previous point
            if (k > 0) {
                const auto& prev = trajectory.points[k - 1];
                const double dt = pt.t - prev.t;
                if (dt <= 1e-6) {
                    addViolation(
                        SafetyViolationType::NonMonotonicTime, k, pt.t, -1,
                        dt, 1e-6, "Trajectory timestamps are not strictly increasing"
                    );
                    continue;
                }

                const double jerk = std::fabs(pt.a - prev.a) / dt;
                report.max_jerk_mps3 = std::max(report.max_jerk_mps3, jerk);
                if (jerk > lim.max_jerk_mps3 + 0.1) {
                    addViolation(
                        SafetyViolationType::DynamicsLimitExceeded, k, pt.t, -1,
                        jerk, lim.max_jerk_mps3, "Longitudinal jerk exceeds vehicle limit"
                    );
                }

                const double dk = std::fabs(pt.kappa - prev.kappa) / dt;
                if (dk > lim.max_curvature_rate + 0.05) {
                    addViolation(
                        SafetyViolationType::DynamicsLimitExceeded, k, pt.t, -1,
                        dk, lim.max_curvature_rate, "Curvature rate exceeds steering rate limit"
                    );
                }

                const double v_mid = 0.5 * (prev.v + pt.v);
                const double yaw_mid = prev.yaw + 0.5 * interaction::wrapAngleRad(pt.yaw - prev.yaw);
                const double pred_x = prev.x + v_mid * std::cos(yaw_mid) * dt;
                const double pred_y = prev.y + v_mid * std::sin(yaw_mid) * dt;
                const double pos_err = std::hypot(pt.x - pred_x, pt.y - pred_y);
                if (pos_err > config_.continuity_pos_tol_m) {
                    addViolation(
                        SafetyViolationType::StateDiscontinuity, k, pt.t, -1,
                        pos_err, config_.continuity_pos_tol_m,
                        "Position discontinuity exceeds kinematic integration tolerance"
                    );
                }

                const double pred_v = std::max(0.0, prev.v + 0.5 * (prev.a + pt.a) * dt);
                const double vel_err = std::fabs(pt.v - pred_v);
                if (vel_err > config_.continuity_vel_tol_mps) {
                    addViolation(
                        SafetyViolationType::StateDiscontinuity, k, pt.t, -1,
                        vel_err, config_.continuity_vel_tol_mps,
                        "Velocity discontinuity exceeds acceleration integration tolerance"
                    );
                }
            }

            // Full geometric footprint road-boundary check (all bodies, all corners)
            const auto ego_bodies = extractEgoFootprints(pt, vehicle);
            for (const auto& body : ego_bodies) {
                for (const auto& corner : body.corners()) {
                    const double over_min = road_bounds.y_min_m - corner.y;
                    const double over_max = corner.y - road_bounds.y_max_m;
                    const double exceed = std::max(over_min, over_max);
                    if (exceed > 0.0) {
                        report.max_road_boundary_violation_m = std::max(
                            report.max_road_boundary_violation_m, exceed
                        );
                    }
                    if (exceed > config_.road_boundary_tol_m) {
                        addViolation(
                            SafetyViolationType::RoadBoundaryExceeded, k, pt.t, -1,
                            exceed, config_.road_boundary_tol_m,
                            "Vehicle footprint corner exceeds drivable road lateral boundary"
                        );
                        break;
                    }
                }
            }

            // Stoppability before active yield stop-line
            if (active_stop_line_x.has_value() && config_.require_stoppability_before_stopline) {
                const double front_x = pt.x + 0.5 * vehicle.length_m * std::cos(pt.yaw);
                const double d_stop = (pt.v * pt.v) / (2.0 * std::max(0.5, lim.max_decel_mps2));
                const double margin = (*active_stop_line_x - config_.stop_line_margin_m) - (front_x + d_stop);
                report.min_stoppability_margin_m = std::min(report.min_stoppability_margin_m, margin);
                if (margin < -1e-3) {
                    addViolation(
                        SafetyViolationType::UnstoppableBeforeStopLine, k, pt.t, -1,
                        margin, 0.0, "Vehicle cannot stop before active yield stop-line"
                    );
                }
            }

            // Multi-agent predicted occupancy clearance & dynamic TTC (key + non-selected agents)
            const double match_tol = (N >= 2) ? (0.55 * std::max(0.05, trajectory.points[1].t - trajectory.points[0].t)) : 0.15;
            const double ego_vx = pt.v * std::cos(pt.yaw);
            const double ego_vy = pt.v * std::sin(pt.yaw);
            const double ce = std::cos(pt.yaw);
            const double se = std::sin(pt.yaw);

            for (const auto& occ : occupancies) {
                const PredictedOccupancyBox* box_ptr = findNearestBox(occ, pt.t, match_tol);
                if (!box_ptr) continue;

                double step_min_dist = std::numeric_limits<double>::infinity();
                for (const auto& body : ego_bodies) {
                    step_min_dist = std::min(step_min_dist, obbMinDistance(body, box_ptr->box));
                }

                report.min_obb_clearance_m = std::min(report.min_obb_clearance_m, step_min_dist);
                if (step_min_dist < config_.min_clearance_m) {
                    addViolation(
                        SafetyViolationType::OccupancyCollisionOrClearance, k, pt.t, occ.agent_id,
                        step_min_dist, config_.min_clearance_m,
                        "Ego footprint violates minimum clearance to predicted agent occupancy"
                    );
                }

                // Dynamic TTC along relative closing direction when laterally aligned
                const double dx = box_ptr->box.cx - pt.x;
                const double dy = box_ptr->box.cy - pt.y;
                const double lon_rel = dx * ce + dy * se;
                const double lat_rel = std::fabs(-dx * se + dy * ce);
                const double half_w_sum = 0.5 * (vehicle.width_m + box_ptr->box.width);

                if (lon_rel > 0.0 && lat_rel <= half_w_sum + config_.ttc_lateral_gate_m) {
                    const double rel_vx = ego_vx - box_ptr->vx;
                    const double rel_vy = ego_vy - box_ptr->vy;
                    const double center_dist = std::hypot(dx, dy);
                    if (center_dist > 1e-6) {
                        const double v_close = (rel_vx * dx + rel_vy * dy) / center_dist;
                        if (v_close > 0.3) {
                            const double ttc = step_min_dist / v_close;
                            report.min_ttc_s = std::min(report.min_ttc_s, ttc);
                            if (ttc < config_.min_ttc_s) {
                                addViolation(
                                    SafetyViolationType::LowTTC, k, pt.t, occ.agent_id,
                                    ttc, config_.min_ttc_s,
                                    "Dynamic TTC below safety threshold"
                                );
                            }
                        }
                    }
                }
            }
        }

        report.safe = report.violations.empty();
        return report;
    }

} // namespace MPC_POMDP::adapters
