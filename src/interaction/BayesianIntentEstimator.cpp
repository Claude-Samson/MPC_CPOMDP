#include "interaction/BayesianIntentEstimator.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace MPC_POMDP::interaction {

    namespace {

        constexpr double kInvTwo = 0.5;

        double gaussianLogPdf(const double x, const double mu, const double sigma) {
            const double z = (x - mu) / sigma;
            return -kInvTwo * z * z - std::log(sigma);
        }

        // Base off-diagonal transition weights P(z' | z, z' != z) reflecting plausible traffic transitions.
        // Rows: from mode z, Cols: to mode z'.
        constexpr double kOffDiagWeights[kNumManeuverModes][kNumManeuverModes] = {
            // KeepLane, Yield, Accelerate, Brake, Merge, Turn
            {0.00, 0.20, 0.20, 0.25, 0.20, 0.15}, // from KeepLane
            {0.30, 0.00, 0.20, 0.30, 0.10, 0.10}, // from Yield
            {0.35, 0.15, 0.00, 0.25, 0.15, 0.10}, // from Accelerate
            {0.30, 0.35, 0.15, 0.00, 0.10, 0.10}, // from Brake
            {0.45, 0.15, 0.15, 0.15, 0.00, 0.10}, // from Merge
            {0.35, 0.25, 0.15, 0.20, 0.05, 0.00}  // from Turn
        };

    } // namespace

    BayesianIntentEstimator::BayesianIntentEstimator(const BayesianIntentConfig& config) {
        setConfig(config);
    }

    void BayesianIntentEstimator::setConfig(const BayesianIntentConfig& config) {
        std::vector<double> prior = config.initial_prior;
        if (!normalizeProbabilityVector(prior)) {
            throw std::invalid_argument("BayesianIntentConfig::initial_prior must be a valid 6-mode probability vector");
        }
        if (config.mode_switch_rate_hz < 0.0 || !std::isfinite(config.mode_switch_rate_hz) ||
            config.max_stale_age_s <= 0.0 || config.max_missing_duration_s <= 0.0 ||
            config.min_confidence < 0.0 || config.full_confidence <= config.min_confidence ||
            config.full_confidence > 1.0) {
            throw std::invalid_argument("Invalid BayesianIntentConfig parameters");
        }
        config_ = config;
        config_.initial_prior = std::move(prior);
        ResponseModelConfig rm_cfg = config_.response_model;
        rm_cfg.mode_switch_rate_hz = config_.mode_switch_rate_hz;
        response_model_.setConfig(rm_cfg);
    }

    void BayesianIntentEstimator::reset() {
        tracks_.clear();
    }

    std::vector<double> BayesianIntentEstimator::predictPrior(
        const std::vector<double>& prev_belief,
        const double dt_s
    ) const {
        if (dt_s <= 0.0) {
            return prev_belief;
        }
        const double p_stay = std::clamp(std::exp(-config_.mode_switch_rate_hz * dt_s), 0.50, 0.995);
        const double p_switch = 1.0 - p_stay;

        std::vector<double> pred(kNumManeuverModes, 0.0);
        for (size_t z = 0; z < kNumManeuverModes; ++z) {
            const double bz = prev_belief[z];
            if (bz == 0.0) continue;
            pred[z] += bz * p_stay;
            for (size_t z_next = 0; z_next < kNumManeuverModes; ++z_next) {
                if (z_next == z) continue;
                pred[z_next] += bz * p_switch * kOffDiagWeights[z][z_next];
            }
        }
        normalizeProbabilityVector(pred);
        return pred;
    }

    ExtractedKinematicFeatures BayesianIntentEstimator::extractFeatures(
        const InteractionScene& scene,
        const AgentKinematicState& current,
        const std::optional<AgentKinematicState>& previous
    ) const {
        ExtractedKinematicFeatures f;
        const double vx = *current.vx;
        const double vy = *current.vy;
        const double yaw = *current.yaw;
        const double cos_ag = std::cos(yaw);
        const double sin_ag = std::sin(yaw);

        f.speed_mps = std::hypot(vx, vy);

        // Longitudinal acceleration along agent's heading
        if (current.ax.has_value() && current.ay.has_value()) {
            f.lon_accel_mps2 = (*current.ax) * cos_ag + (*current.ay) * sin_ag;
        } else if (previous.has_value() && previous->hasCompleteKinematics()) {
            const double dt = current.timestamp - previous->timestamp;
            if (dt > 1e-4) {
                const double prev_v = std::hypot(*previous->vx, *previous->vy);
                f.lon_accel_mps2 = (f.speed_mps - prev_v) / dt;
            }
        }

        // Yaw rate from consecutive valid observations
        if (previous.has_value() && previous->yaw.has_value()) {
            const double dt = current.timestamp - previous->timestamp;
            if (dt > 1e-4) {
                f.yaw_rate_radps = wrapAngleRad(yaw - *previous->yaw) / dt;
            }
        }

        // Heading alignment relative to ego lane
        const double ego_h = scene.road.ego_lane_heading;
        f.heading_diff_ego_lane_rad = wrapAngleRad(yaw - ego_h);
        f.is_codirectional = (std::fabs(f.heading_diff_ego_lane_rad) <= config_.codirectional_heading_threshold_rad);

        // Lateral position and velocity relative to ego reference lane
        const double cos_e = std::cos(ego_h);
        const double sin_e = std::sin(ego_h);
        const double dx_e = current.x - scene.ego.x;
        const double dy_e = current.y - scene.road.ego_lane_center_y;
        f.lateral_offset_from_ego_lane_m = -dx_e * sin_e + dy_e * cos_e;
        const double v_lat_ego = -vx * sin_e + vy * cos_e;

        if (f.is_codirectional) {
            if (std::fabs(f.lateral_offset_from_ego_lane_m) > 0.4) {
                const double sign_lat = (f.lateral_offset_from_ego_lane_m > 0.0) ? 1.0 : -1.0;
                f.lateral_vel_toward_ego_mps = -sign_lat * v_lat_ego;
            } else {
                f.lateral_vel_toward_ego_mps = std::fabs(v_lat_ego);
            }
        } else {
            // Cross-traffic vehicle: lateral velocity in ego frame is its forward motion, NOT a lane merge.
            f.lateral_vel_toward_ego_mps = 0.0;
        }

        // Conflict-zone proximity and approach cue
        for (const auto& zone : scene.conflict_zones) {
            const double d = zone.distanceToPoint(current.x, current.y);
            if (d < f.dist_to_conflict_zone_m) {
                f.dist_to_conflict_zone_m = d;
            }
            if (d <= config_.conflict_zone_yield_range_m) {
                const double to_zx = zone.center_x - current.x;
                const double to_zy = zone.center_y - current.y;
                const double to_norm = std::hypot(to_zx, to_zy);
                const bool moving_toward = (to_norm < 1.0) ||
                                           ((vx * to_zx + vy * to_zy) / to_norm > -0.2);
                const bool heading_toward = (to_norm < 1.0) ||
                                            ((cos_ag * to_zx + sin_ag * to_zy) / to_norm > 0.3);
                if (moving_toward && heading_toward) {
                    f.approaching_conflict_zone = true;
                }
            }
        }

        return f;
    }

    std::vector<double> BayesianIntentEstimator::computeModeLogLikelihoods(
        const ExtractedKinematicFeatures& f
    ) const {
        std::vector<double> ll(kNumManeuverModes, 0.0);

        const double abs_hdiff = std::fabs(f.heading_diff_ego_lane_rad);
        const double abs_yaw_rate = f.yaw_rate_radps.has_value() ? std::fabs(*f.yaw_rate_radps) : 0.0;
        const bool has_acc = f.lon_accel_mps2.has_value();
        const double acc = has_acc ? *f.lon_accel_mps2 : 0.0;

        // 1. KeepLane: steady longitudinal speed, minimal lateral motion, small yaw rate
        {
            double s = 0.0;
            if (has_acc) s += gaussianLogPdf(acc, 0.0, 0.9);
            if (f.is_codirectional) {
                s += gaussianLogPdf(f.lateral_vel_toward_ego_mps, 0.0, 0.35);
                s += gaussianLogPdf(abs_hdiff, 0.0, 0.12);
            }
            if (f.yaw_rate_radps.has_value()) {
                s += gaussianLogPdf(abs_yaw_rate, 0.0, 0.10);
            }
            // Slight preference for steady cruising speed when not stopped near a conflict zone
            if (f.approaching_conflict_zone && f.speed_mps < 2.0) {
                s -= 1.5;
            }
            ll[static_cast<size_t>(ManeuverMode::KeepLane)] = s;
        }

        // 2. Yield: approaching a conflict zone OR interacting in an adjacent merge lane while decelerating/holding back
        {
            double s = 0.0;
            const bool adjacent_yield_ctx =
                f.is_codirectional && std::fabs(f.lateral_offset_from_ego_lane_m) > 1.75;
            if (f.approaching_conflict_zone) {
                if (has_acc) s += gaussianLogPdf(acc, -1.8, 1.0);
                s += gaussianLogPdf(std::min(f.speed_mps, 12.0), 2.0, 3.5);
                if (f.yaw_rate_radps.has_value()) {
                    s += gaussianLogPdf(abs_yaw_rate, 0.0, 0.15);
                }
                if (f.is_codirectional) {
                    s += gaussianLogPdf(f.lateral_vel_toward_ego_mps, 0.0, 0.45);
                }
                s += 1.2; // Context match: conflict zone present ahead
            } else if (adjacent_yield_ctx) {
                // Highway merge-lane yielding: moderate deceleration / holding speed without lateral intrusion
                if (has_acc) s += gaussianLogPdf(acc, -1.4, 1.0);
                s += gaussianLogPdf(f.lateral_vel_toward_ego_mps, 0.0, 0.45);
                s += gaussianLogPdf(abs_hdiff, 0.0, 0.15);
                if (f.yaw_rate_radps.has_value()) {
                    s += gaussianLogPdf(abs_yaw_rate, 0.0, 0.12);
                }
            } else {
                // In-lane lead vehicle without conflict zone: Yield is unlikely compared to Brake/KeepLane
                if (has_acc) s += gaussianLogPdf(acc, -1.8, 1.2);
                s -= 3.5;
            }
            ll[static_cast<size_t>(ManeuverMode::Yield)] = s;
        }

        // 3. Accelerate: clear positive longitudinal acceleration, small lateral/yaw residuals
        {
            double s = 0.0;
            if (has_acc) {
                s += gaussianLogPdf(acc, 2.2, 1.0);
            } else {
                s -= 0.5;
            }
            if (f.is_codirectional) {
                s += gaussianLogPdf(f.lateral_vel_toward_ego_mps, 0.0, 0.40);
                s += gaussianLogPdf(abs_hdiff, 0.0, 0.15);
            }
            if (f.yaw_rate_radps.has_value()) {
                s += gaussianLogPdf(abs_yaw_rate, 0.0, 0.12);
            }
            ll[static_cast<size_t>(ManeuverMode::Accelerate)] = s;
        }

        // 4. Brake: strong longitudinal deceleration in-lane
        {
            double s = 0.0;
            if (has_acc) {
                // When in conflict-zone yield context, Brake represents emergency hard braking (-4.5 m/s^2);
                // in-lane without conflict zone, Brake represents braking (-3.2 m/s^2).
                const double brake_mu = f.approaching_conflict_zone ? -4.5 : -3.2;
                s += gaussianLogPdf(acc, brake_mu, 1.1);
            } else {
                s -= 0.5;
            }
            if (f.is_codirectional) {
                s += gaussianLogPdf(f.lateral_vel_toward_ego_mps, 0.0, 0.40);
                s += gaussianLogPdf(abs_hdiff, 0.0, 0.15);
            }
            if (f.yaw_rate_radps.has_value()) {
                s += gaussianLogPdf(abs_yaw_rate, 0.0, 0.12);
            }
            ll[static_cast<size_t>(ManeuverMode::Brake)] = s;
        }

        // 5. Merge: co-directional agent moving laterally toward ego lane with moderate heading angle
        {
            double s = 0.0;
            if (f.is_codirectional) {
                if (has_acc) s += gaussianLogPdf(acc, 0.0, 1.5);
                s += gaussianLogPdf(f.lateral_vel_toward_ego_mps, 1.2, 0.45);
                s += gaussianLogPdf(abs_hdiff, 0.12, 0.10);
                if (f.yaw_rate_radps.has_value()) {
                    s += gaussianLogPdf(abs_yaw_rate, 0.05, 0.12);
                }
            } else {
                // Non-codirectional cross traffic cannot be performing a parallel lane merge
                s = -12.0;
            }
            ll[static_cast<size_t>(ManeuverMode::Merge)] = s;
        }

        // 6. Turn: significant yaw rate (turning maneuver)
        {
            double s = 0.0;
            if (has_acc) s += gaussianLogPdf(acc, -0.5, 1.6);
            if (f.yaw_rate_radps.has_value()) {
                s += gaussianLogPdf(abs_yaw_rate, 0.40, 0.15);
            } else {
                s -= 2.0;
            }
            if (f.is_codirectional) {
                s += gaussianLogPdf(abs_hdiff, 0.35, 0.20);
            }
            ll[static_cast<size_t>(ManeuverMode::Turn)] = s;
        }

        return ll;
    }

    AgentIntentBelief BayesianIntentEstimator::updateAgent(
        const InteractionScene& scene,
        const int64_t agent_id
    ) {
        return updateAgent(scene, agent_id, std::nullopt, 0.5);
    }

    AgentIntentBelief BayesianIntentEstimator::updateAgent(
        const InteractionScene& scene,
        const int64_t agent_id,
        const std::optional<decision::EgoBehavior> ego_action,
        const double agent_cooperativeness
    ) {
        if (agent_id < 0 || !std::isfinite(scene.timestamp)) {
            AgentIntentBelief invalid;
            invalid.agent_id = agent_id;
            invalid.timestamp = scene.timestamp;
            invalid.valid = false;
            invalid.last_outcome = BeliefUpdateOutcome::InvalidInputRejected;
            return invalid;
        }

        auto [it, inserted] = tracks_.try_emplace(agent_id);
        AgentTrack& track = it->second;

        if (inserted) {
            track.belief.agent_id = agent_id;
            track.belief.mode_probabilities = config_.initial_prior;
            track.belief.timestamp = scene.timestamp;
            track.belief.valid = true;
            track.belief.last_outcome = BeliefUpdateOutcome::Initialized;
            track.belief.time_since_last_valid_obs_s = 0.0;
            track.last_update_time = scene.timestamp;
            track.hysteresis = ModeHysteresisFilter(config_.hysteresis);
        }

        const double dt = scene.timestamp - track.last_update_time;
        if (dt < -1e-6) {
            AgentIntentBelief rejected = track.belief;
            rejected.last_outcome = BeliefUpdateOutcome::InvalidInputRejected;
            return rejected;
        }

        const AgentKinematicState* obs_ptr = scene.findAgent(agent_id);
        ObservationStatus obs_status = ObservationStatus::Missing;
        if (obs_ptr != nullptr) {
            obs_status = validateAgentState(
                *obs_ptr,
                scene.timestamp,
                config_.max_stale_age_s,
                config_.min_confidence,
                config_.full_confidence
            );
        }

        // Prediction step: conditioned on ego_action + interaction context when provided
        std::vector<double> predicted = track.belief.mode_probabilities;
        if (!inserted && dt > 0.0) {
            if (ego_action.has_value() &&
                config_.response_model.prediction_mode == PredictionMode::Responsive) {
                const AgentKinematicState* ctx_agent =
                    (obs_ptr != nullptr && obs_ptr->hasCompleteKinematics())
                        ? obs_ptr
                        : (track.last_valid_state.has_value() ? &(*track.last_valid_state) : nullptr);
                if (ctx_agent != nullptr) {
                    const InteractionContext ctx = response_model_.extractContext(
                        scene, *ctx_agent, agent_cooperativeness
                    );
                    const ConditionalTransitionMatrix T_cond = response_model_.computeTransition(
                        dt, *ego_action, ctx, PredictionMode::Responsive
                    );
                    predicted = T_cond.propagate(track.belief.mode_probabilities);
                } else {
                    predicted = predictPrior(track.belief.mode_probabilities, dt);
                }
            } else {
                predicted = predictPrior(track.belief.mode_probabilities, dt);
            }
        }

        // Handle missing / stale / invalid observations via prediction-only with explicit expiration
        if (obs_ptr == nullptr ||
            obs_status == ObservationStatus::Missing ||
            obs_status == ObservationStatus::Stale ||
            obs_status == ObservationStatus::Invalid) {

            track.belief.mode_probabilities = std::move(predicted);
            track.belief.timestamp = scene.timestamp;
            track.last_update_time = scene.timestamp;
            if (track.last_valid_state.has_value()) {
                track.belief.time_since_last_valid_obs_s =
                    std::max(0.0, scene.timestamp - track.last_valid_state->timestamp);
            } else {
                track.belief.time_since_last_valid_obs_s += std::max(0.0, dt);
            }
            track.belief.last_likelihood_sum = 0.0;

            if (track.belief.time_since_last_valid_obs_s > config_.max_missing_duration_s ||
                (inserted && obs_status == ObservationStatus::Invalid)) {
                track.belief.valid = false;
                track.belief.last_outcome = (obs_status == ObservationStatus::Invalid && inserted)
                    ? BeliefUpdateOutcome::InvalidInputRejected
                    : BeliefUpdateOutcome::ExpiredInvalid;
            } else {
                track.belief.valid = true;
                if (obs_status == ObservationStatus::Stale) {
                    track.belief.last_outcome = BeliefUpdateOutcome::StaleObservationPriorOnly;
                } else if (obs_status == ObservationStatus::Invalid) {
                    track.belief.last_outcome = BeliefUpdateOutcome::InvalidInputRejected;
                } else {
                    track.belief.last_outcome = BeliefUpdateOutcome::MissingObservationPriorOnly;
                }
            }
            track.belief.stabilized_mode = track.hysteresis.update(track.belief.mode_probabilities);
            track.belief.mode_switch_count = track.hysteresis.switchCount();
            return track.belief;
        }

        // Valid or LowConfidence observation: extract features and compute log-likelihoods
        const ExtractedKinematicFeatures feat = extractFeatures(scene, *obs_ptr, track.last_valid_state);
        const std::vector<double> log_lik = computeModeLogLikelihoods(feat);

        // Confidence tempering exponent alpha in (0, 1]
        double alpha = 1.0;
        if (obs_status == ObservationStatus::LowConfidence) {
            alpha = std::clamp(
                (obs_ptr->confidence - config_.min_confidence) /
                    std::max(1e-6, config_.full_confidence - config_.min_confidence),
                0.15,
                0.95
            );
        }

        double max_ll = -std::numeric_limits<double>::infinity();
        for (size_t z = 0; z < kNumManeuverModes; ++z) {
            if (std::isfinite(log_lik[z]) && log_lik[z] > max_ll) {
                max_ll = log_lik[z];
            }
        }

        // Zero-likelihood / extreme outlier protection (deterministic fallback to predicted prior)
        if (!std::isfinite(max_ll) || max_ll < config_.zero_likelihood_log_floor) {
            track.belief.mode_probabilities = std::move(predicted);
            track.belief.timestamp = scene.timestamp;
            track.belief.valid = true;
            track.belief.last_outcome = BeliefUpdateOutcome::ZeroLikelihoodFallbackPrior;
            track.belief.last_likelihood_sum = 0.0;
            track.belief.time_since_last_valid_obs_s = 0.0;
            track.belief.stabilized_mode = track.hysteresis.update(track.belief.mode_probabilities);
            track.belief.mode_switch_count = track.hysteresis.switchCount();
            track.last_update_time = scene.timestamp;
            track.last_valid_state = *obs_ptr;
            return track.belief;
        }

        // Stable log-sum-exp Bayesian posterior update
        std::vector<double> log_post(kNumManeuverModes, -std::numeric_limits<double>::infinity());
        double max_log_post = -std::numeric_limits<double>::infinity();
        for (size_t z = 0; z < kNumManeuverModes; ++z) {
            if (predicted[z] > 0.0) {
                log_post[z] = std::log(predicted[z]) + alpha * log_lik[z];
                if (log_post[z] > max_log_post) {
                    max_log_post = log_post[z];
                }
            }
        }

        std::vector<double> posterior(kNumManeuverModes, 0.0);
        double lik_sum = 0.0;
        for (size_t z = 0; z < kNumManeuverModes; ++z) {
            if (std::isfinite(log_post[z])) {
                posterior[z] = std::exp(log_post[z] - max_log_post);
                lik_sum += predicted[z] * std::exp(alpha * (log_lik[z] - max_ll));
            }
        }

        if (!normalizeProbabilityVector(posterior)) {
            track.belief.mode_probabilities = std::move(predicted);
            track.belief.last_outcome = BeliefUpdateOutcome::ZeroLikelihoodFallbackPrior;
        } else {
            track.belief.mode_probabilities = std::move(posterior);
            if (obs_status == ObservationStatus::LowConfidence) {
                track.belief.last_outcome = BeliefUpdateOutcome::LowConfidenceTempered;
            } else if (inserted) {
                track.belief.last_outcome = BeliefUpdateOutcome::Initialized;
            } else {
                track.belief.last_outcome = BeliefUpdateOutcome::Updated;
            }
        }

        track.belief.timestamp = scene.timestamp;
        track.belief.valid = true;
        track.belief.last_likelihood_sum = lik_sum;
        track.belief.time_since_last_valid_obs_s = 0.0;
        track.belief.stabilized_mode = track.hysteresis.update(track.belief.mode_probabilities);
        track.belief.mode_switch_count = track.hysteresis.switchCount();
        track.last_update_time = scene.timestamp;
        track.last_valid_state = *obs_ptr;
        return track.belief;
    }

    std::vector<double> BayesianIntentEstimator::predictNextBelief(
        const InteractionScene& scene,
        const int64_t agent_id,
        const double dt_s,
        const decision::EgoBehavior ego_action,
        const double agent_cooperativeness
    ) const {
        std::vector<double> base_belief = config_.initial_prior;
        const AgentKinematicState* ctx_agent = scene.findAgent(agent_id);
        const auto it = tracks_.find(agent_id);
        if (it != tracks_.end()) {
            base_belief = it->second.belief.mode_probabilities;
            if ((!ctx_agent || !ctx_agent->hasCompleteKinematics()) && it->second.last_valid_state.has_value()) {
                ctx_agent = &(*it->second.last_valid_state);
            }
        }
        if (dt_s <= 0.0) {
            return base_belief;
        }
        if (config_.response_model.prediction_mode == PredictionMode::Responsive &&
            ctx_agent != nullptr && ctx_agent->hasCompleteKinematics()) {
            const InteractionContext ctx = response_model_.extractContext(
                scene, *ctx_agent, agent_cooperativeness
            );
            const ConditionalTransitionMatrix T_cond = response_model_.computeTransition(
                dt_s, ego_action, ctx, PredictionMode::Responsive
            );
            return T_cond.propagate(base_belief);
        }
        return predictPrior(base_belief, dt_s);
    }

    std::vector<AgentIntentBelief> BayesianIntentEstimator::updateAgents(
        const InteractionScene& scene,
        const std::vector<int64_t>& agent_ids,
        const std::optional<decision::EgoBehavior> ego_action,
        const double agent_cooperativeness
    ) {
        std::vector<AgentIntentBelief> out;
        out.reserve(agent_ids.size());
        for (const int64_t id : agent_ids) {
            out.push_back(updateAgent(scene, id, ego_action, agent_cooperativeness));
        }
        return out;
    }

    std::optional<AgentIntentBelief> BayesianIntentEstimator::getBelief(const int64_t agent_id) const {
        const auto it = tracks_.find(agent_id);
        if (it == tracks_.end()) return std::nullopt;
        return it->second.belief;
    }

    std::vector<ReplayFrameSnapshot> runDeterministicReplay(
        const std::vector<InteractionScene>& frames,
        const AgentSelectionConfig& selection_config,
        const BayesianIntentConfig& estimator_config
    ) {
        KeyAgentSelector selector(selection_config);
        BayesianIntentEstimator estimator(estimator_config);

        std::vector<ReplayFrameSnapshot> trace;
        trace.reserve(frames.size());

        for (const auto& scene : frames) {
            const AgentSelectionResult sel = selector.select(scene);

            ReplayFrameSnapshot snap;
            snap.frame_id = scene.frame_id;
            snap.timestamp = scene.timestamp;
            snap.selection_scores = sel.all_scores;
            snap.selected_agent_ids.reserve(sel.selected_agents.size());
            for (const auto& a : sel.selected_agents) {
                snap.selected_agent_ids.push_back(a.id);
            }
            snap.beliefs = estimator.updateAgents(scene, snap.selected_agent_ids);
            trace.push_back(std::move(snap));
        }
        return trace;
    }

} // namespace MPC_POMDP::interaction
