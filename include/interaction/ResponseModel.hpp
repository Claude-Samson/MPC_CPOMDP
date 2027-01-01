#ifndef MPC_POMDP_INTERACTION_RESPONSE_MODEL_HEADER_FILE
#define MPC_POMDP_INTERACTION_RESPONSE_MODEL_HEADER_FILE

#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <string>
#include <vector>

#include "decision/BehaviorAction.hpp"
#include "interaction/IntentBelief.hpp"
#include "interaction/InteractionScene.hpp"

namespace MPC_POMDP::interaction {

    /**
     * @brief Distinguishes ego-action-agnostic (Independent) vs ego-action-conditioned
     * (Responsive) maneuver transition modeling.
     */
    enum class PredictionMode {
        Independent, ///< P(z' | z): action-agnostic Markov baseline
        Responsive   ///< P(z' | z, a^E, c): ego-behavior-conditioned interactive response model
    };

    inline const char* toString(const PredictionMode mode) {
        switch (mode) {
            case PredictionMode::Independent: return "Independent";
            case PredictionMode::Responsive:  return "Responsive";
        }
        return "UnknownPredictionMode";
    }

    /**
     * @brief Coarse relative traffic interaction geometry extracted from InteractionScene.
     */
    enum class InteractionGeometry {
        NonInteractive,
        LeadFollowing,
        AdjacentMerge,
        CrossingConflict,
        OncomingConflict
    };

    inline const char* toString(const InteractionGeometry geom) {
        switch (geom) {
            case InteractionGeometry::NonInteractive:   return "NonInteractive";
            case InteractionGeometry::LeadFollowing:    return "LeadFollowing";
            case InteractionGeometry::AdjacentMerge:    return "AdjacentMerge";
            case InteractionGeometry::CrossingConflict: return "CrossingConflict";
            case InteractionGeometry::OncomingConflict: return "OncomingConflict";
        }
        return "UnknownInteractionGeometry";
    }

    /**
     * @brief Extracted ego-agent interaction context c_t used to condition P(z'_i | z_i, a^E, c_t).
     *
     * Note: agent_cooperativeness is an optional slow style prior (in [0, 1], default 0.5),
     * strictly separated from the fast maneuver intent variable z_i.
     */
    struct InteractionContext {
        InteractionGeometry geometry = InteractionGeometry::NonInteractive;
        double distance_m = std::numeric_limits<double>::infinity();
        double longitudinal_gap_m = 0.0;
        double lateral_offset_m = 0.0;
        double dist_to_conflict_zone_m = std::numeric_limits<double>::infinity();
        double heading_diff_rad = 0.0;
        double interaction_strength = 0.0; ///< Smooth coupling factor in [0, 1]
        TrafficPriority agent_priority = TrafficPriority::Equal;
        double agent_cooperativeness = 0.5; ///< Slow style prior in [0, 1] (0=assertive, 1=cooperative)
    };

    /**
     * @brief Row-stochastic transition matrix P(z' | z, a^E, c) where row z sums to 1.
     */
    struct ConditionalTransitionMatrix {
        std::array<std::array<double, kNumManeuverModes>, kNumManeuverModes> probs{};

        double at(const ManeuverMode from, const ManeuverMode to) const {
            return probs[static_cast<size_t>(from)][static_cast<size_t>(to)];
        }

        double& at(const ManeuverMode from, const ManeuverMode to) {
            return probs[static_cast<size_t>(from)][static_cast<size_t>(to)];
        }

        bool isValidStochastic(const double tol = 1e-9) const {
            for (size_t r = 0; r < kNumManeuverModes; ++r) {
                double row_sum = 0.0;
                for (size_t c = 0; c < kNumManeuverModes; ++c) {
                    const double v = probs[r][c];
                    if (!std::isfinite(v) || v < -tol || v > 1.0 + tol) {
                        return false;
                    }
                    row_sum += v;
                }
                if (!std::isfinite(row_sum) || std::fabs(row_sum - 1.0) > tol) {
                    return false;
                }
            }
            return true;
        }

        /**
         * @brief Propagates a belief vector b_next(z') = sum_z b(z) * P(z' | z).
         */
        std::vector<double> propagate(const std::vector<double>& belief) const {
            std::vector<double> out(kNumManeuverModes, 0.0);
            if (belief.size() != kNumManeuverModes) return out;
            for (size_t z = 0; z < kNumManeuverModes; ++z) {
                const double bz = belief[z];
                if (bz == 0.0) continue;
                for (size_t zn = 0; zn < kNumManeuverModes; ++zn) {
                    out[zn] += bz * probs[z][zn];
                }
            }
            normalizeProbabilityVector(out);
            return out;
        }
    };

    /**
     * @brief Configuration for the ego-action-conditioned response transition model.
     */
    struct ResponseModelConfig {
        PredictionMode prediction_mode = PredictionMode::Responsive;
        double mode_switch_rate_hz = 0.35;
        double max_interaction_distance_m = 60.0;
        double response_gain = 1.0; ///< Scales exponential tilting strength (>= 0)
    };

    /**
     * @brief Builds validated row-stochastic transition matrices P(z' | z, a^E, c)
     * in either Independent or Responsive mode.
     */
    class ResponseTransitionModel {
        public:
            explicit ResponseTransitionModel(const ResponseModelConfig& config = ResponseModelConfig{});

            void setConfig(const ResponseModelConfig& config);
            const ResponseModelConfig& getConfig() const { return config_; }

            /**
             * @brief Extracts physical interaction context c_t between ego and target agent.
             */
            InteractionContext extractContext(
                const InteractionScene& scene,
                const AgentKinematicState& agent,
                double agent_cooperativeness = 0.5
            ) const;

            /**
             * @brief Computes P_dt(z' | z) (action-agnostic independent Markov matrix).
             */
            ConditionalTransitionMatrix computeIndependentTransition(double dt_s) const;

            /**
             * @brief Computes P_dt(z' | z, a^E, c) using current PredictionMode.
             * Guaranteed row-stochastic for all valid inputs.
             */
            ConditionalTransitionMatrix computeTransition(
                double dt_s,
                decision::EgoBehavior ego_action,
                const InteractionContext& context
            ) const;

            /**
             * @brief Computes P_dt(z' | z, a^E, c) with explicit PredictionMode override
             * (useful for side-by-side Independent vs Responsive evaluation).
             */
            ConditionalTransitionMatrix computeTransition(
                double dt_s,
                decision::EgoBehavior ego_action,
                const InteractionContext& context,
                PredictionMode mode_override
            ) const;

        private:
            ResponseModelConfig config_;

            std::array<double, kNumManeuverModes> computeResponseLogitBias(
                decision::EgoBehavior ego_action,
                const InteractionContext& context
            ) const;
    };

    /**
     * @brief Hysteresis configuration for chatter-free stabilized mode extraction
     * without distorting the underlying calibrated Bayesian posterior.
     */
    struct ModeHysteresisConfig {
        bool enabled = true;
        double switch_margin = 0.12;        ///< Required margin P(cand) - P(active) >= switch_margin
        double min_switch_prob = 0.40;      ///< Minimum absolute probability to switch
        int min_confirm_frames = 2;         ///< Consecutive frames required before switching
        double emergency_override_prob = 0.80; ///< Immediate switch threshold for unambiguous maneuvers
    };

    /**
     * @brief Stateful per-agent hysteresis filter tracking stabilized active maneuver mode.
     */
    class ModeHysteresisFilter {
        public:
            explicit ModeHysteresisFilter(const ModeHysteresisConfig& config = ModeHysteresisConfig{});

            void reset(ManeuverMode initial_mode = ManeuverMode::KeepLane);

            ManeuverMode update(const std::vector<double>& posterior);

            ManeuverMode activeMode() const { return active_mode_; }
            int switchCount() const { return switch_count_; }

        private:
            ModeHysteresisConfig config_;
            bool initialized_ = false;
            ManeuverMode active_mode_ = ManeuverMode::KeepLane;
            ManeuverMode pending_mode_ = ManeuverMode::KeepLane;
            int pending_count_ = 0;
            int switch_count_ = 0;
    };

    /**
     * @brief Predicted 2D trajectory point for constant-velocity or intent-conditioned rollout.
     */
    struct PredictedPoint2D {
        double time_offset_s = 0.0;
        double x = 0.0;
        double y = 0.0;
    };

    /**
     * @brief Rolls out expected 2D trajectory under a maneuver belief distribution over
     * horizon_s using mode-conditioned longitudinal/lateral kinematic prototypes.
     */
    std::vector<PredictedPoint2D> predictBeliefWeightedTrajectory(
        const InteractionScene& scene,
        const AgentKinematicState& agent,
        const std::vector<double>& mode_probabilities,
        double horizon_s,
        double dt_s
    );

    /**
     * @brief Constant-velocity baseline trajectory prediction over horizon_s.
     */
    std::vector<PredictedPoint2D> predictConstantVelocityTrajectory(
        const AgentKinematicState& agent,
        double horizon_s,
        double dt_s
    );

} // namespace MPC_POMDP::interaction

#endif
