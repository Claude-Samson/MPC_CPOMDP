#ifndef MPC_POMDP_INTERACTION_BAYESIAN_INTENT_ESTIMATOR_HEADER_FILE
#define MPC_POMDP_INTERACTION_BAYESIAN_INTENT_ESTIMATOR_HEADER_FILE

#include <cstdint>
#include <optional>
#include <unordered_map>
#include <vector>

#include "decision/BehaviorAction.hpp"
#include "interaction/AgentSelection.hpp"
#include "interaction/IntentBelief.hpp"
#include "interaction/InteractionScene.hpp"
#include "interaction/ResponseModel.hpp"

namespace MPC_POMDP::interaction {

    /**
     * @brief Configuration for the single-agent Bayesian Intent Estimator (M1 Layer 2).
     */
    struct BayesianIntentConfig {
        /// Prior probability distribution over the 6 maneuver modes (must sum to 1).
        std::vector<double> initial_prior = {
            0.40, // KeepLane
            0.15, // Yield
            0.12, // Accelerate
            0.15, // Brake
            0.10, // Merge
            0.08  // Turn
        };

        /// Mode switching rate lambda [1/s] for continuous-time stay probability exp(-lambda * dt).
        double mode_switch_rate_hz = 0.35;

        /// Freshness & confidence gates
        double max_stale_age_s = 0.5;
        double max_missing_duration_s = 2.0;
        double min_confidence = 0.2;
        double full_confidence = 0.7;

        /// Numerical floor below which an observation is treated as zero-likelihood / outlier.
        double zero_likelihood_log_floor = -60.0;

        /// Conflict-zone proximity distance [m] for Yield semantic activation.
        double conflict_zone_yield_range_m = 35.0;

        /// Maximum heading misalignment [rad] to treat agent as co-directional with ego lane.
        double codirectional_heading_threshold_rad = 0.75;

        /// Interactive response transition model settings (Independent vs Responsive).
        ResponseModelConfig response_model;

        /// Mode-switching hysteresis filter settings (applied to stabilized_mode).
        ModeHysteresisConfig hysteresis;
    };

    /**
     * @brief Diagnostic features extracted from an agent observation for residual likelihood.
     */
    struct ExtractedKinematicFeatures {
        double speed_mps = 0.0;
        std::optional<double> lon_accel_mps2;
        std::optional<double> yaw_rate_radps;
        double heading_diff_ego_lane_rad = 0.0;
        bool is_codirectional = true;
        double lateral_vel_toward_ego_mps = 0.0;
        double lateral_offset_from_ego_lane_m = 0.0;
        bool approaching_conflict_zone = false;
        double dist_to_conflict_zone_m = std::numeric_limits<double>::infinity();
    };

    /**
     * @brief Single-agent Bayesian intent estimator maintaining per-agent maneuver belief
     * updated from kinematic residuals, lane geometry, and conflict-zone context.
     *
     * Strictly deterministic: identical sequences of InteractionScene frames yield
     * bit-for-bit identical AgentIntentBelief trajectories.
     */
    class BayesianIntentEstimator {
        public:
            explicit BayesianIntentEstimator(const BayesianIntentConfig& config = BayesianIntentConfig{});

            void setConfig(const BayesianIntentConfig& config);
            const BayesianIntentConfig& getConfig() const { return config_; }

            /**
             * @brief Clears all tracked agent histories and beliefs.
             */
            void reset();

            /**
             * @brief Updates (or initializes) belief for a single target agent ID from the scene
             * using action-agnostic independent transition (M1 backward-compatible overload).
             */
            AgentIntentBelief updateAgent(const InteractionScene& scene, int64_t agent_id);

            /**
             * @brief Updates (or initializes) belief for a single target agent ID conditioned on
             * the ego vehicle's behavior action a^E and optional cooperativeness prior.
             *
             * Uses ResponseTransitionModel (Independent or Responsive per config) and updates
             * the per-agent ModeHysteresisFilter for stabilized_mode.
             */
            AgentIntentBelief updateAgent(
                const InteractionScene& scene,
                int64_t agent_id,
                std::optional<decision::EgoBehavior> ego_action,
                double agent_cooperativeness = 0.5
            );

            /**
             * @brief Non-mutating counterfactual prediction: computes predicted maneuver belief
             * b^-_{t+dt}(z' | b_t, a^E, c_t) for a candidate ego action without altering state.
             */
            std::vector<double> predictNextBelief(
                const InteractionScene& scene,
                int64_t agent_id,
                double dt_s,
                decision::EgoBehavior ego_action,
                double agent_cooperativeness = 0.5
            ) const;

            /**
             * @brief Updates beliefs for a list of selected agent IDs in deterministic order.
             */
            std::vector<AgentIntentBelief> updateAgents(
                const InteractionScene& scene,
                const std::vector<int64_t>& agent_ids,
                std::optional<decision::EgoBehavior> ego_action = std::nullopt,
                double agent_cooperativeness = 0.5
            );

            /**
             * @brief Returns current stored belief for agent_id if tracked.
             */
            std::optional<AgentIntentBelief> getBelief(int64_t agent_id) const;

            /**
             * @brief Exposes feature extraction for unit testing and diagnostics.
             */
            ExtractedKinematicFeatures extractFeatures(
                const InteractionScene& scene,
                const AgentKinematicState& current,
                const std::optional<AgentKinematicState>& previous
            ) const;

        private:
            struct AgentTrack {
                AgentIntentBelief belief;
                std::optional<AgentKinematicState> last_valid_state;
                double last_update_time = 0.0;
                ModeHysteresisFilter hysteresis;
            };

            BayesianIntentConfig config_;
            ResponseTransitionModel response_model_;
            std::unordered_map<int64_t, AgentTrack> tracks_;

            std::vector<double> predictPrior(const std::vector<double>& prev_belief, double dt_s) const;

            std::vector<double> computeModeLogLikelihoods(
                const ExtractedKinematicFeatures& feat
            ) const;
    };

    /**
     * @brief One frame of a deterministic replay log combining Layer 1 selection and
     * Layer 2 Bayesian intent estimation.
     */
    struct ReplayFrameSnapshot {
        int64_t frame_id = 0;
        double timestamp = 0.0;
        std::vector<int64_t> selected_agent_ids;
        std::vector<AgentSelectionScore> selection_scores;
        std::vector<AgentIntentBelief> beliefs;
    };

    /**
     * @brief Deterministic replay runner over a sequence of InteractionScene frames.
     */
    std::vector<ReplayFrameSnapshot> runDeterministicReplay(
        const std::vector<InteractionScene>& frames,
        const AgentSelectionConfig& selection_config = AgentSelectionConfig{},
        const BayesianIntentConfig& estimator_config = BayesianIntentConfig{}
    );

} // namespace MPC_POMDP::interaction

#endif
