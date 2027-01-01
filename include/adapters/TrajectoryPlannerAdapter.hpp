#ifndef MPC_POMDP_ADAPTERS_TRAJECTORY_PLANNER_HEADER_FILE
#define MPC_POMDP_ADAPTERS_TRAJECTORY_PLANNER_HEADER_FILE

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "adapters/SafetyVerifierAdapter.hpp"
#include "decision/BehaviorAction.hpp"
#include "decision/DecisionResult.hpp"
#include "interaction/InteractionScene.hpp"

namespace MPC_POMDP::adapters {

    /**
     * @brief Explicit continuous trajectory constraints derived from a Layer 3
     * EgoBehavior decision (never passes action probabilities as controls).
     */
    struct BehaviorTrajectoryConstraints {
        decision::EgoBehavior source_behavior = decision::EgoBehavior::Abort;
        bool from_decision_fallback = false;

        // Lateral corridor & lane tracking target [m]
        double target_y_m = 0.0;
        double corridor_y_min_m = -2.2;
        double corridor_y_max_m = 5.7;

        // Longitudinal speed & acceleration envelope [m/s, m/s^2]
        double target_speed_mps = 0.0;
        double max_speed_mps = 15.0;
        double preferred_decel_mps2 = 3.0;

        // Behavior-specific structured constraints
        std::optional<double> yield_stop_line_x_m;       ///< Yield / Abort: stoppable before this x
        std::optional<int64_t> follow_lead_agent_id;     ///< Follow: tracked lead vehicle ID
        double desired_time_headway_s = 1.6;             ///< Follow: desired time gap [s]
        double min_follow_gap_m = 5.0;                   ///< Follow: standstill gap [m]
        std::optional<double> merge_target_lane_y_m;     ///< Merge: target lane center y [m]
        std::optional<int64_t> overtake_target_agent_id; ///< Overtake: vehicle being passed
        double overtake_exit_margin_m = 8.0;             ///< Overtake: clearance to exit pass

        // Active conflict zones exported for continuous planner awareness
        std::vector<interaction::ConflictZone> active_conflict_zones;
    };

    /**
     * @brief Status returned by Layer 4 + Layer 5 trajectory generation & verification.
     */
    enum class TrajectoryPlannerStatus {
        Success,                    ///< Primary trajectory succeeded & passed Layer 5 safety verifier
        OptimizerFailedFallbackUsed,///< Primary optimizer failed; deterministic MRM fallback verified safe
        SafetyRejectedFallbackUsed, ///< Primary trajectory rejected by Layer 5; MRM fallback verified safe
        FallbackAlsoUnsafe,         ///< Both primary and MRM fallback flagged by Layer 5 (emergency stop output)
        InvalidInput                ///< Invalid ego state or horizon configuration
    };

    inline const char* toString(const TrajectoryPlannerStatus status) {
        switch (status) {
            case TrajectoryPlannerStatus::Success:                     return "Success";
            case TrajectoryPlannerStatus::OptimizerFailedFallbackUsed: return "OptimizerFailedFallbackUsed";
            case TrajectoryPlannerStatus::SafetyRejectedFallbackUsed:  return "SafetyRejectedFallbackUsed";
            case TrajectoryPlannerStatus::FallbackAlsoUnsafe:          return "FallbackAlsoUnsafe";
            case TrajectoryPlannerStatus::InvalidInput:                return "InvalidInput";
        }
        return "UnknownTrajectoryPlannerStatus";
    }

    /**
     * @brief Configuration for Layer 4 TrajectoryPlannerAdapter.
     */
    struct TrajectoryAdapterConfig {
        double horizon_s = 3.0;
        double dt_s = 0.2;
        double yield_stopline_standoff_m = 3.0;
        double merge_lane_offset_m = 3.5;
        double overtake_lateral_offset_m = 3.5;
        double desired_time_headway_s = 1.6;
        double min_follow_gap_m = 5.0;
        RoadBoundarySpec road_bounds{};
        SafetyCheckConfig safety_config{};
    };

    /**
     * @brief Output of a continuous trajectory optimization backend.
     */
    struct OptimizerOutput {
        bool converged = false;
        Trajectory trajectory;
        std::string message;
    };

    /**
     * @brief Pluggable continuous trajectory optimizer interface (Layer 4).
     * Allows swapping in external QP/NLP/MPC planners without changing M1-M4.
     */
    class ITrajectoryOptimizer {
        public:
            virtual ~ITrajectoryOptimizer() = default;

            virtual OptimizerOutput optimize(
                const interaction::InteractionScene& scene,
                const BehaviorTrajectoryConstraints& constraints,
                const VehicleModelSpec& vehicle,
                const std::vector<PredictedAgentOccupancy>& occupancies,
                double horizon_s,
                double dt_s
            ) const = 0;
    };

    /**
     * @brief Deterministic built-in kinematic trajectory generator honoring
     * vehicle dynamics (v/a/jerk/kappa/articulation), lateral corridor, lead following,
     * yield stop-line braking, and articulated trailer kinematics.
     */
    class KinematicTrajectoryOptimizer final : public ITrajectoryOptimizer {
        public:
            OptimizerOutput optimize(
                const interaction::InteractionScene& scene,
                const BehaviorTrajectoryConstraints& constraints,
                const VehicleModelSpec& vehicle,
                const std::vector<PredictedAgentOccupancy>& occupancies,
                double horizon_s,
                double dt_s
            ) const override;
    };

    /**
     * @brief Complete auditable output of Layer 4 + Layer 5 planning & verification.
     */
    struct TrajectoryPlanResult {
        double timestamp = 0.0;
        TrajectoryPlannerStatus status = TrajectoryPlannerStatus::InvalidInput;
        bool fallback_triggered = false;
        std::string fallback_reason;

        BehaviorTrajectoryConstraints constraints;
        std::vector<PredictedAgentOccupancy> predicted_occupancies;

        Trajectory trajectory;                        ///< Final executable trajectory (primary or fallback)
        SafetyVerificationReport primary_safety;      ///< Layer 5 report on primary trajectory
        SafetyVerificationReport final_safety;        ///< Layer 5 report on returned trajectory
        double total_time_ms = 0.0;
    };

    /**
     * @brief Layer 4 + Layer 5 Adapter bridging M4 Multi-Agent C-POMDP decisions
     * to continuous executable trajectories with independent safety verification
     * and deterministic Minimum-Risk-Maneuver (MRM) fallback.
     *
     * Key safety invariant: on optimizer failure or safety rejection, this adapter
     * NEVER relaxes C-POMDP risk threshold epsilon; it always transitions to a
     * verified safe fallback trajectory.
     */
    class TrajectoryPlannerAdapter {
        public:
            explicit TrajectoryPlannerAdapter(
                const TrajectoryAdapterConfig& config = TrajectoryAdapterConfig{},
                const VehicleModelSpec& vehicle = VehicleModelSpec::passengerCar(),
                std::shared_ptr<ITrajectoryOptimizer> optimizer = nullptr
            );

            void setConfig(const TrajectoryAdapterConfig& config);
            const TrajectoryAdapterConfig& getConfig() const { return config_; }

            void setVehicleModel(const VehicleModelSpec& vehicle) { vehicle_ = vehicle; }
            const VehicleModelSpec& getVehicleModel() const { return vehicle_; }

            void setOptimizer(std::shared_ptr<ITrajectoryOptimizer> optimizer);

            /**
             * @brief Translates a Layer 3 DecisionResult and InteractionScene into explicit
             * continuous BehaviorTrajectoryConstraints.
             */
            BehaviorTrajectoryConstraints translateDecision(
                const interaction::InteractionScene& scene,
                const decision::DecisionResult& decision
            ) const;

            /**
             * @brief Generates a deterministic Minimum-Risk-Maneuver (MRM) emergency
             * safe-stop trajectory within current safe lane corridor & vehicle dynamics.
             */
            Trajectory generateFallbackStopTrajectory(
                const interaction::InteractionScene& scene,
                const BehaviorTrajectoryConstraints& constraints
            ) const;

            /**
             * @brief Executes full Layer 4 + Layer 5 pipeline:
             *   1. Translates DecisionResult -> BehaviorTrajectoryConstraints;
             *   2. Builds predicted occupancies for ALL scene agents (key + non-selected);
             *   3. Invokes primary ITrajectoryOptimizer;
             *   4. Independently verifies trajectory via Layer 5 IndependentSafetyVerifier;
             *   5. On optimizer failure or safety rejection, executes & verifies MRM fallback.
             */
            TrajectoryPlanResult planAndVerify(
                const interaction::InteractionScene& scene,
                const decision::DecisionResult& decision
            ) const;

        private:
            TrajectoryAdapterConfig config_;
            VehicleModelSpec vehicle_;
            std::shared_ptr<ITrajectoryOptimizer> optimizer_;
            IndependentSafetyVerifier verifier_;
    };

} // namespace MPC_POMDP::adapters

#endif
