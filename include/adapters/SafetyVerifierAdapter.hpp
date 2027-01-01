#ifndef MPC_POMDP_ADAPTERS_SAFETY_VERIFIER_HEADER_FILE
#define MPC_POMDP_ADAPTERS_SAFETY_VERIFIER_HEADER_FILE

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <vector>

#include "interaction/IntentBelief.hpp"
#include "interaction/InteractionScene.hpp"

namespace MPC_POMDP::adapters {

    /**
     * @brief Generic ego vehicle model type supported by Layer 4 & Layer 5
     * without embedding vehicle-specific assumptions into the Belief layer.
     */
    enum class VehicleType {
        PassengerCar,       ///< Single rigid-body kinematic bicycle model
        TractorSemitrailer  ///< Articulated two-body tractor + semitrailer model
    };

    inline const char* toString(const VehicleType type) {
        switch (type) {
            case VehicleType::PassengerCar:       return "PassengerCar";
            case VehicleType::TractorSemitrailer: return "TractorSemitrailer";
        }
        return "UnknownVehicleType";
    }

    /**
     * @brief Kinematic and dynamic feasibility bounds in SI units.
     */
    struct VehicleDynamicsLimits {
        double max_speed_mps = 20.0;
        double min_speed_mps = 0.0;
        double max_accel_mps2 = 3.0;
        double max_decel_mps2 = 6.0;          ///< Emergency braking magnitude (> 0)
        double comfort_decel_mps2 = 3.5;      ///< Comfortable braking magnitude (> 0)
        double max_jerk_mps3 = 8.0;
        double max_curvature_inv_m = 0.20;    ///< Max |kappa| [1/m] (R_min = 5m)
        double max_curvature_rate = 0.30;     ///< Max |dkappa/dt| [1/(m*s)]
        double max_articulation_rad = 0.70;   ///< Jackknife bound |psi_tractor - psi_trailer| [rad]
    };

    /**
     * @brief Geometric footprint and kinematics specification for PassengerCar
     * or TractorSemitrailer (all SI meters).
     */
    struct VehicleModelSpec {
        VehicleType type = VehicleType::PassengerCar;

        // Primary body (passenger car or tractor)
        double length_m = 4.6;
        double width_m = 1.9;
        double wheelbase_m = 2.8;

        // Articulated semitrailer parameters (used when type == TractorSemitrailer)
        double hitch_offset_from_rear_m = 0.5;   ///< Distance behind tractor center to fifth-wheel hitch [m]
        double trailer_length_m = 12.0;          ///< Semitrailer full length [m]
        double trailer_width_m = 2.55;           ///< Semitrailer width [m]
        double trailer_wheelbase_m = 8.5;        ///< Hitch-to-trailer-axle effective wheelbase L2 [m]
        double trailer_front_overhang_m = 1.2;   ///< Distance ahead of hitch to trailer front [m]

        VehicleDynamicsLimits limits{};

        static VehicleModelSpec passengerCar() {
            VehicleModelSpec s;
            s.type = VehicleType::PassengerCar;
            s.length_m = 4.6;
            s.width_m = 1.9;
            s.wheelbase_m = 2.8;
            s.limits.max_speed_mps = 22.0;
            s.limits.max_accel_mps2 = 3.0;
            s.limits.max_decel_mps2 = 6.5;
            s.limits.comfort_decel_mps2 = 3.5;
            s.limits.max_jerk_mps3 = 8.0;
            s.limits.max_curvature_inv_m = 0.22;
            s.limits.max_curvature_rate = 0.35;
            return s;
        }

        static VehicleModelSpec tractorSemitrailer() {
            VehicleModelSpec s;
            s.type = VehicleType::TractorSemitrailer;
            s.length_m = 6.2;
            s.width_m = 2.5;
            s.wheelbase_m = 3.8;
            s.hitch_offset_from_rear_m = 1.5;
            s.trailer_length_m = 12.0;
            s.trailer_width_m = 2.55;
            s.trailer_wheelbase_m = 8.5;
            s.trailer_front_overhang_m = 1.2;
            s.limits.max_speed_mps = 18.0;
            s.limits.max_accel_mps2 = 1.8;
            s.limits.max_decel_mps2 = 4.5;
            s.limits.comfort_decel_mps2 = 2.5;
            s.limits.max_jerk_mps3 = 4.5;
            s.limits.max_curvature_inv_m = 0.11;
            s.limits.max_curvature_rate = 0.15;
            s.limits.max_articulation_rad = 0.65;
            return s;
        }
    };

    /**
     * @brief 2D point in SI meters.
     */
    struct Point2D {
        double x = 0.0;
        double y = 0.0;
    };

    /**
     * @brief Full 2D oriented bounding box (OBB) representing a vehicle body footprint.
     */
    struct OrientedBox2D {
        double cx = 0.0;
        double cy = 0.0;
        double yaw = 0.0;
        double length = 4.5;
        double width = 1.9;

        std::array<Point2D, 4> corners() const;
    };

    /**
     * @brief Exact Separating Axis Theorem (SAT) overlap test for two 2D OBBs.
     */
    bool obbOverlap(const OrientedBox2D& a, const OrientedBox2D& b, double margin_m = 0.0);

    /**
     * @brief Exact minimum Euclidean distance [m] between two 2D OBBs (0.0 if overlapping).
     */
    double obbMinDistance(const OrientedBox2D& a, const OrientedBox2D& b);

    /**
     * @brief Single discrete state along a continuous candidate trajectory (SI units).
     */
    struct TrajectoryPoint {
        double t = 0.0;           ///< Relative time offset [s] (t_0 = 0)
        double x = 0.0;           ///< Longitudinal position [m]
        double y = 0.0;           ///< Lateral position [m]
        double v = 0.0;           ///< Speed [m/s]
        double yaw = 0.0;         ///< Tractor / vehicle heading [rad]
        double a = 0.0;           ///< Longitudinal acceleration [m/s^2]
        double kappa = 0.0;       ///< Path curvature [1/m]
        double trailer_yaw = 0.0; ///< Semitrailer heading [rad] (equals yaw for PassengerCar)
    };

    /**
     * @brief Continuous candidate trajectory represented on a strictly increasing time grid.
     */
    struct Trajectory {
        double start_timestamp = 0.0;
        std::vector<TrajectoryPoint> points;
        std::string label;

        bool empty() const { return points.empty(); }
        size_t size() const { return points.size(); }
    };

    /**
     * @brief Spatiotemporal predicted occupancy box for one surrounding agent at time offset t.
     */
    struct PredictedOccupancyBox {
        double time_offset_s = 0.0;
        int64_t agent_id = -1;
        OrientedBox2D box;
        double vx = 0.0;
        double vy = 0.0;
        double probability_weight = 1.0;
    };

    /**
     * @brief Predicted multi-step occupancy sequence for one surrounding traffic participant.
     */
    struct PredictedAgentOccupancy {
        int64_t agent_id = -1;
        bool is_key_interactive = false;
        std::vector<PredictedOccupancyBox> boxes;
    };

    /**
     * @brief Drivable road lateral corridor bounds and traffic rules (SI units).
     */
    struct RoadBoundarySpec {
        double y_min_m = -2.2;
        double y_max_m = 5.7;
        double speed_limit_mps = 15.0;
    };

    /**
     * @brief Independent Safety Verification thresholds (Layer 5).
     */
    struct SafetyCheckConfig {
        double min_clearance_m = 0.50;          ///< Minimum allowed OBB-to-OBB clearance [m]
        double min_ttc_s = 1.50;                ///< Minimum allowed dynamic TTC [s] when closing
        double ttc_lateral_gate_m = 0.45;       ///< Lateral collision-corridor margin for TTC [m]
        double road_boundary_tol_m = 0.05;      ///< Tolerance on road boundary containment [m]
        double continuity_pos_tol_m = 0.45;     ///< Max allowed step kinematic integration residual [m]
        double continuity_vel_tol_mps = 0.50;   ///< Max allowed velocity integration residual [m/s]
        double dynamics_tol = 1e-3;             ///< Tolerance on kinematic limits
        double stop_line_margin_m = 0.25;       ///< Required margin ahead of yield stop-line [m]
        bool require_stoppability_before_stopline = true;
    };

    /**
     * @brief Enumerated independent safety failure categories.
     */
    enum class SafetyViolationType {
        None,
        EmptyOrInvalidTrajectory,
        NonMonotonicTime,
        StateDiscontinuity,
        SpeedLimitExceeded,
        DynamicsLimitExceeded,
        ArticulationLimitExceeded,
        RoadBoundaryExceeded,
        OccupancyCollisionOrClearance,
        LowTTC,
        UnstoppableBeforeStopLine
    };

    inline const char* toString(const SafetyViolationType type) {
        switch (type) {
            case SafetyViolationType::None:                          return "None";
            case SafetyViolationType::EmptyOrInvalidTrajectory:      return "EmptyOrInvalidTrajectory";
            case SafetyViolationType::NonMonotonicTime:              return "NonMonotonicTime";
            case SafetyViolationType::StateDiscontinuity:            return "StateDiscontinuity";
            case SafetyViolationType::SpeedLimitExceeded:            return "SpeedLimitExceeded";
            case SafetyViolationType::DynamicsLimitExceeded:         return "DynamicsLimitExceeded";
            case SafetyViolationType::ArticulationLimitExceeded:     return "ArticulationLimitExceeded";
            case SafetyViolationType::RoadBoundaryExceeded:          return "RoadBoundaryExceeded";
            case SafetyViolationType::OccupancyCollisionOrClearance: return "OccupancyCollisionOrClearance";
            case SafetyViolationType::LowTTC:                        return "LowTTC";
            case SafetyViolationType::UnstoppableBeforeStopLine:     return "UnstoppableBeforeStopLine";
        }
        return "UnknownSafetyViolationType";
    }

    struct SafetyViolationDetail {
        SafetyViolationType type = SafetyViolationType::None;
        size_t step_index = 0;
        double time_offset_s = 0.0;
        int64_t agent_id = -1;
        double measured_value = 0.0;
        double limit_value = 0.0;
        std::string message;
    };

    /**
     * @brief Complete Layer 5 independent safety verification report.
     */
    struct SafetyVerificationReport {
        bool safe = false;
        double min_obb_clearance_m = std::numeric_limits<double>::infinity();
        double min_ttc_s = std::numeric_limits<double>::infinity();
        double max_speed_mps = 0.0;
        double max_accel_mps2 = 0.0;
        double max_decel_mps2 = 0.0;
        double max_jerk_mps3 = 0.0;
        double max_curvature_inv_m = 0.0;
        double max_articulation_rad = 0.0;
        double max_road_boundary_violation_m = 0.0;
        double min_stoppability_margin_m = std::numeric_limits<double>::infinity();
        std::vector<SafetyViolationDetail> violations;

        bool hasViolation(const SafetyViolationType type) const {
            for (const auto& v : violations) {
                if (v.type == type) return true;
            }
            return false;
        }
    };

    /**
     * @brief Layer 5 Independent Safety Verifier.
     *
     * Independently checks every candidate trajectory against:
     *   - Trajectory timing, finiteness, and kinematic state continuity;
     *   - Vehicle dynamics limits (speed, accel, decel, jerk, curvature, articulation);
     *   - Complete geometric footprint (single body or tractor+semitrailer) within road boundaries;
     *   - Multi-agent predicted occupancy (including BOTH key interactive & non-selected agents);
     *   - Dynamic OBB clearance & TTC;
     *   - Stoppability / braking feasibility before any active yield stop-line.
     */
    class IndependentSafetyVerifier {
        public:
            explicit IndependentSafetyVerifier(const SafetyCheckConfig& config = SafetyCheckConfig{});

            void setConfig(const SafetyCheckConfig& config) { config_ = config; }
            const SafetyCheckConfig& getConfig() const { return config_; }

            /**
             * @brief Extracts full geometric footprint OBB(s) at a trajectory point:
             *   - 1 OBB for PassengerCar
             *   - 2 OBBs (tractor + semitrailer) for TractorSemitrailer
             */
            static std::vector<OrientedBox2D> extractEgoFootprints(
                const TrajectoryPoint& pt,
                const VehicleModelSpec& vehicle
            );

            /**
             * @brief Builds spatiotemporal predicted occupancies for ALL valid agents in scene
             * (belief-weighted rollout for key interactive agents with beliefs; constant-velocity
             * conservative rollout for non-selected agents so none are dropped from safety checks).
             */
            static std::vector<PredictedAgentOccupancy> buildSceneOccupancies(
                const interaction::InteractionScene& scene,
                const std::vector<interaction::AgentIntentBelief>& key_beliefs,
                double horizon_s,
                double dt_s
            );

            /**
             * @brief Runs complete independent safety verification on candidate trajectory.
             */
            SafetyVerificationReport verify(
                const Trajectory& trajectory,
                const VehicleModelSpec& vehicle,
                const RoadBoundarySpec& road_bounds,
                const std::vector<PredictedAgentOccupancy>& occupancies,
                std::optional<double> active_stop_line_x = std::nullopt
            ) const;

        private:
            SafetyCheckConfig config_;
    };

} // namespace MPC_POMDP::adapters

#endif
