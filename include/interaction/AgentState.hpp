#ifndef MPC_POMDP_INTERACTION_AGENT_STATE_HEADER_FILE
#define MPC_POMDP_INTERACTION_AGENT_STATE_HEADER_FILE

#include <cmath>
#include <cstdint>
#include <optional>
#include <string>

namespace MPC_POMDP::interaction {

    /**
     * @brief Explicit observation validity classification.
     *
     * Missing kinematics (velocity, yaw, footprint) are represented via std::optional
     * and NEVER silently defaulted to 0.0.
     */
    enum class ObservationStatus {
        Valid,          ///< Fresh, finite, high-confidence observation with full kinematics
        LowConfidence,  ///< Fresh and finite, but below full-confidence threshold
        Missing,        ///< Agent absent or missing required kinematic/footprint fields
        Stale,          ///< Observation timestamp exceeds max allowed age or is in the future
        Invalid         ///< Non-finite values, negative dimensions, or out-of-range confidence
    };

    inline const char* toString(const ObservationStatus status) {
        switch (status) {
            case ObservationStatus::Valid:         return "Valid";
            case ObservationStatus::LowConfidence: return "LowConfidence";
            case ObservationStatus::Missing:       return "Missing";
            case ObservationStatus::Stale:         return "Stale";
            case ObservationStatus::Invalid:       return "Invalid";
        }
        return "UnknownObservationStatus";
    }

    /**
     * @brief Right-of-way / traffic priority relative to the ego vehicle.
     */
    enum class TrafficPriority {
        Unknown,
        EgoHasPriority,
        AgentHasPriority,
        Equal
    };

    /**
     * @brief Kinematic and geometric state of a traffic participant in strict SI units:
     *   - timestamp: [s]
     *   - x, y:      [m] (local road/world frame; x longitudinal, y lateral left-positive)
     *   - vx, vy:    [m/s]
     *   - ax, ay:    [m/s^2]
     *   - yaw:       [rad]
     *   - length, width: [m]
     *   - lane_offset_y: [m] (lateral offset relative to assigned lane center)
     *
     * Note: No Eigen types are exposed in this public ABI struct.
     */
    struct AgentKinematicState {
        int64_t id = -1;
        double timestamp = 0.0;

        // Position [m]
        double x = 0.0;
        double y = 0.0;

        // Velocity [m/s] (explicitly optional; never silently assumed 0)
        std::optional<double> vx;
        std::optional<double> vy;

        // Optional acceleration measurement [m/s^2]
        std::optional<double> ax;
        std::optional<double> ay;

        // Heading [rad] (explicitly optional)
        std::optional<double> yaw;

        // Geometric footprint [m] (explicitly optional; must be > 0 when present)
        std::optional<double> length;
        std::optional<double> width;

        // Optional lane-level semantic context
        std::optional<int> lane_id;
        std::optional<double> lane_offset_y;

        // Detection / tracking confidence in [0, 1]
        double confidence = 1.0;

        // Priority relative to ego
        TrafficPriority priority = TrafficPriority::Unknown;

        bool hasCompleteKinematics() const {
            return vx.has_value() && vy.has_value() && yaw.has_value() &&
                   length.has_value() && width.has_value();
        }

        std::optional<double> speed() const {
            if (!vx.has_value() || !vy.has_value()) return std::nullopt;
            return std::hypot(*vx, *vy);
        }
    };

    /**
     * @brief Validates an AgentKinematicState against the current scene timestamp
     * and freshness/confidence thresholds.
     */
    inline ObservationStatus validateAgentState(
        const AgentKinematicState& state,
        const double scene_timestamp,
        const double max_stale_age_s = 0.5,
        const double min_confidence = 0.2,
        const double full_confidence = 0.7
    ) {
        if (state.id < 0 || !std::isfinite(state.timestamp) || !std::isfinite(scene_timestamp) ||
            !std::isfinite(state.x) || !std::isfinite(state.y) ||
            !std::isfinite(state.confidence) || state.confidence < 0.0 || state.confidence > 1.0) {
            return ObservationStatus::Invalid;
        }

        auto checkOptFinite = [](const std::optional<double>& opt) {
            return !opt.has_value() || std::isfinite(*opt);
        };
        if (!checkOptFinite(state.vx) || !checkOptFinite(state.vy) ||
            !checkOptFinite(state.ax) || !checkOptFinite(state.ay) ||
            !checkOptFinite(state.yaw) || !checkOptFinite(state.length) ||
            !checkOptFinite(state.width) || !checkOptFinite(state.lane_offset_y)) {
            return ObservationStatus::Invalid;
        }

        if ((state.length.has_value() && *state.length <= 0.0) ||
            (state.width.has_value() && *state.width <= 0.0)) {
            return ObservationStatus::Invalid;
        }

        const double age = scene_timestamp - state.timestamp;
        if (age > max_stale_age_s || age < -1e-6) {
            return ObservationStatus::Stale;
        }

        if (!state.hasCompleteKinematics()) {
            return ObservationStatus::Missing;
        }

        if (state.confidence < min_confidence) {
            return ObservationStatus::Invalid;
        }
        if (state.confidence < full_confidence) {
            return ObservationStatus::LowConfidence;
        }

        return ObservationStatus::Valid;
    }

    /**
     * @brief Wraps an angle in radians into (-pi, pi].
     */
    inline double wrapAngleRad(double angle) {
        constexpr double kPi = 3.14159265358979323846;
        constexpr double kTwoPi = 2.0 * kPi;
        while (angle > kPi) angle -= kTwoPi;
        while (angle <= -kPi) angle += kTwoPi;
        return angle;
    }

} // namespace MPC_POMDP::interaction

#endif
