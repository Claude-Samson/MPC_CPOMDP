#ifndef MPC_POMDP_INTERACTION_SCENE_HEADER_FILE
#define MPC_POMDP_INTERACTION_SCENE_HEADER_FILE

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "interaction/AgentState.hpp"

namespace MPC_POMDP::interaction {

    /**
     * @brief Axis-aligned or circular spatiotemporal conflict region (e.g. intersection box,
     * highway merge gore, overtaking conflict zone) in SI meters.
     */
    struct ConflictZone {
        int64_t zone_id = 0;
        std::string label;
        double center_x = 0.0;       ///< [m]
        double center_y = 0.0;       ///< [m]
        double half_length_x = 5.0;  ///< [m]
        double half_width_y = 3.5;   ///< [m]
        TrafficPriority ego_priority = TrafficPriority::Equal;

        bool containsPoint(const double px, const double py, const double margin = 0.0) const {
            return std::fabs(px - center_x) <= (half_length_x + margin) &&
                   std::fabs(py - center_y) <= (half_width_y + margin);
        }

        double distanceToPoint(const double px, const double py) const {
            const double dx = std::max(0.0, std::fabs(px - center_x) - half_length_x);
            const double dy = std::max(0.0, std::fabs(py - center_y) - half_width_y);
            return std::hypot(dx, dy);
        }
    };

    /**
     * @brief Road geometry context for the ego reference lane (SI units).
     */
    struct RoadContext {
        int ego_lane_id = 0;
        double ego_lane_center_y = 0.0;  ///< [m]
        double lane_width = 3.5;         ///< [m]
        double ego_lane_heading = 0.0;   ///< [rad]
        double speed_limit = 15.0;       ///< [m/s]
    };

    /**
     * @brief Complete snapshot of one traffic interaction planning frame.
     *
     * Serves as the real traffic-semantic input boundary for Layer 1 (Key Agent Selection)
     * and Layer 2 (Bayesian Intent Estimation), decoupling M1+ modules from static
     * Cassandra POMDP files.
     */
    struct InteractionScene {
        double timestamp = 0.0;  ///< [s]
        int64_t frame_id = 0;
        AgentKinematicState ego;
        std::vector<AgentKinematicState> agents;
        RoadContext road;
        std::vector<ConflictZone> conflict_zones;

        const AgentKinematicState* findAgent(const int64_t agent_id) const {
            for (const auto& a : agents) {
                if (a.id == agent_id) return &a;
            }
            return nullptr;
        }
    };

} // namespace MPC_POMDP::interaction

#endif
