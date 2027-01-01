#ifndef MPC_POMDP_INTERACTION_AGENT_SELECTION_HEADER_FILE
#define MPC_POMDP_INTERACTION_AGENT_SELECTION_HEADER_FILE

#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

#include "interaction/InteractionScene.hpp"

namespace MPC_POMDP::interaction {

    /**
     * @brief Configuration for Top-K key interactive agent selection (Layer 1).
     */
    struct AgentSelectionConfig {
        size_t top_k = 1;                     ///< Configurable K (M1 baseline K=1; supports K=2,3,...)
        double max_interaction_range_m = 100.0;
        double prediction_horizon_s = 4.0;
        double dt_s = 0.2;
        double corridor_half_width_m = 2.2;
        double ttc_horizon_s = 6.0;
        double max_stale_age_s = 0.5;
        double min_confidence = 0.2;
        double min_score_threshold = 0.05;

        // Scoring weights (positive)
        double w_conflict_zone = 3.0;
        double w_corridor_overlap = 2.0;
        double w_ttc = 3.5;
        double w_min_distance = 2.5;
        double w_priority = 1.0;
        double behind_discount = 0.35;        ///< Downweight non-closing vehicles behind ego
    };

    /**
     * @brief Explainable criticality evaluation for a single candidate agent.
     */
    struct AgentSelectionScore {
        int64_t agent_id = -1;
        ObservationStatus obs_status = ObservationStatus::Invalid;
        bool eligible = false;
        double total_score = 0.0;
        double current_distance_m = std::numeric_limits<double>::infinity();
        double min_predicted_distance_m = std::numeric_limits<double>::infinity();
        double time_to_min_distance_s = std::numeric_limits<double>::infinity();
        double ttc_s = std::numeric_limits<double>::infinity();
        bool enters_ego_corridor = false;
        bool overlaps_conflict_zone = false;
        std::string reason;
    };

    /**
     * @brief Output of Top-K selection: separates selected key interactive agents
     * from non-selected agents (which remain available for continuous planning & safety checks).
     */
    struct AgentSelectionResult {
        double timestamp = 0.0;
        bool ego_valid = false;
        std::vector<AgentKinematicState> selected_agents;
        std::vector<AgentKinematicState> non_selected_agents;
        std::vector<AgentSelectionScore> all_scores;
    };

    /**
     * @brief Deterministic Top-K key agent selector based on spatiotemporal conflict-zone
     * overlap, ego corridor reachability, TTC, minimum predicted distance, and priority.
     */
    class KeyAgentSelector {
        public:
            explicit KeyAgentSelector(const AgentSelectionConfig& config = AgentSelectionConfig{});

            void setConfig(const AgentSelectionConfig& config);
            const AgentSelectionConfig& getConfig() const { return config_; }

            AgentSelectionResult select(const InteractionScene& scene) const;

        private:
            AgentSelectionConfig config_;

            AgentSelectionScore evaluateAgent(
                const InteractionScene& scene,
                const AgentKinematicState& agent
            ) const;
    };

} // namespace MPC_POMDP::interaction

#endif
