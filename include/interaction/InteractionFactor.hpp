#ifndef MPC_POMDP_INTERACTION_FACTOR_HEADER_FILE
#define MPC_POMDP_INTERACTION_FACTOR_HEADER_FILE

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "interaction/IntentBelief.hpp"
#include "interaction/InteractionScene.hpp"

namespace MPC_POMDP::interaction {

    /**
     * @brief Explicit inference method tag so callers and logs never conflate
     * independent approximation, approximate loopy inference, and exact joint enumeration.
     */
    enum class FactorInferenceMethod {
        Independent,             ///< Ignores pairwise edges E (independent agent approximation)
        DampedBeliefPropagation, ///< Sum-product Loopy BP (exact on trees/forests; approx on cyclic graphs)
        MeanField,               ///< Variational mean-field approximation
        ExactJointOracle         ///< Brute-force |Z|^K joint enumeration (small K <= 5 verification only)
    };

    inline const char* toString(const FactorInferenceMethod method) {
        switch (method) {
            case FactorInferenceMethod::Independent:             return "Independent";
            case FactorInferenceMethod::DampedBeliefPropagation: return "DampedBeliefPropagation";
            case FactorInferenceMethod::MeanField:               return "MeanField";
            case FactorInferenceMethod::ExactJointOracle:        return "ExactJointOracle";
        }
        return "UnknownFactorInferenceMethod";
    }

    /**
     * @brief Semantic interaction relation represented by a pairwise factor edge psi_{ij}(z_i, z_j).
     */
    enum class PairwiseRelationType {
        CarFollowing,  ///< Directed: node_i follows leader node_j in same lane
        ConflictZone,  ///< Undirected/priority-biased: crossing/shared conflict box exclusion
        MergeGap,      ///< Adjacent-lane merge gap coordination / mutual exclusion
        OncomingYield  ///< Opposite-direction negotiation
    };

    inline const char* toString(const PairwiseRelationType type) {
        switch (type) {
            case PairwiseRelationType::CarFollowing:  return "CarFollowing";
            case PairwiseRelationType::ConflictZone:  return "ConflictZone";
            case PairwiseRelationType::MergeGap:      return "MergeGap";
            case PairwiseRelationType::OncomingYield: return "OncomingYield";
        }
        return "UnknownPairwiseRelationType";
    }

    /**
     * @brief Unary factor phi_i(z_i) for one key interactive agent.
     */
    struct UnaryFactor {
        int64_t agent_id = -1;
        std::vector<double> phi = std::vector<double>(kNumManeuverModes, 1.0 / static_cast<double>(kNumManeuverModes));
    };

    /**
     * @brief Strictly positive pairwise potential matrix psi_{ij}(z_i, z_j) between graph nodes
     * node_i and node_j (0-indexed into InteractionGraph::nodes).
     */
    struct PairwiseFactorEdge {
        size_t node_i = 0;
        size_t node_j = 0;
        int64_t agent_id_i = -1;
        int64_t agent_id_j = -1;
        PairwiseRelationType relation = PairwiseRelationType::ConflictZone;
        double coupling_strength = 0.0; ///< Continuous coupling in [0, 1]
        std::array<std::array<double, kNumManeuverModes>, kNumManeuverModes> psi{};

        double at(const ManeuverMode zi, const ManeuverMode zj) const {
            return psi[static_cast<size_t>(zi)][static_cast<size_t>(zj)];
        }

        bool isStrictlyPositiveFinite() const {
            for (size_t r = 0; r < kNumManeuverModes; ++r) {
                for (size_t c = 0; c < kNumManeuverModes; ++c) {
                    const double v = psi[r][c];
                    if (!std::isfinite(v) || v <= 0.0) return false;
                }
            }
            return true;
        }
    };

    /**
     * @brief Sparse multi-agent interaction factor graph over K key interactive agents.
     */
    struct InteractionGraph {
        double timestamp = 0.0;
        std::vector<UnaryFactor> nodes;
        std::vector<PairwiseFactorEdge> edges;
        bool is_acyclic = true;

        size_t numNodes() const { return nodes.size(); }
        size_t numEdges() const { return edges.size(); }

        /**
         * @brief Checks whether the undirected edge set is a forest (no cycles).
         */
        bool computeIsAcyclic() const;

        /**
         * @brief Estimated memory footprint [bytes] of the factorized representation
         * (unary potentials + sparse edge potentials + BP messages).
         */
        size_t estimatedFactorizedBytes() const;

        /**
         * @brief Theoretical joint state table size |Z|^K for comparison (0 if K > 10 overflow guard).
         */
        uint64_t exactJointStateCount() const;
    };

    /**
     * @brief Configuration for sparse interaction graph construction and approximate inference.
     */
    struct FactorizedBeliefConfig {
        FactorInferenceMethod method = FactorInferenceMethod::DampedBeliefPropagation;
        double max_pair_distance_m = 45.0;
        double car_following_max_gap_m = 32.0;
        double merge_max_lon_gap_m = 25.0;
        double conflict_zone_range_m = 35.0;
        double min_edge_strength = 0.10;
        size_t max_edges_per_node = 3;
        double factor_temperature = 1.0; ///< Scales pairwise log-potentials (>= 0)

        // Iterative solver parameters (Damped BP / Mean-Field CAVI)
        int max_iterations = 100;
        double convergence_tol = 1e-10;
        double damping = 0.6; ///< BP message update damping in (0, 1] for stability on cyclic graphs
    };

    /**
     * @brief Pairwise marginal distribution b_e(z_i, z_j) for an edge in the factor graph.
     */
    struct PairwiseMarginal {
        size_t node_i = 0;
        size_t node_j = 0;
        int64_t agent_id_i = -1;
        int64_t agent_id_j = -1;
        std::array<std::array<double, kNumManeuverModes>, kNumManeuverModes> joint_probs{};
    };

    /**
     * @brief Complexity, convergence, and honesty metadata for one multi-agent belief inference run.
     */
    struct FactorizedInferenceStats {
        FactorInferenceMethod method = FactorInferenceMethod::Independent;
        bool used_pairwise_factors = false;
        bool is_exact = false;
        bool is_acyclic_graph = true;
        bool converged = true;
        size_t num_agents = 0;
        size_t num_edges = 0;
        int iterations = 0;
        double final_residual = 0.0;
        double inference_time_us = 0.0;
        size_t factorized_memory_bytes = 0;
        uint64_t exact_joint_states = 0;
        std::string approximation_summary;
    };

    /**
     * @brief Complete output of Multi-Agent Factorized Belief inference.
     */
    struct FactorizedBeliefResult {
        double timestamp = 0.0;
        std::vector<AgentIntentBelief> marginals;
        std::vector<PairwiseMarginal> pairwise_marginals;
        FactorizedInferenceStats stats;
    };

    /**
     * @brief Quantitative error report comparing approximate marginals against exact joint oracle.
     */
    struct BeliefApproximationError {
        double max_tv_distance = 0.0;    ///< max_i 0.5 * sum_z |b_i(z) - b*_i(z)|
        double mean_tv_distance = 0.0;
        double max_kl_divergence = 0.0;  ///< max_i D_KL(b*_i || b_i)
        double mean_kl_divergence = 0.0;
        double max_abs_diff = 0.0;       ///< max_{i,z} |b_i(z) - b*_i(z)|
        std::vector<double> per_agent_tv;
    };

    /**
     * @brief Multi-agent factor graph builder, approximate inference engine, and
     * small-scale exact joint enumeration oracle (M3).
     */
    class FactorizedBeliefEstimator {
        public:
            explicit FactorizedBeliefEstimator(const FactorizedBeliefConfig& config = FactorizedBeliefConfig{});

            void setConfig(const FactorizedBeliefConfig& config);
            const FactorizedBeliefConfig& getConfig() const { return config_; }

            /**
             * @brief Constructs a strictly positive pairwise potential matrix psi(z_i, z_j)
             * for a given semantic interaction relation and coupling strength.
             */
            PairwiseFactorEdge makePairwiseFactor(
                size_t node_i,
                size_t node_j,
                int64_t agent_id_i,
                int64_t agent_id_j,
                PairwiseRelationType relation,
                double coupling_strength,
                double priority_bias_i = 0.0
            ) const;

            /**
             * @brief Builds a sparse InteractionGraph from an InteractionScene, K selected
             * key agents, and their single-agent unary beliefs phi_i(z_i).
             */
            InteractionGraph buildInteractionGraph(
                const InteractionScene& scene,
                const std::vector<AgentKinematicState>& selected_agents,
                const std::vector<AgentIntentBelief>& unary_beliefs
            ) const;

            /**
             * @brief Runs factorized belief inference on an InteractionGraph using configured method.
             */
            FactorizedBeliefResult infer(const InteractionGraph& graph) const;

            /**
             * @brief Runs factorized belief inference with an explicit method override
             * (useful for side-by-side Independent vs DampedBP vs MeanField vs ExactJointOracle).
             */
            FactorizedBeliefResult infer(
                const InteractionGraph& graph,
                FactorInferenceMethod method_override
            ) const;

            /**
             * @brief Computes exact joint enumeration marginals over all |Z|^K states (K <= 5).
             * Throws std::invalid_argument if K > 5.
             */
            FactorizedBeliefResult computeExactJointOracle(const InteractionGraph& graph) const;

        private:
            FactorizedBeliefConfig config_;

            FactorizedBeliefResult runIndependent(const InteractionGraph& graph) const;
            FactorizedBeliefResult runDampedBP(const InteractionGraph& graph) const;
            FactorizedBeliefResult runMeanField(const InteractionGraph& graph) const;
    };

    /**
     * @brief Quantifies marginal approximation error of approx_result relative to exact_oracle.
     */
    BeliefApproximationError computeApproximationError(
        const FactorizedBeliefResult& approx_result,
        const FactorizedBeliefResult& exact_oracle
    );

} // namespace MPC_POMDP::interaction

#endif
