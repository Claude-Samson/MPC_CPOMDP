#ifndef MPC_POMDP_DECISION_MULTI_AGENT_CPOMDP_HEADER_FILE
#define MPC_POMDP_DECISION_MULTI_AGENT_CPOMDP_HEADER_FILE

#include <array>
#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

#include "decision/BehaviorAction.hpp"
#include "decision/DecisionResult.hpp"
#include "decision/RiskBudget.hpp"
#include "interaction/AgentSelection.hpp"
#include "interaction/BayesianIntentEstimator.hpp"
#include "interaction/InteractionFactor.hpp"
#include "interaction/InteractionScene.hpp"
#include "interaction/ResponseModel.hpp"

namespace MPC_POMDP::decision {

    /**
     * @brief Explicit per-agent Markov/risk/cost specification for one key agent i
     * in the Multi-Agent C-POMDP.
     *
     * Separating this pure-STL specification from the internal SparseModel allows:
     *   1. Clean C++17 ABI without exposing Eigen/NLOPT/IPOPT in decision headers;
     *   2. Direct independent oracle evaluation of multi-agent cumulative first-hitting risk
     *      and discounted cost;
     *   3. Exact analytical test cases alongside scene-driven traffic models.
     */
    struct AgentDecisionModelSpec {
        int64_t agent_id = -1;
        double criticality_weight = 1.0;
        std::vector<double> initial_belief = std::vector<double>(
            interaction::kNumManeuverModes,
            1.0 / static_cast<double>(interaction::kNumManeuverModes)
        );
        /// transitions[a_idx]: 6x6 row-stochastic P(z' | z, a^E, c_i) for each active action a_idx
        std::vector<interaction::ConditionalTransitionMatrix> transitions;
        /// step_violation_prob[a_idx][z]: probability of collision/violation in one step when agent is in mode z
        std::vector<std::array<double, interaction::kNumManeuverModes>> step_violation_prob;
        /// interaction_cost[a_idx][z]: stage interaction + uncertainty cost attributable to agent i
        std::vector<std::array<double, interaction::kNumManeuverModes>> interaction_cost;
    };

    /**
     * @brief Complete Multi-Agent C-POMDP problem specification over active ego actions
     * and K key interactive agents.
     */
    struct MultiAgentProblemSpec {
        double timestamp = 0.0;
        int horizon = 3;
        double discount = 0.95;
        double epsilon_total = 0.05;
        std::vector<EgoBehavior> active_actions;
        /// ego_stage_cost[a_idx]: ego-level Progress + Rule + Comfort stage cost for each active action
        std::vector<double> ego_stage_cost;
        std::vector<AgentDecisionModelSpec> agents;
    };

    /**
     * @brief Independent pure-C++ mathematical oracle for MultiAgentProblemSpec.
     *
     * Evaluates exact discounted cost, per-agent cumulative first-hitting violation P(C_i)
     * over t = 1..H, Boole union bound sum_i P(C_i), and exhaustive small-scale policy search
     * WITHOUT using SparseModel, CPOMDPObjective, NLOPT, or IPOPT.
     */
    struct OraclePolicyEvaluation {
        double expected_cost = 0.0;
        double union_bound_risk = 0.0;
        double independent_union_risk = 0.0;
        bool feasible = false;
        std::vector<AgentRiskStatus> per_agent_risk;
        std::vector<double> gamma;
    };

    class MultiAgentPolicyOracle {
        public:
            /**
             * @brief Independently evaluates any open-loop policy gamma[t * A + a] on problem.
             */
            static OraclePolicyEvaluation evaluatePolicy(
                const MultiAgentProblemSpec& problem,
                const std::vector<double>& gamma,
                RiskAllocationStrategy risk_strategy = RiskAllocationStrategy::Uniform,
                double feasibility_tol = 1e-6
            );

            /**
             * @brief Exhaustively searches over deterministic policies and pairwise mixtures
             * on small-horizon problems (H <= 3) to produce an independent optimality reference.
             */
            static OraclePolicyEvaluation findReferenceOptimalPolicy(
                const MultiAgentProblemSpec& problem,
                int grid_steps = 40,
                RiskAllocationStrategy risk_strategy = RiskAllocationStrategy::Uniform,
                double feasibility_tol = 1e-6
            );
    };

    /**
     * @brief Builds an actionable MultiAgentProblemSpec and scene-appropriate ActionMask
     * from an InteractionScene, selected key agents, and their M3 factorized beliefs.
     */
    class MultiAgentCPOMDPBuilder {
        public:
            explicit MultiAgentCPOMDPBuilder(const MultiAgentDecisionConfig& config = MultiAgentDecisionConfig{});

            void setConfig(const MultiAgentDecisionConfig& config);
            const MultiAgentDecisionConfig& getConfig() const { return config_; }

            /**
             * @brief Computes admissible ego behaviors for the current traffic scene.
             * Inapplicable actions are masked out; Abort is always preserved as fallback.
             */
            ActionMask computeActionMask(
                const interaction::InteractionScene& scene,
                const std::vector<interaction::AgentKinematicState>& selected_agents
            ) const;

            /**
             * @brief Builds a complete MultiAgentProblemSpec using M2 ResponseTransitionModel,
             * M3 factorized marginal beliefs, geometric violation probabilities, and
             * multi-objective cost decomposition (Progress/Rule/Comfort/Interaction/Uncertainty).
             */
            MultiAgentProblemSpec buildProblem(
                const interaction::InteractionScene& scene,
                const std::vector<interaction::AgentKinematicState>& selected_agents,
                const std::vector<interaction::AgentIntentBelief>& agent_beliefs,
                const std::vector<double>& agent_criticality_scores = {},
                const std::map<int64_t, double>& cooperativeness_priors = {}
            ) const;

        private:
            MultiAgentDecisionConfig config_;
            interaction::ResponseTransitionModel response_model_;
    };

    /**
     * @brief Rolling-horizon Multi-Agent C-POMDP Decision MPC (Layer 3 / M4).
     *
     * Integrates:
     *   - M1: KeyAgentSelector + BayesianIntentEstimator
     *   - M2: Ego-action-conditioned ResponseTransitionModel
     *   - M3: FactorizedBeliefEstimator (sparse pairwise interaction graph + Damped BP)
     *   - M0/M0.5: Mathematically audited NLOPT / IPOPT C-POMDP solvers with warm-start & multi-start
     *   - M4: Action masking, union-bound risk verification, deterministic/risk-safe extraction,
     *         and explicit safe fallback on failure/timeout/infeasibility.
     */
    class MultiAgentDecisionMPC {
        public:
            explicit MultiAgentDecisionMPC(const MultiAgentDecisionConfig& config = MultiAgentDecisionConfig{});

            void setConfig(const MultiAgentDecisionConfig& config);
            const MultiAgentDecisionConfig& getConfig() const { return config_; }

            /**
             * @brief Resets rolling belief history, warm-start cache, and previous ego action.
             */
            void reset();

            /**
             * @brief Sets optional slow cooperativeness prior in [0, 1] for a specific agent ID.
             */
            void setAgentCooperativenessPrior(int64_t agent_id, double cooperativeness);

            /**
             * @brief Solves an explicit MultiAgentProblemSpec directly using the configured
             * C-POMDP solver (NLOPT or IPOPT), warm-start, risk verification, and fallback logic.
             */
            DecisionResult solveProblem(
                const MultiAgentProblemSpec& problem,
                const std::vector<double>& warm_start_gamma = {},
                const std::vector<EgoBehavior>& warm_start_actions = {}
            );

            /**
             * @brief Runs a full rolling-horizon closed-loop decision step on an InteractionScene:
             *   1. Validates scene & selects Top-K key interactive agents (M1);
             *   2. Updates per-agent Bayesian intent beliefs conditioned on previous ego behavior (M1+M2);
             *   3. Runs sparse pairwise factorized belief inference (M3);
             *   4. Builds MultiAgentProblemSpec with scene action masking;
             *   5. Solves C-POMDP with shifted warm-start from previous cycle;
             *   6. Independently verifies union-bound risk & extracts executable EgoBehavior (or safe fallback).
             */
            DecisionResult step(const interaction::InteractionScene& scene);

            /**
             * @brief Stateless/explicit-belief planning step on a scene (does not mutate internal
             * Bayesian estimator; still supports optional warm-start if enabled).
             */
            DecisionResult planWithBeliefs(
                const interaction::InteractionScene& scene,
                const std::vector<interaction::AgentKinematicState>& selected_agents,
                const std::vector<interaction::AgentIntentBelief>& agent_beliefs,
                const std::vector<double>& criticality_scores = {}
            );

            EgoBehavior lastExecutedBehavior() const { return last_behavior_; }
            bool hasWarmStart() const { return !last_gamma_.empty(); }

        private:
            MultiAgentDecisionConfig config_;
            interaction::KeyAgentSelector selector_;
            interaction::BayesianIntentEstimator intent_estimator_;
            interaction::FactorizedBeliefEstimator factor_estimator_;
            MultiAgentCPOMDPBuilder builder_;

            std::map<int64_t, double> cooperativeness_priors_;
            EgoBehavior last_behavior_ = EgoBehavior::Keep;
            bool has_previous_step_ = false;
            std::vector<double> last_gamma_;
            std::vector<EgoBehavior> last_active_actions_;
            uint64_t step_counter_ = 0;

            std::vector<double> remapAndShiftWarmStart(
                const std::vector<EgoBehavior>& target_actions,
                int target_horizon,
                const std::vector<double>& prev_gamma,
                const std::vector<EgoBehavior>& prev_actions
            ) const;

            EgoBehavior selectSafeFallbackBehavior(
                const std::vector<EgoBehavior>& active_actions
            ) const;
    };

} // namespace MPC_POMDP::decision

#endif
