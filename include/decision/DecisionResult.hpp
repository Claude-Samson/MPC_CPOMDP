#ifndef MPC_POMDP_DECISION_RESULT_HEADER_FILE
#define MPC_POMDP_DECISION_RESULT_HEADER_FILE

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "decision/BehaviorAction.hpp"
#include "decision/RiskBudget.hpp"
#include "interaction/AgentSelection.hpp"
#include "interaction/InteractionFactor.hpp"
#include "interaction/ResponseModel.hpp"

namespace MPC_POMDP::decision {

    /**
     * @brief Nonlinear optimization backend for Multi-Agent C-POMDP solving.
     */
    enum class SolverBackend {
        NLOPT, ///< NLOPT LD_SLSQP
        IPOPT  ///< COIN-OR IPOPT interior-point solver
    };

    inline const char* toString(const SolverBackend backend) {
        switch (backend) {
            case SolverBackend::NLOPT: return "NLOPT";
            case SolverBackend::IPOPT: return "IPOPT";
        }
        return "UnknownSolverBackend";
    }

    /**
     * @brief Explicit policy-to-behavior extraction semantics from gamma_0(a).
     * Never treats action probabilities directly as continuous vehicle control commands.
     */
    enum class ActionExtractionMode {
        DeterministicArgmax,   ///< Argmax over active actions with safest deterministic tie-break
        RiskSafeDeterministic, ///< Selects lowest-cost single action whose deterministic t=0 execution satisfies epsilon_total
        StochasticSeededSample ///< Deterministic seeded sampling from gamma_0(a)
    };

    inline const char* toString(const ActionExtractionMode mode) {
        switch (mode) {
            case ActionExtractionMode::DeterministicArgmax:   return "DeterministicArgmax";
            case ActionExtractionMode::RiskSafeDeterministic: return "RiskSafeDeterministic";
            case ActionExtractionMode::StochasticSeededSample:return "StochasticSeededSample";
        }
        return "UnknownActionExtractionMode";
    }

    /**
     * @brief Explicit failure/fallback classification (no silent failure or threshold relaxation).
     */
    enum class FallbackReason {
        None,
        InvalidScene,
        NoActiveActions,
        SolverFailed,
        SolverTimeout,
        ConstraintInfeasible,
        NumericalError,
        RiskVerificationFailed
    };

    inline const char* toString(const FallbackReason reason) {
        switch (reason) {
            case FallbackReason::None:                   return "None";
            case FallbackReason::InvalidScene:           return "InvalidScene";
            case FallbackReason::NoActiveActions:        return "NoActiveActions";
            case FallbackReason::SolverFailed:           return "SolverFailed";
            case FallbackReason::SolverTimeout:          return "SolverTimeout";
            case FallbackReason::ConstraintInfeasible:   return "ConstraintInfeasible";
            case FallbackReason::NumericalError:         return "NumericalError";
            case FallbackReason::RiskVerificationFailed: return "RiskVerificationFailed";
        }
        return "UnknownFallbackReason";
    }

    /**
     * @brief Multi-objective cost weights (all unified as MinimizeCost internally).
     * J = w_progress * J_progress + w_rule * J_rule + w_comfort * J_comfort
     *   + w_interaction * J_interaction + w_uncertainty * J_uncertainty
     */
    struct DecisionCostWeights {
        double w_progress = 1.0;
        double w_rule = 1.2;
        double w_comfort = 0.6;
        double w_interaction = 1.5;
        double w_uncertainty = 0.8;
    };

    /**
     * @brief Scenario-level action mask specifying which EgoBehavior actions are admissible.
     * Inapplicable actions are excluded from the C-POMDP optimization variables completely.
     */
    struct ActionMask {
        std::array<bool, kNumEgoBehaviors> allowed = {
            true,  // Keep
            true,  // Follow
            true,  // Yield
            true,  // Proceed
            false, // Merge (enabled when merge corridor / adjacent lane applies)
            false, // Overtake (enabled when passing corridor applies)
            true   // Abort (always admissible safe fallback)
        };

        bool isAllowed(const EgoBehavior behavior) const {
            const size_t idx = static_cast<size_t>(behavior);
            return idx < kNumEgoBehaviors && allowed[idx];
        }

        void setAllowed(const EgoBehavior behavior, const bool value) {
            const size_t idx = static_cast<size_t>(behavior);
            if (idx < kNumEgoBehaviors) {
                allowed[idx] = value;
            }
        }

        std::vector<EgoBehavior> activeActions() const {
            std::vector<EgoBehavior> out;
            out.reserve(kNumEgoBehaviors);
            for (size_t i = 0; i < kNumEgoBehaviors; ++i) {
                if (allowed[i]) {
                    out.push_back(static_cast<EgoBehavior>(i));
                }
            }
            return out;
        }
    };

    /**
     * @brief Configuration for Multi-Agent C-POMDP Decision MPC (M4).
     */
    struct MultiAgentDecisionConfig {
        int horizon = 3;                      ///< Prediction steps H >= 1
        double step_dt_s = 0.5;               ///< Decision step duration [s]
        double discount = 0.95;               ///< Discount factor beta in (0, 1]
        double epsilon_total = 0.05;          ///< Total horizon cumulative union-bound risk budget
        double feasibility_tol = 1e-5;        ///< Constraint verification tolerance

        SolverBackend solver_backend = SolverBackend::NLOPT;
        bool enable_warm_start = true;
        bool enable_multi_start = true;
        int multi_start_count = 4;
        int max_solver_evals = 2000;
        double max_solve_time_sec = 0.05;     ///< Real-time solver budget [s] (0 = unlimited)

        ActionExtractionMode extraction_mode = ActionExtractionMode::RiskSafeDeterministic;
        uint64_t stochastic_seed = 42;

        RiskAllocationStrategy risk_strategy = RiskAllocationStrategy::CriticalityWeighted;
        bool enforce_per_agent_budget = false; ///< If true, also checks each agent's individual epsilon_i

        bool auto_mask_actions = true;        ///< Automatically mask inapplicable behaviors from scene geometry
        bool allow_merge_maneuver = false;    ///< Scene permission for Merge
        bool allow_overtake_maneuver = false; ///< Scene permission for Overtake
        ActionMask manual_action_mask{};      ///< Used directly when auto_mask_actions == false

        DecisionCostWeights cost_weights{};

        // Sub-module configurations (M1-M3)
        interaction::AgentSelectionConfig selection_config{};
        interaction::ResponseModelConfig response_config{};
        interaction::FactorizedBeliefConfig factor_config{};
    };

    /**
     * @brief Complete, auditable output of one Multi-Agent C-POMDP MPC decision cycle.
     *
     * Plain C++17 ABI (no Eigen / NLOPT / IPOPT types exposed).
     */
    struct DecisionResult {
        double timestamp = 0.0;
        EgoBehavior behavior = EgoBehavior::Abort;

        // Objective and risk metrics (MinimizeCost semantics)
        double expected_cost = 0.0;
        double policy_expected_risk = 0.0;    ///< Union-bound cumulative risk of optimal policy gamma_{0:H-1}
        double extracted_action_risk = 0.0;   ///< Union-bound risk when executing extracted t=0 behavior deterministically

        // Solver & constraint status
        SolverBackend backend = SolverBackend::NLOPT;
        bool feasible = false;
        bool solver_converged = false;
        bool used_warm_start = false;
        bool fallback_triggered = false;
        FallbackReason fallback_reason = FallbackReason::None;
        std::string solver_status_label;
        std::string message;

        // Timing & solver diagnostics
        double total_cycle_time_ms = 0.0;
        double solve_time_ms = 0.0;
        int solver_iterations = 0;
        int solver_evals = 0;
        double max_simplex_residual = 0.0;
        double max_bound_violation = 0.0;

        // Active action set and full horizon policy gamma_t(a) in row-major [H x A_active]
        std::vector<EgoBehavior> active_actions;
        std::vector<double> gamma_policy;
        std::array<double, kNumEgoBehaviors> step0_action_probs{}; ///< Mapped onto full 7-behavior space (masked = 0)

        // Multi-agent belief, risk budget, and factor graph snapshots
        RiskBudgetReport risk_report;
        interaction::FactorizedInferenceStats belief_stats;
        std::vector<interaction::AgentIntentBelief> agent_beliefs;
        std::vector<int64_t> selected_agent_ids;
    };

} // namespace MPC_POMDP::decision

#endif
