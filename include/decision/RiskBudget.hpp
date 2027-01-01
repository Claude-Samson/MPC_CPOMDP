#ifndef MPC_POMDP_DECISION_RISK_BUDGET_HEADER_FILE
#define MPC_POMDP_DECISION_RISK_BUDGET_HEADER_FILE

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace MPC_POMDP::decision {

    /**
     * @brief Strategy for allocating total horizon risk budget epsilon_total across K key agents
     * such that sum_{i=1}^K epsilon_i = epsilon_total (Boole Union Bound).
     */
    enum class RiskAllocationStrategy {
        Uniform,             ///< epsilon_i = epsilon_total / K
        CriticalityWeighted, ///< Weighted by normalized KeyAgentSelector criticality score
        SeverityWeighted     ///< Weighted by conflict severity / exposure (higher exposure gets bounded share)
    };

    inline const char* toString(const RiskAllocationStrategy strategy) {
        switch (strategy) {
            case RiskAllocationStrategy::Uniform:             return "Uniform";
            case RiskAllocationStrategy::CriticalityWeighted: return "CriticalityWeighted";
            case RiskAllocationStrategy::SeverityWeighted:    return "SeverityWeighted";
        }
        return "UnknownRiskAllocationStrategy";
    }

    /**
     * @brief Per-agent cumulative risk accounting over the entire planning horizon t = 1..H.
     */
    struct AgentRiskStatus {
        int64_t agent_id = -1;
        double allocated_budget = 0.0;        ///< Allocated reference budget epsilon_i
        double cumulative_risk = 0.0;         ///< Exact first-hitting P(C_i) over t = 1..H
        std::vector<double> step_first_hit_risks; ///< First-hitting probability mass added at step t = 1..H
        bool within_individual_budget = true; ///< cumulative_risk <= allocated_budget + tol
    };

    /**
     * @brief Complete multi-agent horizon risk verification report.
     *
     * Explicitly separates the conservative Boole Union Bound sum_i P(C_i)
     * (enforced as the hard C-POMDP chance constraint without assuming independence)
     * from the independent-event union 1 - prod_i (1 - P(C_i)) (diagnostic only).
     */
    struct RiskBudgetReport {
        double epsilon_total = 0.05;
        double allocated_budget_sum = 0.0;
        double union_bound_risk = 0.0;        ///< sum_{i=1}^K P(C_i) (exact upper bound on P(U_i C_i))
        double independent_union_risk = 0.0;  ///< 1 - prod_{i=1}^K (1 - P(C_i)) (diagnostic reference)
        double constraint_residual = 0.0;     ///< union_bound_risk - epsilon_total (<= 0 feasible)
        bool union_bound_satisfied = true;
        bool all_individual_budgets_satisfied = true;
        std::vector<AgentRiskStatus> per_agent;
    };

    /**
     * @brief Allocates per-agent risk budgets summing strictly to epsilon_total.
     */
    class RiskBudgetAllocator {
        public:
            static std::vector<double> allocate(
                double epsilon_total,
                size_t num_agents,
                RiskAllocationStrategy strategy = RiskAllocationStrategy::Uniform,
                const std::vector<double>& weights = {}
            ) {
                if (num_agents == 0) {
                    return {};
                }
                const double eps = (std::isfinite(epsilon_total) && epsilon_total > 0.0) ? epsilon_total : 0.0;
                std::vector<double> budgets(num_agents, eps / static_cast<double>(num_agents));

                if (strategy == RiskAllocationStrategy::Uniform || weights.size() != num_agents) {
                    return budgets;
                }

                // Floor each weight to preserve positive allocation for every tracked key agent
                double sum_w = 0.0;
                std::vector<double> eff_w(num_agents, 0.0);
                for (size_t i = 0; i < num_agents; ++i) {
                    const double raw = (std::isfinite(weights[i]) && weights[i] > 0.0) ? weights[i] : 0.0;
                    eff_w[i] = 0.1 + raw;
                    sum_w += eff_w[i];
                }
                if (sum_w <= 0.0 || !std::isfinite(sum_w)) {
                    return budgets;
                }

                for (size_t i = 0; i < num_agents; ++i) {
                    budgets[i] = eps * (eff_w[i] / sum_w);
                }
                return budgets;
            }
    };

} // namespace MPC_POMDP::decision

#endif
