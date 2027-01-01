#ifndef MPC_POMDP_SOLVER_TYPES_HEADER_FILE
#define MPC_POMDP_SOLVER_TYPES_HEADER_FILE

#include <limits>
#include <string>
#include <vector>

namespace MPC_POMDP {

    /**
     * @brief Explicit optimization direction for the model's reward/cost matrix R(s, a).
     *
     * Historical POMDP files in input/ (overtake.POMDP, CDC19_*.POMDP, Force_merge*.POMDP)
     * store cost-to-minimize values in R(s, a) despite their "values: rewards" header.
     * MinimizeCost is therefore the default for backward compatibility, while MaximizeReward
     * explicitly maximizes expected discounted reward.
     */
    enum class ObjectiveSense {
        MinimizeCost,
        MaximizeReward
    };

    /**
     * @brief Explicit termination/health status for a single MPC optimization step.
     */
    enum class SolverStatus {
        Success,               ///< Converged and satisfies all constraints within tolerance
        FeasibleNotConverged,  ///< Stopped early (e.g. acceptable level / max iter / roundoff) but feasible & finite
        Infeasible,            ///< Infeasible problem or returned iterate violates constraints
        Timeout,               ///< Wall-clock / CPU time budget exceeded
        NumericalError,        ///< Non-finite values (NaN / Inf) encountered
        InvalidInput,          ///< Invalid belief, horizon, epsilon, or model dimensions
        Failed                 ///< Other solver failure or exception
    };

    /**
     * @brief Structured output for one C-POMDP MPC optimization call.
     */
    struct SolveResult {
        SolverStatus status = SolverStatus::Failed;
        int raw_status = 0;
        std::string message;
        std::vector<double> gamma; ///< Length H * A when feasible/valid; empty on hard failure
        double objective_value = std::numeric_limits<double>::quiet_NaN(); ///< True model objective sum_t beta^t b_t^T R gamma_t
        double violation_probability = std::numeric_limits<double>::quiet_NaN(); ///< Cumulative first-hitting violation prob over t=1..H
        double max_simplex_residual = std::numeric_limits<double>::quiet_NaN(); ///< max_t |sum_a gamma_{t,a} - 1|
        double max_bound_violation = std::numeric_limits<double>::quiet_NaN(); ///< max_{t,a} max(0, -gamma_{t,a}, gamma_{t,a} - 1)
        bool feasible = false;
        bool converged = false;
        int iterations = 0;
        int objective_evals = 0;
        int starts_evaluated = 1;
        double solve_time_sec = 0.0;

        bool isUsable() const {
            return (status == SolverStatus::Success || status == SolverStatus::FeasibleNotConverged) &&
                   feasible && !gamma.empty();
        }
    };

    /**
     * @brief Shifts a horizon policy left by 1 step for rolling-horizon warm start.
     *
     * Maps step t <- prev[t+1] for t = 0 .. horizon-2, and fills step horizon-1
     * either by repeating prev[horizon-1] (repeat_last == true) or with uniform 1/A.
     * Returns an empty vector if prev_gamma does not match horizon * A or contains non-finite values.
     */
    inline std::vector<double> shiftPolicyForWarmStart(
        const std::vector<double>& prev_gamma,
        const int horizon,
        const size_t A,
        const bool repeat_last = true
    ) {
        if (horizon < 1 || A == 0 || prev_gamma.size() != static_cast<size_t>(horizon) * A) {
            return {};
        }
        std::vector<double> shifted(static_cast<size_t>(horizon) * A, 0.0);
        for (int t = 0; t < horizon - 1; ++t) {
            double row_sum = 0.0;
            for (size_t a = 0; a < A; ++a) {
                const double v = prev_gamma[static_cast<size_t>(t + 1) * A + a];
                if (!(v >= 0.0) || v > 1.0 + 1e-6) {
                    return {};
                }
                const double clamped = (v < 0.0) ? 0.0 : (v > 1.0 ? 1.0 : v);
                shifted[static_cast<size_t>(t) * A + a] = clamped;
                row_sum += clamped;
            }
            if (row_sum <= 0.0) return {};
            for (size_t a = 0; a < A; ++a) {
                shifted[static_cast<size_t>(t) * A + a] /= row_sum;
            }
        }

        const size_t last_off = static_cast<size_t>(horizon - 1) * A;
        if (repeat_last) {
            double row_sum = 0.0;
            for (size_t a = 0; a < A; ++a) {
                const double v = prev_gamma[last_off + a];
                if (!(v >= 0.0) || v > 1.0 + 1e-6) {
                    return {};
                }
                const double clamped = (v < 0.0) ? 0.0 : (v > 1.0 ? 1.0 : v);
                shifted[last_off + a] = clamped;
                row_sum += clamped;
            }
            if (row_sum <= 0.0) return {};
            for (size_t a = 0; a < A; ++a) {
                shifted[last_off + a] /= row_sum;
            }
        } else {
            const double u = 1.0 / static_cast<double>(A);
            for (size_t a = 0; a < A; ++a) {
                shifted[last_off + a] = u;
            }
        }
        return shifted;
    }

    inline const char* toString(const ObjectiveSense sense) {
        switch (sense) {
            case ObjectiveSense::MinimizeCost:   return "MinimizeCost";
            case ObjectiveSense::MaximizeReward: return "MaximizeReward";
        }
        return "UnknownObjectiveSense";
    }

    inline const char* toString(const SolverStatus status) {
        switch (status) {
            case SolverStatus::Success:              return "Success";
            case SolverStatus::FeasibleNotConverged: return "FeasibleNotConverged";
            case SolverStatus::Infeasible:           return "Infeasible";
            case SolverStatus::Timeout:              return "Timeout";
            case SolverStatus::NumericalError:       return "NumericalError";
            case SolverStatus::InvalidInput:         return "InvalidInput";
            case SolverStatus::Failed:               return "Failed";
        }
        return "UnknownSolverStatus";
    }

} // namespace MPC_POMDP

#endif
