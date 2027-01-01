#ifndef MPC_POMDP_INTERACTION_INTENT_BELIEF_HEADER_FILE
#define MPC_POMDP_INTERACTION_INTENT_BELIEF_HEADER_FILE

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace MPC_POMDP::interaction {

    /**
     * @brief Discrete hidden maneuver intent modes for interactive traffic participants.
     */
    enum class ManeuverMode : size_t {
        KeepLane   = 0,
        Yield      = 1,
        Accelerate = 2,
        Brake      = 3,
        Merge      = 4,
        Turn       = 5,
        Count      = 6
    };

    constexpr size_t kNumManeuverModes = static_cast<size_t>(ManeuverMode::Count);

    inline const char* toString(const ManeuverMode mode) {
        switch (mode) {
            case ManeuverMode::KeepLane:   return "KeepLane";
            case ManeuverMode::Yield:      return "Yield";
            case ManeuverMode::Accelerate: return "Accelerate";
            case ManeuverMode::Brake:      return "Brake";
            case ManeuverMode::Merge:      return "Merge";
            case ManeuverMode::Turn:       return "Turn";
            case ManeuverMode::Count:      return "Count";
        }
        return "UnknownManeuverMode";
    }

    /**
     * @brief Explicit status of the latest Bayesian belief update step.
     */
    enum class BeliefUpdateOutcome {
        Initialized,                  ///< First frame: prior initialized (and updated if valid)
        Updated,                      ///< Standard full-confidence Bayesian update
        LowConfidenceTempered,        ///< Fresh observation tempered by low confidence
        MissingObservationPriorOnly,  ///< Agent absent or missing kinematics: prediction-only step
        StaleObservationPriorOnly,    ///< Observation older than threshold: prediction-only step
        ZeroLikelihoodFallbackPrior,  ///< Numerical outlier / zero likelihood: fell back to predicted prior
        ExpiredInvalid,               ///< Missing/stale beyond max duration: belief marked invalid
        InvalidInputRejected          ///< Invalid/corrupted input rejected without corrupting belief
    };

    inline const char* toString(const BeliefUpdateOutcome outcome) {
        switch (outcome) {
            case BeliefUpdateOutcome::Initialized:                 return "Initialized";
            case BeliefUpdateOutcome::Updated:                     return "Updated";
            case BeliefUpdateOutcome::LowConfidenceTempered:       return "LowConfidenceTempered";
            case BeliefUpdateOutcome::MissingObservationPriorOnly: return "MissingObservationPriorOnly";
            case BeliefUpdateOutcome::StaleObservationPriorOnly:   return "StaleObservationPriorOnly";
            case BeliefUpdateOutcome::ZeroLikelihoodFallbackPrior: return "ZeroLikelihoodFallbackPrior";
            case BeliefUpdateOutcome::ExpiredInvalid:              return "ExpiredInvalid";
            case BeliefUpdateOutcome::InvalidInputRejected:        return "InvalidInputRejected";
        }
        return "UnknownBeliefUpdateOutcome";
    }

    /**
     * @brief Validated discrete probability distribution over ManeuverMode for one agent.
     *
     * Plain C++17 ABI (no Eigen types exposed).
     */
    struct AgentIntentBelief {
        int64_t agent_id = -1;
        std::vector<double> mode_probabilities = std::vector<double>(kNumManeuverModes, 1.0 / static_cast<double>(kNumManeuverModes));
        double timestamp = 0.0;
        bool valid = false;
        BeliefUpdateOutcome last_outcome = BeliefUpdateOutcome::Initialized;
        double last_likelihood_sum = 1.0;
        double time_since_last_valid_obs_s = 0.0;
        ManeuverMode stabilized_mode = ManeuverMode::KeepLane;
        int mode_switch_count = 0;

        double probability(const ManeuverMode mode) const {
            const size_t idx = static_cast<size_t>(mode);
            if (idx >= mode_probabilities.size()) return 0.0;
            return mode_probabilities[idx];
        }

        ManeuverMode mapMode() const {
            size_t best_idx = 0;
            double best_p = -1.0;
            for (size_t i = 0; i < std::min(mode_probabilities.size(), kNumManeuverModes); ++i) {
                if (mode_probabilities[i] > best_p) {
                    best_p = mode_probabilities[i];
                    best_idx = i;
                }
            }
            return static_cast<ManeuverMode>(best_idx);
        }

        double entropy() const {
            double h = 0.0;
            for (const double p : mode_probabilities) {
                if (p > 1e-15) {
                    h -= p * std::log(p);
                }
            }
            return h;
        }

        bool isValidProbabilityVector(const double tol = 1e-6) const {
            if (mode_probabilities.size() != kNumManeuverModes) return false;
            double sum = 0.0;
            for (const double p : mode_probabilities) {
                if (!std::isfinite(p) || p < -tol || p > 1.0 + tol) return false;
                sum += p;
            }
            return std::isfinite(sum) && std::fabs(sum - 1.0) <= tol;
        }
    };

    /**
     * @brief Normalizes a non-negative finite probability vector in place.
     * Returns false without modifying vec if size mismatch, negative/non-finite entry, or sum <= 0.
     */
    inline bool normalizeProbabilityVector(std::vector<double>& vec) {
        if (vec.size() != kNumManeuverModes) return false;
        double sum = 0.0;
        for (const double v : vec) {
            if (!std::isfinite(v) || v < 0.0) return false;
            sum += v;
        }
        if (!std::isfinite(sum) || sum <= 0.0) return false;
        for (double& v : vec) {
            v /= sum;
        }
        return true;
    }

    /**
     * @brief Negative log-likelihood (NLL) of ground-truth maneuver mode under a belief.
     */
    inline double computeIntentNLL(const AgentIntentBelief& belief, const ManeuverMode truth, const double eps = 1e-12) {
        const double p = std::max(eps, belief.probability(truth));
        return -std::log(p);
    }

    /**
     * @brief Multi-class Brier score sum_z (b(z) - 1[z == truth])^2 in [0, 2].
     */
    inline double computeIntentBrierScore(const AgentIntentBelief& belief, const ManeuverMode truth) {
        double score = 0.0;
        const size_t t_idx = static_cast<size_t>(truth);
        for (size_t i = 0; i < kNumManeuverModes; ++i) {
            const double target = (i == t_idx) ? 1.0 : 0.0;
            const double diff = belief.probability(static_cast<ManeuverMode>(i)) - target;
            score += diff * diff;
        }
        return score;
    }

} // namespace MPC_POMDP::interaction

#endif
