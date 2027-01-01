#ifndef MPC_POMDP_UTILS_HEADER_FILE
#define MPC_POMDP_UTILS_HEADER_FILE

#include <cmath>
#include <stdexcept>
#include <type_traits>

#include "DefTypes.hpp"
#include "Model.hpp"

namespace MPC_POMDP {

    /**
     * @brief Explicit outcome for Bayesian belief update.
     */
    enum class BeliefUpdateStatus {
        Success,        ///< Valid normalized belief produced
        NullOutput,     ///< Output pointer was null
        InvalidInput,   ///< Dimension mismatch, out-of-range action/obs, or negative/non-finite input belief
        ZeroLikelihood  ///< Observation likelihood P(o | b, a) == 0 (or non-finite/underflowed)
    };

    /**
     * @brief Creates a new unnormalized belief reflecting changes after an action
     * and observation for a particular Model.
     *
     * Aliasing-safe (bRet may alias &b).
     */
    template<typename M, typename B>
    void updateBeliefUnnormalized(const M & model, const B & b,
        const size_t a, const size_t o, B * bRet) {

        if (!bRet) return;

        B tmp = model.getObservationFunction(a).col(o).cwiseProduct(
            (b.transpose() * model.getTransitionFunction(a)).transpose()
        );
        *bRet = std::move(tmp);
    }

    /**
     * @brief Creates a new unnormalized belief reflecting changes after an action
     * and observation for a particular Model.
     */
    template<typename M, typename B>
    B updateBeliefUnnormalized(const M & model, const B & b,
        const size_t a, const size_t o) {
        B br(model.getS());
        updateBeliefUnnormalized(model, b, a, o, &br);
        return br;
    }

    /**
     * @brief Safe Bayesian belief update with explicit status reporting.
     *
     * Guarantees:
     * - Never divides by zero or writes NaN/Inf into *bRet.
     * - On failure, *bRet is left unmodified.
     * - Aliasing-safe (bRet may point to b).
     * - On success, *bRet is finite, non-negative, and sums to 1.
     */
    template<typename M, typename B>
    BeliefUpdateStatus tryUpdateBelief(const M & model, const B & b, const size_t a,
        const size_t o, B * bRet) {
        if (!bRet) return BeliefUpdateStatus::NullOutput;

        const size_t S = model.getS();
        if (S == 0 || static_cast<size_t>(b.size()) != S || a >= model.getA() || o >= model.getO()) {
            return BeliefUpdateStatus::InvalidInput;
        }

        // Validate input belief finiteness and non-negativity.
        if constexpr (std::is_same_v<B, Belief>) {
            for (Eigen::Index i = 0; i < b.size(); ++i) {
                const double v = b(i);
                if (!std::isfinite(v) || v < 0.0) {
                    return BeliefUpdateStatus::InvalidInput;
                }
            }
        } else {
            for (typename B::InnerIterator it(b); it; ++it) {
                const double v = it.value();
                if (!std::isfinite(v) || v < 0.0) {
                    return BeliefUpdateStatus::InvalidInput;
                }
            }
        }

        B tmp(static_cast<Eigen::Index>(S));
        updateBeliefUnnormalized(model, b, a, o, &tmp);

        double norm = 0.0;
        if constexpr (std::is_same_v<B, Belief>) {
            for (Eigen::Index i = 0; i < tmp.size(); ++i) {
                double v = tmp(i);
                if (!std::isfinite(v)) return BeliefUpdateStatus::ZeroLikelihood;
                if (v < 0.0) {
                    if (v < -1e-12) return BeliefUpdateStatus::InvalidInput;
                    v = 0.0;
                    tmp(i) = 0.0;
                }
                norm += v;
            }
        } else {
            for (typename B::InnerIterator it(tmp); it; ++it) {
                const double v = it.value();
                if (!std::isfinite(v)) return BeliefUpdateStatus::ZeroLikelihood;
                if (v < 0.0) {
                    if (v < -1e-12) return BeliefUpdateStatus::InvalidInput;
                } else {
                    norm += v;
                }
            }
        }

        if (!std::isfinite(norm) || norm <= 0.0) {
            return BeliefUpdateStatus::ZeroLikelihood;
        }

        tmp /= norm;
        if constexpr (std::is_same_v<B, SparseBelief>) {
            tmp.prune(0.0, 0.0);
        }

        *bRet = std::move(tmp);
        return BeliefUpdateStatus::Success;
    }

    /**
     * @brief Updates and normalizes belief, throwing on invalid input or zero-likelihood
     * observation instead of silently producing NaN.
     */
    template<typename M, typename B>
    void updateBelief(const M & model, const B & b, const size_t a,
        const size_t o, B * bRet) {
        if (!bRet) return;

        const BeliefUpdateStatus status = tryUpdateBelief(model, b, a, o, bRet);
        if (status == BeliefUpdateStatus::InvalidInput) {
            throw std::invalid_argument("updateBelief received invalid belief, action, or observation");
        }
        if (status == BeliefUpdateStatus::ZeroLikelihood) {
            throw std::runtime_error("updateBelief encountered zero-likelihood observation (normalization sum <= 0)");
        }
    }

    /**
     * @brief Returns updated normalized belief, throwing on invalid input or zero-likelihood.
     */
    template<typename M, typename B>
    B updateBelief(const M & model, const B & b, const size_t a,
        const size_t o) {
        B br(model.getS());
        updateBelief(model, b, a, o, &br);
        return br;
    }

}

#endif
