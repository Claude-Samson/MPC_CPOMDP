#ifndef MPC_POMDP_CPOMDP_OBJECTIVE_HEADER_FILE
#define MPC_POMDP_CPOMDP_OBJECTIVE_HEADER_FILE

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <type_traits>
#include <vector>

#include "DefTypes.hpp"
#include "SolverTypes.hpp"

namespace MPC_POMDP {

    /**
     * @brief Converts dense or sparse belief into a dense Belief vector for exact
     * linear-algebra propagation without lossy pruning.
     */
    template <typename B>
    inline Belief toDenseBelief(const B& b) {
        if constexpr (std::is_same_v<B, Belief>) {
            return b;
        } else {
            return Belief(b);
        }
    }

    /**
     * @brief Validates that a belief vector has size expected_S, all finite non-negative
     * entries, and sums to 1 within tol.
     */
    template <typename B>
    inline bool isValidBelief(const B& b, const size_t expected_S, const double tol = 1e-5) {
        if (expected_S == 0 || static_cast<size_t>(b.size()) != expected_S) {
            return false;
        }
        double sum = 0.0;
        if constexpr (std::is_same_v<B, Belief>) {
            for (Eigen::Index i = 0; i < b.size(); ++i) {
                const double v = b(i);
                if (!std::isfinite(v) || v < -tol) {
                    return false;
                }
                sum += v;
            }
        } else {
            for (typename B::InnerIterator it(b); it; ++it) {
                const double v = it.value();
                if (!std::isfinite(v) || v < -tol) {
                    return false;
                }
                sum += v;
            }
        }
        return std::isfinite(sum) && std::fabs(sum - 1.0) <= tol;
    }

    /**
     * @brief Checks whether all entries in gamma are finite.
     */
    inline bool isFiniteArray(const double* data, const size_t n) {
        if (!data) return false;
        for (size_t i = 0; i < n; ++i) {
            if (!std::isfinite(data[i])) return false;
        }
        return true;
    }

    /**
     * @brief Computes simplex normalization residual and [0, 1] box bound violation.
     */
    inline void computePolicyResiduals(
        const double* gamma,
        const int horizon,
        const size_t A,
        double& max_simplex_residual,
        double& max_bound_violation
    ) {
        max_simplex_residual = 0.0;
        max_bound_violation = 0.0;
        for (int t = 0; t < horizon; ++t) {
            double row_sum = 0.0;
            for (size_t a = 0; a < A; ++a) {
                const double v = gamma[static_cast<size_t>(t) * A + a];
                row_sum += v;
                if (v < 0.0) {
                    max_bound_violation = std::max(max_bound_violation, -v);
                } else if (v > 1.0) {
                    max_bound_violation = std::max(max_bound_violation, v - 1.0);
                }
            }
            max_simplex_residual = std::max(max_simplex_residual, std::fabs(row_sum - 1.0));
        }
    }

    /**
     * @brief Returns +1.0 for MinimizeCost and -1.0 for MaximizeReward so minimizers
     * minimize senseSign(sense) * J(gamma).
     */
    inline double objectiveMinimizationSign(const ObjectiveSense sense) {
        return (sense == ObjectiveSense::MaximizeReward) ? -1.0 : 1.0;
    }

    /**
     * @brief Evaluates the exact finite-horizon expected discounted objective
     *
     *   J(gamma) = sum_{t=0}^{H-1} beta^t * b_t^T * R * gamma_t
     *
     * where b_0 = b_init and b_{t+1} = sum_a gamma_{t,a} T_a^T b_t.
     *
     * When grad_out is non-null, computes the exact analytical gradient dJ / d(gamma)
     * in a single reverse-mode adjoint pass.
     *
     * Note: J(gamma) is returned in the model's native sign (not negated for MaximizeReward).
     */
    template <typename M>
    inline bool evaluateObjectiveAndGrad(
        const M& model,
        const Belief& b_init,
        const int horizon,
        const double* gamma,
        double& obj_out,
        double* grad_out
    ) {
        const size_t S = model.getS();
        const size_t A = model.getA();
        if (horizon < 1 || S == 0 || A == 0 || static_cast<size_t>(b_init.size()) != S || !gamma) {
            return false;
        }
        const size_t n = static_cast<size_t>(horizon) * A;
        if (!isFiniteArray(gamma, n)) {
            return false;
        }

        const double discount = model.getDiscount();
        std::vector<double> discount_pow(static_cast<size_t>(horizon), 1.0);
        for (int t = 1; t < horizon; ++t) {
            discount_pow[static_cast<size_t>(t)] = discount_pow[static_cast<size_t>(t - 1)] * discount;
        }

        // Forward pass storing b_t for t = 0 .. H-1.
        std::vector<Belief> beliefs(static_cast<size_t>(horizon));
        beliefs[0] = b_init;

        const auto& R = model.getRewardFunction();
        double total_obj = 0.0;

        for (int t = 0; t < horizon; ++t) {
            const Vector g = Eigen::Map<const Vector>(gamma + static_cast<size_t>(t) * A, static_cast<Eigen::Index>(A));
            const Vector r_t = R.transpose() * beliefs[static_cast<size_t>(t)];
            total_obj += discount_pow[static_cast<size_t>(t)] * r_t.dot(g);

            if (t + 1 < horizon) {
                Belief next_b = Belief::Zero(static_cast<Eigen::Index>(S));
                for (size_t a = 0; a < A; ++a) {
                    const double ga = g(static_cast<Eigen::Index>(a));
                    if (ga != 0.0) {
                        next_b.noalias() += ga * (model.getTransitionFunction(a).transpose() * beliefs[static_cast<size_t>(t)]);
                    }
                }
                beliefs[static_cast<size_t>(t + 1)] = std::move(next_b);
            }
        }

        if (!std::isfinite(total_obj)) {
            return false;
        }
        obj_out = total_obj;

        if (grad_out != nullptr) {
            // Reverse-mode adjoint pass: lambda_t = dJ / db_t.
            Vector lambda_next = Vector::Zero(static_cast<Eigen::Index>(S));
            for (int t = horizon - 1; t >= 0; --t) {
                const double beta_t = discount_pow[static_cast<size_t>(t)];
                const Belief& bt = beliefs[static_cast<size_t>(t)];
                const Vector r_t = R.transpose() * bt;
                const Vector g = Eigen::Map<const Vector>(gamma + static_cast<size_t>(t) * A, static_cast<Eigen::Index>(A));

                if (t == horizon - 1) {
                    for (size_t a = 0; a < A; ++a) {
                        grad_out[static_cast<size_t>(t) * A + a] = beta_t * r_t(static_cast<Eigen::Index>(a));
                    }
                    lambda_next = beta_t * (R * g);
                } else {
                    Vector lambda_curr = beta_t * (R * g);
                    for (size_t a = 0; a < A; ++a) {
                        const Vector Ta_lambda = model.getTransitionFunction(a) * lambda_next;
                        grad_out[static_cast<size_t>(t) * A + a] =
                            beta_t * r_t(static_cast<Eigen::Index>(a)) + bt.dot(Ta_lambda);
                        const double ga = g(static_cast<Eigen::Index>(a));
                        if (ga != 0.0) {
                            lambda_curr.noalias() += ga * Ta_lambda;
                        }
                    }
                    lambda_next = std::move(lambda_curr);
                }
            }
            if (!isFiniteArray(grad_out, n)) {
                return false;
            }
        }

        return true;
    }

    /**
     * @brief Evaluates the exact cumulative first-hitting violation probability over
     * predicted steps t = 1 .. H:
     *
     *   V(gamma) = P(exists t in {1..H} : s_t in V)
     *
     * computed via exact sub-distribution propagation where violation states are
     * unconditionally accumulated and zeroed after each step (no 1e-6 truncation).
     * Initial belief mass at t=0 is NOT counted as a predicted violation (matches
     * the original C-POMDP MPC formulation).
     *
     * When grad_out is non-null, computes the exact analytical gradient dV / d(gamma)
     * in a single reverse-mode adjoint pass.
     */
    template <typename M>
    inline bool evaluateViolationAndGrad(
        const M& model,
        const Belief& b_init,
        const int horizon,
        const double* gamma,
        double& vio_out,
        double* grad_out
    ) {
        const size_t S = model.getS();
        const size_t A = model.getA();
        if (horizon < 1 || S == 0 || A == 0 || static_cast<size_t>(b_init.size()) != S || !gamma) {
            return false;
        }
        const size_t n = static_cast<size_t>(horizon) * A;
        if (!isFiniteArray(gamma, n)) {
            return false;
        }

        // Forward pass storing surviving sub-distributions b_tilde_t for t = 0 .. H-1.
        std::vector<Belief> surviving(static_cast<size_t>(horizon));
        surviving[0] = b_init;

        double total_vio = 0.0;
        for (int t = 0; t < horizon; ++t) {
            const Vector g = Eigen::Map<const Vector>(gamma + static_cast<size_t>(t) * A, static_cast<Eigen::Index>(A));
            Belief next_u = Belief::Zero(static_cast<Eigen::Index>(S));
            for (size_t a = 0; a < A; ++a) {
                const double ga = g(static_cast<Eigen::Index>(a));
                if (ga != 0.0) {
                    next_u.noalias() += ga * (model.getTransitionFunction(a).transpose() * surviving[static_cast<size_t>(t)]);
                }
            }

            for (size_t s = 0; s < S; ++s) {
                if (model.isViolation(s)) {
                    total_vio += next_u(static_cast<Eigen::Index>(s));
                    next_u(static_cast<Eigen::Index>(s)) = 0.0;
                }
            }

            if (t + 1 < horizon) {
                surviving[static_cast<size_t>(t + 1)] = std::move(next_u);
            }
        }

        if (!std::isfinite(total_vio)) {
            return false;
        }
        vio_out = total_vio;

        if (grad_out != nullptr) {
            // Reverse-mode adjoint pass:
            // mu_{t+1}(s) = 1 if s in V, else future hitting prob from s at step t+1.
            Vector vio_mask = Vector::Zero(static_cast<Eigen::Index>(S));
            for (size_t s = 0; s < S; ++s) {
                if (model.isViolation(s)) {
                    vio_mask(static_cast<Eigen::Index>(s)) = 1.0;
                }
            }

            Vector mu_next = vio_mask; // mu_H = m
            for (int t = horizon - 1; t >= 0; --t) {
                const Belief& bt = surviving[static_cast<size_t>(t)];
                const Vector g = Eigen::Map<const Vector>(gamma + static_cast<size_t>(t) * A, static_cast<Eigen::Index>(A));

                Vector mu_tilde = Vector::Zero(static_cast<Eigen::Index>(S));
                for (size_t a = 0; a < A; ++a) {
                    const Vector Ta_mu = model.getTransitionFunction(a) * mu_next;
                    grad_out[static_cast<size_t>(t) * A + a] = bt.dot(Ta_mu);
                    if (t > 0) {
                        const double ga = g(static_cast<Eigen::Index>(a));
                        if (ga != 0.0) {
                            mu_tilde.noalias() += ga * Ta_mu;
                        }
                    }
                }

                if (t > 0) {
                    // mu_t(s) = 1 if s in V, else mu_tilde(s).
                    for (size_t s = 0; s < S; ++s) {
                        mu_tilde(static_cast<Eigen::Index>(s)) =
                            model.isViolation(s) ? 1.0 : mu_tilde(static_cast<Eigen::Index>(s));
                    }
                    mu_next = std::move(mu_tilde);
                }
            }

            if (!isFiniteArray(grad_out, n)) {
                return false;
            }
        }

        return true;
    }

    /**
     * @brief Returns the number of structurally nonzero entries in the lower-triangular
     * exact Lagrangian Hessian for general (horizon, A).
     *
     * Because both J(gamma) and V(gamma) are multilinear across time steps (linear in
     * each gamma_t when other steps are fixed), diagonal time-blocks (t1 == t2) are
     * identically zero, and off-diagonal lower-triangular blocks (t2 > t1) have
     * A * A * H * (H - 1) / 2 entries.
     */
    inline size_t exactHessianNNZ(const int horizon, const size_t A) {
        if (horizon <= 1 || A == 0) return 0;
        return A * A * static_cast<size_t>(horizon) * static_cast<size_t>(horizon - 1) / 2;
    }

    /**
     * @brief Fills the 0-based (C-style) lower-triangular sparsity pattern of the exact
     * Lagrangian Hessian for general (horizon, A).
     */
    template <typename IndexType>
    inline void fillExactHessianStructure(
        const int horizon,
        const size_t A,
        IndexType* iRow,
        IndexType* jCol
    ) {
        size_t idx = 0;
        for (int t1 = 0; t1 < horizon - 1; ++t1) {
            for (size_t a1 = 0; a1 < A; ++a1) {
                const IndexType col = static_cast<IndexType>(static_cast<size_t>(t1) * A + a1);
                for (int t2 = t1 + 1; t2 < horizon; ++t2) {
                    for (size_t a2 = 0; a2 < A; ++a2) {
                        const IndexType row = static_cast<IndexType>(static_cast<size_t>(t2) * A + a2);
                        iRow[idx] = row;
                        jCol[idx] = col;
                        ++idx;
                    }
                }
            }
        }
    }

    /**
     * @brief Evaluates exact lower-triangular Hessian values of the Lagrangian
     *
     *   L(gamma) = obj_factor * sense_sign * J(gamma) + vio_lambda * V(gamma)
     *
     * matching the ordering produced by fillExactHessianStructure().
     * Equality constraints sum_a gamma_{t,a} = 1 are linear and contribute 0 to the Hessian.
     */
    template <typename M>
    inline bool evaluateExactLagrangianHessian(
        const M& model,
        const Belief& b_init,
        const int horizon,
        const ObjectiveSense sense,
        const double* gamma,
        const double obj_factor,
        const double vio_lambda,
        double* values_out
    ) {
        const size_t S = model.getS();
        const size_t A = model.getA();
        if (horizon < 1 || S == 0 || A == 0 || static_cast<size_t>(b_init.size()) != S || !gamma) {
            return false;
        }
        const size_t nnz = exactHessianNNZ(horizon, A);
        if (nnz == 0) {
            return true;
        }
        if (!values_out || !isFiniteArray(gamma, static_cast<size_t>(horizon) * A)) {
            return false;
        }

        const double obj_weight = obj_factor * objectiveMinimizationSign(sense);
        const double discount = model.getDiscount();
        std::vector<double> discount_pow(static_cast<size_t>(horizon), 1.0);
        for (int t = 1; t < horizon; ++t) {
            discount_pow[static_cast<size_t>(t)] = discount_pow[static_cast<size_t>(t - 1)] * discount;
        }

        // 1. Forward trajectories b_t (objective) and surviving_t (violation).
        std::vector<Belief> beliefs(static_cast<size_t>(horizon));
        std::vector<Belief> surviving(static_cast<size_t>(horizon));
        beliefs[0] = b_init;
        surviving[0] = b_init;

        for (int t = 0; t + 1 < horizon; ++t) {
            const Vector g = Eigen::Map<const Vector>(gamma + static_cast<size_t>(t) * A, static_cast<Eigen::Index>(A));
            Belief next_b = Belief::Zero(static_cast<Eigen::Index>(S));
            Belief next_u = Belief::Zero(static_cast<Eigen::Index>(S));
            for (size_t a = 0; a < A; ++a) {
                const double ga = g(static_cast<Eigen::Index>(a));
                if (ga != 0.0) {
                    next_b.noalias() += ga * (model.getTransitionFunction(a).transpose() * beliefs[static_cast<size_t>(t)]);
                    next_u.noalias() += ga * (model.getTransitionFunction(a).transpose() * surviving[static_cast<size_t>(t)]);
                }
            }
            for (size_t s = 0; s < S; ++s) {
                if (model.isViolation(s)) {
                    next_u(static_cast<Eigen::Index>(s)) = 0.0;
                }
            }
            beliefs[static_cast<size_t>(t + 1)] = std::move(next_b);
            surviving[static_cast<size_t>(t + 1)] = std::move(next_u);
        }

        // 2. Precompute R columns and dual sensitivity vectors wJ[t][a], wV[t][a].
        const auto& R = model.getRewardFunction();
        std::vector<Vector> R_cols(A, Vector::Zero(static_cast<Eigen::Index>(S)));
        for (size_t a = 0; a < A; ++a) {
            Vector e_a = Vector::Zero(static_cast<Eigen::Index>(A));
            e_a(static_cast<Eigen::Index>(a)) = 1.0;
            R_cols[a] = R * e_a;
        }
        std::vector<std::vector<Vector>> wJ(static_cast<size_t>(horizon), std::vector<Vector>(A));
        std::vector<std::vector<Vector>> wV(static_cast<size_t>(horizon), std::vector<Vector>(A));

        Vector lambda_next = Vector::Zero(static_cast<Eigen::Index>(S));
        Vector mu_next = Vector::Zero(static_cast<Eigen::Index>(S));
        for (size_t s = 0; s < S; ++s) {
            if (model.isViolation(s)) {
                mu_next(static_cast<Eigen::Index>(s)) = 1.0;
            }
        }

        for (int t = horizon - 1; t >= 1; --t) {
            const double beta_t = discount_pow[static_cast<size_t>(t)];
            const Vector g = Eigen::Map<const Vector>(gamma + static_cast<size_t>(t) * A, static_cast<Eigen::Index>(A));

            Vector lambda_curr = beta_t * (R * g);
            Vector mu_tilde = Vector::Zero(static_cast<Eigen::Index>(S));

            for (size_t a = 0; a < A; ++a) {
                if (t == horizon - 1) {
                    wJ[static_cast<size_t>(t)][a] = beta_t * R_cols[a];
                } else {
                    const Vector Ta_lambda = model.getTransitionFunction(a) * lambda_next;
                    wJ[static_cast<size_t>(t)][a] = beta_t * R_cols[a] + Ta_lambda;
                    const double ga = g(static_cast<Eigen::Index>(a));
                    if (ga != 0.0) {
                        lambda_curr.noalias() += ga * Ta_lambda;
                    }
                }

                const Vector Ta_mu = model.getTransitionFunction(a) * mu_next;
                wV[static_cast<size_t>(t)][a] = Ta_mu;
                const double ga = g(static_cast<Eigen::Index>(a));
                if (ga != 0.0) {
                    mu_tilde.noalias() += ga * Ta_mu;
                }
            }

            lambda_next = std::move(lambda_curr);
            for (size_t s = 0; s < S; ++s) {
                mu_tilde(static_cast<Eigen::Index>(s)) =
                    model.isViolation(s) ? 1.0 : mu_tilde(static_cast<Eigen::Index>(s));
            }
            mu_next = std::move(mu_tilde);
        }

        // 3. Forward tangent propagation for each (t1, a1), t1 < H - 1.
        size_t idx = 0;
        for (int t1 = 0; t1 < horizon - 1; ++t1) {
            for (size_t a1 = 0; a1 < A; ++a1) {
                Belief db = model.getTransitionFunction(a1).transpose() * beliefs[static_cast<size_t>(t1)];
                Belief dv = model.getTransitionFunction(a1).transpose() * surviving[static_cast<size_t>(t1)];
                for (size_t s = 0; s < S; ++s) {
                    if (model.isViolation(s)) {
                        dv(static_cast<Eigen::Index>(s)) = 0.0;
                    }
                }

                for (int t2 = t1 + 1; t2 < horizon; ++t2) {
                    for (size_t a2 = 0; a2 < A; ++a2) {
                        double h_val = 0.0;
                        if (obj_weight != 0.0) {
                            h_val += obj_weight * wJ[static_cast<size_t>(t2)][a2].dot(db);
                        }
                        if (vio_lambda != 0.0) {
                            h_val += vio_lambda * wV[static_cast<size_t>(t2)][a2].dot(dv);
                        }
                        values_out[idx++] = h_val;
                    }

                    if (t2 + 1 < horizon) {
                        const Vector g2 = Eigen::Map<const Vector>(gamma + static_cast<size_t>(t2) * A, static_cast<Eigen::Index>(A));
                        Belief next_db = Belief::Zero(static_cast<Eigen::Index>(S));
                        Belief next_dv = Belief::Zero(static_cast<Eigen::Index>(S));
                        for (size_t a = 0; a < A; ++a) {
                            const double ga = g2(static_cast<Eigen::Index>(a));
                            if (ga != 0.0) {
                                next_db.noalias() += ga * (model.getTransitionFunction(a).transpose() * db);
                                next_dv.noalias() += ga * (model.getTransitionFunction(a).transpose() * dv);
                            }
                        }
                        for (size_t s = 0; s < S; ++s) {
                            if (model.isViolation(s)) {
                                next_dv(static_cast<Eigen::Index>(s)) = 0.0;
                            }
                        }
                        db = std::move(next_db);
                        dv = std::move(next_dv);
                    }
                }
            }
        }

        return isFiniteArray(values_out, nnz);
    }

} // namespace MPC_POMDP

#endif
