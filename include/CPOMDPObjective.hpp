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
     * @brief Reusable pre-allocated workspace for zero-allocation objective, violation,
     * analytical gradient, and exact Hessian evaluations inside optimizer loops.
     */
    struct ObjectiveWorkspace {
        size_t S = 0;
        size_t A = 0;
        int H = 0;
        double cached_discount = std::numeric_limits<double>::quiet_NaN();

        std::vector<double> discount_pow;
        std::vector<Belief> beliefs;
        std::vector<Belief> surviving;
        Vector g;
        Vector r_t;
        Vector lambda_next;
        Vector lambda_curr;
        Vector ta_vec;
        Vector mu_next;
        Vector mu_tilde;

        // Cached violation indices & mask (avoids O(S) bool checks when |V| << S).
        const void* vio_model_ptr = nullptr;
        std::vector<Eigen::Index> vio_indices;
        Vector vio_mask;

        // Cached Hessian buffers (resized lazily when exact Hessian is requested).
        const void* r_cols_model_ptr = nullptr;
        std::vector<Vector> R_cols;
        std::vector<std::vector<Vector>> wJ;
        std::vector<std::vector<Vector>> wV;
        Belief db;
        Belief dv;
        Belief next_db;
        Belief next_dv;

        void prepare(const size_t s_dim, const size_t a_dim, const int horizon, const double discount) {
            const bool shape_changed = (S != s_dim || A != a_dim || H != horizon);
            if (shape_changed) {
                S = s_dim;
                A = a_dim;
                H = horizon;
                const Eigen::Index s_idx = static_cast<Eigen::Index>(S);
                const Eigen::Index a_idx = static_cast<Eigen::Index>(A);

                discount_pow.assign(static_cast<size_t>(H), 1.0);
                beliefs.assign(static_cast<size_t>(H), Belief::Zero(s_idx));
                surviving.assign(static_cast<size_t>(H), Belief::Zero(s_idx));
                g.resize(a_idx);
                r_t.resize(a_idx);
                lambda_next.resize(s_idx);
                lambda_curr.resize(s_idx);
                ta_vec.resize(s_idx);
                mu_next.resize(s_idx);
                mu_tilde.resize(s_idx);

                vio_model_ptr = nullptr;
                r_cols_model_ptr = nullptr;
                cached_discount = std::numeric_limits<double>::quiet_NaN();
            }

            if (cached_discount != discount) {
                cached_discount = discount;
                discount_pow[0] = 1.0;
                for (int t = 1; t < H; ++t) {
                    discount_pow[static_cast<size_t>(t)] =
                        discount_pow[static_cast<size_t>(t - 1)] * discount;
                }
            }
        }

        template <typename M>
        void prepareViolationCache(const M& model) {
            if (vio_model_ptr == static_cast<const void*>(&model)) {
                return;
            }
            vio_model_ptr = static_cast<const void*>(&model);
            vio_indices.clear();
            vio_mask = Vector::Zero(static_cast<Eigen::Index>(S));
            for (size_t s = 0; s < S; ++s) {
                if (model.isViolation(s)) {
                    const Eigen::Index idx = static_cast<Eigen::Index>(s);
                    vio_indices.push_back(idx);
                    vio_mask(idx) = 1.0;
                }
            }
        }

        template <typename M>
        void prepareHessianCache(const M& model) {
            if (r_cols_model_ptr == static_cast<const void*>(&model) &&
                wJ.size() == static_cast<size_t>(H)) {
                return;
            }
            r_cols_model_ptr = static_cast<const void*>(&model);
            const Eigen::Index s_idx = static_cast<Eigen::Index>(S);
            const Eigen::Index a_idx = static_cast<Eigen::Index>(A);
            R_cols.assign(A, Vector::Zero(s_idx));
            const auto& R = model.getRewardFunction();
            Vector e_a = Vector::Zero(a_idx);
            for (size_t a = 0; a < A; ++a) {
                e_a.setZero();
                e_a(static_cast<Eigen::Index>(a)) = 1.0;
                R_cols[a] = R * e_a;
            }
            wJ.assign(static_cast<size_t>(H), std::vector<Vector>(A, Vector::Zero(s_idx)));
            wV.assign(static_cast<size_t>(H), std::vector<Vector>(A, Vector::Zero(s_idx)));
            db.resize(s_idx);
            dv.resize(s_idx);
            next_db.resize(s_idx);
            next_dv.resize(s_idx);
        }
    };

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
     * @brief Sanitizes a user-provided initial guess into a valid per-step simplex point.
     * Returns false if input size != horizon * A or any entry is non-finite or row sum <= 0.
     */
    inline bool sanitizeInitialPolicy(
        const std::vector<double>& candidate,
        const int horizon,
        const size_t A,
        std::vector<double>& out
    ) {
        if (horizon < 1 || A == 0 || candidate.size() != static_cast<size_t>(horizon) * A) {
            return false;
        }
        if (!isFiniteArray(candidate.data(), candidate.size())) {
            return false;
        }
        out.resize(candidate.size());
        for (int t = 0; t < horizon; ++t) {
            double row_sum = 0.0;
            for (size_t a = 0; a < A; ++a) {
                const double v = std::clamp(candidate[static_cast<size_t>(t) * A + a], 0.0, 1.0);
                out[static_cast<size_t>(t) * A + a] = v;
                row_sum += v;
            }
            if (row_sum <= 0.0) {
                return false;
            }
            for (size_t a = 0; a < A; ++a) {
                out[static_cast<size_t>(t) * A + a] /= row_sum;
            }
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
     * minimize objectiveMinimizationSign(sense) * J(gamma).
     */
    inline double objectiveMinimizationSign(const ObjectiveSense sense) {
        return (sense == ObjectiveSense::MaximizeReward) ? -1.0 : 1.0;
    }

    /**
     * @brief Evaluates exact finite-horizon discounted objective and optional analytical
     * gradient using a pre-allocated ObjectiveWorkspace (zero heap allocations in steady state).
     */
    template <typename M>
    inline bool evaluateObjectiveAndGrad(
        const M& model,
        const Belief& b_init,
        const int horizon,
        const double* gamma,
        double& obj_out,
        double* grad_out,
        ObjectiveWorkspace& ws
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

        ws.prepare(S, A, horizon, model.getDiscount());
        ws.beliefs[0] = b_init;

        const auto& R = model.getRewardFunction();
        double total_obj = 0.0;

        for (int t = 0; t < horizon; ++t) {
            for (size_t a = 0; a < A; ++a) {
                ws.g(static_cast<Eigen::Index>(a)) = gamma[static_cast<size_t>(t) * A + a];
            }
            ws.r_t = R.transpose() * ws.beliefs[static_cast<size_t>(t)];
            total_obj += ws.discount_pow[static_cast<size_t>(t)] * ws.r_t.dot(ws.g);

            if (t + 1 < horizon) {
                Belief& next_b = ws.beliefs[static_cast<size_t>(t + 1)];
                next_b.setZero();
                for (size_t a = 0; a < A; ++a) {
                    const double ga = ws.g(static_cast<Eigen::Index>(a));
                    if (ga != 0.0) {
                        next_b.noalias() += ga * (model.getTransitionFunction(a).transpose() * ws.beliefs[static_cast<size_t>(t)]);
                    }
                }
            }
        }

        if (!std::isfinite(total_obj)) {
            return false;
        }
        obj_out = total_obj;

        if (grad_out != nullptr) {
            for (int t = horizon - 1; t >= 0; --t) {
                const double beta_t = ws.discount_pow[static_cast<size_t>(t)];
                const Belief& bt = ws.beliefs[static_cast<size_t>(t)];
                ws.r_t = R.transpose() * bt;
                for (size_t a = 0; a < A; ++a) {
                    ws.g(static_cast<Eigen::Index>(a)) = gamma[static_cast<size_t>(t) * A + a];
                }

                if (t == horizon - 1) {
                    for (size_t a = 0; a < A; ++a) {
                        grad_out[static_cast<size_t>(t) * A + a] = beta_t * ws.r_t(static_cast<Eigen::Index>(a));
                    }
                    ws.lambda_next = beta_t * (R * ws.g);
                } else {
                    ws.lambda_curr = beta_t * (R * ws.g);
                    for (size_t a = 0; a < A; ++a) {
                        ws.ta_vec = model.getTransitionFunction(a) * ws.lambda_next;
                        grad_out[static_cast<size_t>(t) * A + a] =
                            beta_t * ws.r_t(static_cast<Eigen::Index>(a)) + bt.dot(ws.ta_vec);
                        const double ga = ws.g(static_cast<Eigen::Index>(a));
                        if (ga != 0.0) {
                            ws.lambda_curr.noalias() += ga * ws.ta_vec;
                        }
                    }
                    ws.lambda_next.swap(ws.lambda_curr);
                }
            }
            if (!isFiniteArray(grad_out, n)) {
                return false;
            }
        }

        return true;
    }

    /**
     * @brief Convenience overload using a local workspace.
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
        ObjectiveWorkspace ws;
        return evaluateObjectiveAndGrad(model, b_init, horizon, gamma, obj_out, grad_out, ws);
    }

    /**
     * @brief Evaluates exact cumulative first-hitting violation probability over t = 1..H
     * and optional analytical gradient using a pre-allocated ObjectiveWorkspace.
     */
    template <typename M>
    inline bool evaluateViolationAndGrad(
        const M& model,
        const Belief& b_init,
        const int horizon,
        const double* gamma,
        double& vio_out,
        double* grad_out,
        ObjectiveWorkspace& ws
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

        ws.prepare(S, A, horizon, model.getDiscount());
        ws.prepareViolationCache(model);
        ws.surviving[0] = b_init;

        double total_vio = 0.0;
        for (int t = 0; t < horizon; ++t) {
            for (size_t a = 0; a < A; ++a) {
                ws.g(static_cast<Eigen::Index>(a)) = gamma[static_cast<size_t>(t) * A + a];
            }
            Belief& next_u = (t + 1 < horizon) ? ws.surviving[static_cast<size_t>(t + 1)] : ws.ta_vec;
            next_u.setZero();
            for (size_t a = 0; a < A; ++a) {
                const double ga = ws.g(static_cast<Eigen::Index>(a));
                if (ga != 0.0) {
                    next_u.noalias() += ga * (model.getTransitionFunction(a).transpose() * ws.surviving[static_cast<size_t>(t)]);
                }
            }

            for (const Eigen::Index s_idx : ws.vio_indices) {
                total_vio += next_u(s_idx);
                next_u(s_idx) = 0.0;
            }
        }

        if (!std::isfinite(total_vio)) {
            return false;
        }
        vio_out = total_vio;

        if (grad_out != nullptr) {
            ws.mu_next = ws.vio_mask; // mu_H = m
            for (int t = horizon - 1; t >= 0; --t) {
                const Belief& bt = ws.surviving[static_cast<size_t>(t)];
                for (size_t a = 0; a < A; ++a) {
                    ws.g(static_cast<Eigen::Index>(a)) = gamma[static_cast<size_t>(t) * A + a];
                }

                if (t > 0) {
                    ws.mu_tilde.setZero();
                }
                for (size_t a = 0; a < A; ++a) {
                    ws.ta_vec = model.getTransitionFunction(a) * ws.mu_next;
                    grad_out[static_cast<size_t>(t) * A + a] = bt.dot(ws.ta_vec);
                    if (t > 0) {
                        const double ga = ws.g(static_cast<Eigen::Index>(a));
                        if (ga != 0.0) {
                            ws.mu_tilde.noalias() += ga * ws.ta_vec;
                        }
                    }
                }

                if (t > 0) {
                    for (const Eigen::Index s_idx : ws.vio_indices) {
                        ws.mu_tilde(s_idx) = 1.0;
                    }
                    ws.mu_next.swap(ws.mu_tilde);
                }
            }

            if (!isFiniteArray(grad_out, n)) {
                return false;
            }
        }

        return true;
    }

    /**
     * @brief Convenience overload using a local workspace.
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
        ObjectiveWorkspace ws;
        return evaluateViolationAndGrad(model, b_init, horizon, gamma, vio_out, grad_out, ws);
    }

    /**
     * @brief Returns the number of structurally nonzero entries in the lower-triangular
     * exact Lagrangian Hessian for general (horizon, A).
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
     * @brief Evaluates exact lower-triangular Lagrangian Hessian using a pre-allocated workspace.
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
        double* values_out,
        ObjectiveWorkspace& ws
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

        ws.prepare(S, A, horizon, model.getDiscount());
        ws.prepareViolationCache(model);
        ws.prepareHessianCache(model);

        const double obj_weight = obj_factor * objectiveMinimizationSign(sense);

        // 1. Forward trajectories b_t (objective) and surviving_t (violation).
        ws.beliefs[0] = b_init;
        ws.surviving[0] = b_init;
        for (int t = 0; t + 1 < horizon; ++t) {
            Belief& next_b = ws.beliefs[static_cast<size_t>(t + 1)];
            Belief& next_u = ws.surviving[static_cast<size_t>(t + 1)];
            next_b.setZero();
            next_u.setZero();
            for (size_t a = 0; a < A; ++a) {
                const double ga = gamma[static_cast<size_t>(t) * A + a];
                if (ga != 0.0) {
                    next_b.noalias() += ga * (model.getTransitionFunction(a).transpose() * ws.beliefs[static_cast<size_t>(t)]);
                    next_u.noalias() += ga * (model.getTransitionFunction(a).transpose() * ws.surviving[static_cast<size_t>(t)]);
                }
            }
            for (const Eigen::Index s_idx : ws.vio_indices) {
                next_u(s_idx) = 0.0;
            }
        }

        // 2. Dual sensitivity vectors wJ[t][a] and wV[t][a] for t = 1 .. H-1.
        const auto& R = model.getRewardFunction();
        ws.lambda_next.setZero();
        ws.mu_next = ws.vio_mask;

        for (int t = horizon - 1; t >= 1; --t) {
            const double beta_t = ws.discount_pow[static_cast<size_t>(t)];
            for (size_t a = 0; a < A; ++a) {
                ws.g(static_cast<Eigen::Index>(a)) = gamma[static_cast<size_t>(t) * A + a];
            }

            ws.lambda_curr = beta_t * (R * ws.g);
            ws.mu_tilde.setZero();

            for (size_t a = 0; a < A; ++a) {
                const double ga = ws.g(static_cast<Eigen::Index>(a));
                if (t == horizon - 1) {
                    ws.wJ[static_cast<size_t>(t)][a] = beta_t * ws.R_cols[a];
                } else {
                    ws.ta_vec = model.getTransitionFunction(a) * ws.lambda_next;
                    ws.wJ[static_cast<size_t>(t)][a] = beta_t * ws.R_cols[a] + ws.ta_vec;
                    if (ga != 0.0) {
                        ws.lambda_curr.noalias() += ga * ws.ta_vec;
                    }
                }

                ws.wV[static_cast<size_t>(t)][a] = model.getTransitionFunction(a) * ws.mu_next;
                if (ga != 0.0) {
                    ws.mu_tilde.noalias() += ga * ws.wV[static_cast<size_t>(t)][a];
                }
            }

            ws.lambda_next.swap(ws.lambda_curr);
            for (const Eigen::Index s_idx : ws.vio_indices) {
                ws.mu_tilde(s_idx) = 1.0;
            }
            ws.mu_next.swap(ws.mu_tilde);
        }

        // 3. Forward tangent propagation for each (t1, a1), t1 < H - 1.
        size_t idx = 0;
        for (int t1 = 0; t1 < horizon - 1; ++t1) {
            for (size_t a1 = 0; a1 < A; ++a1) {
                ws.db = model.getTransitionFunction(a1).transpose() * ws.beliefs[static_cast<size_t>(t1)];
                ws.dv = model.getTransitionFunction(a1).transpose() * ws.surviving[static_cast<size_t>(t1)];
                for (const Eigen::Index s_idx : ws.vio_indices) {
                    ws.dv(s_idx) = 0.0;
                }

                for (int t2 = t1 + 1; t2 < horizon; ++t2) {
                    for (size_t a2 = 0; a2 < A; ++a2) {
                        double h_val = 0.0;
                        if (obj_weight != 0.0) {
                            h_val += obj_weight * ws.wJ[static_cast<size_t>(t2)][a2].dot(ws.db);
                        }
                        if (vio_lambda != 0.0) {
                            h_val += vio_lambda * ws.wV[static_cast<size_t>(t2)][a2].dot(ws.dv);
                        }
                        values_out[idx++] = h_val;
                    }

                    if (t2 + 1 < horizon) {
                        ws.next_db.setZero();
                        ws.next_dv.setZero();
                        for (size_t a = 0; a < A; ++a) {
                            const double ga = gamma[static_cast<size_t>(t2) * A + a];
                            if (ga != 0.0) {
                                ws.next_db.noalias() += ga * (model.getTransitionFunction(a).transpose() * ws.db);
                                ws.next_dv.noalias() += ga * (model.getTransitionFunction(a).transpose() * ws.dv);
                            }
                        }
                        for (const Eigen::Index s_idx : ws.vio_indices) {
                            ws.next_dv(s_idx) = 0.0;
                        }
                        ws.db.swap(ws.next_db);
                        ws.dv.swap(ws.next_dv);
                    }
                }
            }
        }

        return isFiniteArray(values_out, nnz);
    }

    /**
     * @brief Convenience overload using a local workspace.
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
        ObjectiveWorkspace ws;
        return evaluateExactLagrangianHessian(
            model, b_init, horizon, sense, gamma, obj_factor, vio_lambda, values_out, ws
        );
    }

    /**
     * @brief Generates deterministic interior-simplex candidate starting points for
     * non-convex H >= 2 multi-start optimization:
     *   1) Valid warm-start policy (if provided)
     *   2) Uniform policy (1/A)
     *   3) 1-step objective-greedy biased policy (0.7 on best immediate action)
     *   4) 1-step safest (minimum violation) biased policy (0.7 on safest action)
     *   5) Remaining distinct action-biased interior points up to max_starts.
     */
    template <typename M>
    inline std::vector<std::vector<double>> buildDeterministicMultiStartSeeds(
        const M& model,
        const Belief& b_init,
        const int horizon,
        const ObjectiveSense sense,
        const std::vector<double>& warm_start_gamma,
        const int max_starts
    ) {
        const size_t A = model.getA();
        const size_t n = static_cast<size_t>(horizon) * A;
        const int target = std::max(1, max_starts);
        std::vector<std::vector<double>> seeds;
        seeds.reserve(static_cast<size_t>(target));

        auto addIfUnique = [&](const std::vector<double>& cand) {
            if (static_cast<int>(seeds.size()) >= target) return;
            for (const auto& prev : seeds) {
                double max_diff = 0.0;
                for (size_t i = 0; i < n; ++i) {
                    max_diff = std::max(max_diff, std::fabs(prev[i] - cand[i]));
                }
                if (max_diff < 1e-6) return;
            }
            seeds.push_back(cand);
        };

        auto makeBiasedPolicy = [&](const size_t preferred_action, const double weight = 0.7) {
            std::vector<double> p(n, 0.0);
            if (A == 1) {
                std::fill(p.begin(), p.end(), 1.0);
                return p;
            }
            const double other = (1.0 - weight) / static_cast<double>(A - 1);
            for (int t = 0; t < horizon; ++t) {
                for (size_t a = 0; a < A; ++a) {
                    p[static_cast<size_t>(t) * A + a] = (a == preferred_action) ? weight : other;
                }
            }
            return p;
        };

        // 1) Warm start (if valid)
        std::vector<double> clean_warm;
        if (sanitizeInitialPolicy(warm_start_gamma, horizon, A, clean_warm)) {
            addIfUnique(clean_warm);
        }

        // 2) Uniform start
        addIfUnique(std::vector<double>(n, 1.0 / static_cast<double>(A)));

        if (static_cast<int>(seeds.size()) < target && A > 1) {
            // 3) 1-step objective-best biased action
            const Vector r0 = model.getRewardFunction().transpose() * b_init;
            size_t best_obj_a = 0;
            for (size_t a = 1; a < A; ++a) {
                const double ra = r0(static_cast<Eigen::Index>(a));
                const double rb = r0(static_cast<Eigen::Index>(best_obj_a));
                if (sense == ObjectiveSense::MinimizeCost ? (ra < rb) : (ra > rb)) {
                    best_obj_a = a;
                }
            }
            addIfUnique(makeBiasedPolicy(best_obj_a, 0.7));

            // 4) 1-step violation-safest biased action
            size_t safest_a = 0;
            double min_vio = std::numeric_limits<double>::infinity();
            for (size_t a = 0; a < A; ++a) {
                const Belief next_b = model.getTransitionFunction(a).transpose() * b_init;
                double vio = 0.0;
                for (size_t s = 0; s < model.getS(); ++s) {
                    if (model.isViolation(s)) vio += next_b(static_cast<Eigen::Index>(s));
                }
                if (vio < min_vio) {
                    min_vio = vio;
                    safest_a = a;
                }
            }
            addIfUnique(makeBiasedPolicy(safest_a, 0.7));

            // 5) Cycle remaining actions deterministically if more starts requested
            for (size_t a = 0; a < A && static_cast<int>(seeds.size()) < target; ++a) {
                addIfUnique(makeBiasedPolicy(a, 0.7));
            }
        }

        return seeds;
    }

    /**
     * @brief Returns true if candidate is strictly preferable to incumbent under ObjectiveSense.
     */
    inline bool isBetterSolveResult(
        const SolveResult& candidate,
        const SolveResult& incumbent,
        const ObjectiveSense sense
    ) {
        if (!candidate.isUsable()) return false;
        if (!incumbent.isUsable()) return true;

        const double diff = (sense == ObjectiveSense::MinimizeCost)
            ? (incumbent.objective_value - candidate.objective_value)
            : (candidate.objective_value - incumbent.objective_value);

        if (diff > 1e-6) return true;
        if (diff < -1e-6) return false;

        // Tie-break: prefer fully converged Success over FeasibleNotConverged.
        if (candidate.status == SolverStatus::Success && incumbent.status != SolverStatus::Success) {
            return true;
        }
        return false;
    }

} // namespace MPC_POMDP

#endif
