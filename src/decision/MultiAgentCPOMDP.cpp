#include "decision/MultiAgentCPOMDP.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <random>
#include <stdexcept>
#include <utility>

#include "CPOMDPObjective.hpp"
#include "SolverIPOPT.hpp"
#include "SolverNLOPT.hpp"
#include "SparseModel.hpp"

namespace MPC_POMDP::decision {

    namespace {

        constexpr size_t kModes = interaction::kNumManeuverModes;
        constexpr size_t kStatesPerAgent = kModes + 1; // 6 maneuver modes + 1 absorbing violation state

        int behaviorSafetyRank(const EgoBehavior behavior) {
            // Higher rank = safer tie-breaker when probabilities/costs tie
            switch (behavior) {
                case EgoBehavior::Abort:    return 7;
                case EgoBehavior::Yield:    return 6;
                case EgoBehavior::Follow:   return 5;
                case EgoBehavior::Keep:     return 4;
                case EgoBehavior::Merge:    return 3;
                case EgoBehavior::Proceed:  return 2;
                case EgoBehavior::Overtake: return 1;
                case EgoBehavior::Count:    return 0;
            }
            return 0;
        }

        double normalizedShannonEntropy(const std::vector<double>& probs) {
            if (probs.size() != kModes) return 1.0;
            double h = 0.0;
            for (double p : probs) {
                if (std::isfinite(p) && p > 1e-15) {
                    h -= p * std::log(p);
                }
            }
            const double max_h = std::log(static_cast<double>(kModes));
            return (max_h > 0.0) ? std::clamp(h / max_h, 0.0, 1.0) : 0.0;
        }

        std::vector<double> sanitizeBeliefVec(const std::vector<double>& raw) {
            std::vector<double> out(kModes, 1.0 / static_cast<double>(kModes));
            if (raw.size() != kModes) {
                return out;
            }
            double sum = 0.0;
            for (size_t i = 0; i < kModes; ++i) {
                if (!std::isfinite(raw[i]) || raw[i] < 0.0) {
                    return out;
                }
                sum += raw[i];
            }
            if (!std::isfinite(sum) || sum <= 0.0) {
                return out;
            }
            for (size_t i = 0; i < kModes; ++i) {
                out[i] = raw[i] / sum;
            }
            return out;
        }

        bool isValidProblemSpec(const MultiAgentProblemSpec& problem, std::string& reason) {
            if (problem.horizon < 1) {
                reason = "Horizon must be >= 1";
                return false;
            }
            if (!std::isfinite(problem.discount) || problem.discount <= 0.0 || problem.discount > 1.0) {
                reason = "Discount must be finite in (0, 1]";
                return false;
            }
            if (!std::isfinite(problem.epsilon_total) || problem.epsilon_total < 0.0 || problem.epsilon_total > 1.0) {
                reason = "epsilon_total must be finite in [0, 1]";
                return false;
            }
            const size_t A = problem.active_actions.size();
            if (A == 0) {
                reason = "No active ego behaviors available";
                return false;
            }
            if (problem.ego_stage_cost.size() != A) {
                reason = "ego_stage_cost size mismatch with active_actions";
                return false;
            }
            for (double c : problem.ego_stage_cost) {
                if (!std::isfinite(c)) {
                    reason = "Non-finite ego_stage_cost";
                    return false;
                }
            }
            for (const auto& ag : problem.agents) {
                if (ag.initial_belief.size() != kModes) {
                    reason = "Agent initial_belief dimension mismatch";
                    return false;
                }
                double bsum = 0.0;
                for (double v : ag.initial_belief) {
                    if (!std::isfinite(v) || v < -1e-12) {
                        reason = "Invalid agent initial_belief entry";
                        return false;
                    }
                    bsum += v;
                }
                if (std::fabs(bsum - 1.0) > 1e-4) {
                    reason = "Agent initial_belief not normalized";
                    return false;
                }
                if (ag.transitions.size() != A ||
                    ag.step_violation_prob.size() != A ||
                    ag.interaction_cost.size() != A) {
                    reason = "Agent model spec action dimension mismatch";
                    return false;
                }
                for (size_t a = 0; a < A; ++a) {
                    if (!ag.transitions[a].isValidStochastic(1e-7)) {
                        reason = "Agent conditional transition matrix is not row-stochastic";
                        return false;
                    }
                    for (size_t z = 0; z < kModes; ++z) {
                        const double pv = ag.step_violation_prob[a][z];
                        const double ic = ag.interaction_cost[a][z];
                        if (!std::isfinite(pv) || pv < 0.0 || pv > 1.0 || !std::isfinite(ic)) {
                            reason = "Invalid step_violation_prob or interaction_cost";
                            return false;
                        }
                    }
                }
            }
            return true;
        }

        /**
         * @brief Constructs the exact block-diagonal SparseModel of size S = max(1, 7*K)
         * whose cumulative first-hitting violation equals (1/K) * sum_{i=1}^K P(C_i(gamma))
         * and whose expected discounted cost matches MultiAgentPolicyOracle identically.
         */
        SparseModel buildBlockDiagonalSparseModel(
            const MultiAgentProblemSpec& problem,
            Belief& out_belief
        ) {
            const size_t A = problem.active_actions.size();
            const size_t K = problem.agents.size();

            if (K == 0) {
                const size_t S = 1;
                SparseModel::TransitionMatrix trans(A, SparseMatrix2D(S, S));
                SparseModel::RewardMatrix rewards(S, A);
                SparseModel::ObservationMatrix obs(A, SparseMatrix2D(S, 1));
                for (size_t a = 0; a < A; ++a) {
                    trans[a].insert(0, 0) = 1.0;
                    trans[a].makeCompressed();
                    obs[a].insert(0, 0) = 1.0;
                    obs[a].makeCompressed();
                    if (problem.ego_stage_cost[a] != 0.0) {
                        rewards.insert(0, static_cast<Eigen::Index>(a)) = problem.ego_stage_cost[a];
                    }
                }
                rewards.makeCompressed();
                std::vector<bool> ter(1, false);
                std::vector<bool> vio(1, false);
                out_belief = Belief::Ones(1);
                return SparseModel(NO_CHECK, S, A, 1, trans, rewards, obs, ter, vio, problem.discount);
            }

            const size_t S = K * kStatesPerAgent;
            SparseModel::TransitionMatrix trans(A, SparseMatrix2D(S, S));
            SparseModel::RewardMatrix rewards(S, A);
            SparseModel::ObservationMatrix obs(A, SparseMatrix2D(S, 1));
            std::vector<bool> ter(S, false);
            std::vector<bool> vio(S, false);

            out_belief = Belief::Zero(static_cast<Eigen::Index>(S));
            const double block_w = 1.0 / static_cast<double>(K);
            const double k_scale = static_cast<double>(K);

            for (size_t i = 0; i < K; ++i) {
                const auto& ag = problem.agents[i];
                const auto b0 = sanitizeBeliefVec(ag.initial_belief);
                const size_t base = i * kStatesPerAgent;
                const size_t viol_s = base + kModes;

                ter[viol_s] = true;
                vio[viol_s] = true;

                for (size_t z = 0; z < kModes; ++z) {
                    out_belief(static_cast<Eigen::Index>(base + z)) = block_w * b0[z];
                }
            }

            for (size_t a = 0; a < A; ++a) {
                std::vector<Eigen::Triplet<double>> t_trips;
                std::vector<Eigen::Triplet<double>> o_trips;
                t_trips.reserve(K * (kModes * (kModes + 1) + 1));
                o_trips.reserve(S);

                for (size_t s = 0; s < S; ++s) {
                    o_trips.emplace_back(static_cast<int>(s), 0, 1.0);
                }

                for (size_t i = 0; i < K; ++i) {
                    const auto& ag = problem.agents[i];
                    const size_t base = i * kStatesPerAgent;
                    const size_t viol_s = base + kModes;
                    const double c_ego = problem.ego_stage_cost[a];

                    for (size_t z = 0; z < kModes; ++z) {
                        const size_t s_from = base + z;
                        const double pv = std::clamp(ag.step_violation_prob[a][z], 0.0, 1.0);
                        const double survive = 1.0 - pv;

                        if (pv > 0.0) {
                            t_trips.emplace_back(static_cast<int>(s_from), static_cast<int>(viol_s), pv);
                        }
                        if (survive > 0.0) {
                            for (size_t zn = 0; zn < kModes; ++zn) {
                                const double p_trans = ag.transitions[a].probs[z][zn];
                                const double prob = survive * p_trans;
                                if (prob > 0.0) {
                                    t_trips.emplace_back(
                                        static_cast<int>(s_from),
                                        static_cast<int>(base + zn),
                                        prob
                                    );
                                }
                            }
                        }

                        const double stage_cost = c_ego + k_scale * ag.interaction_cost[a][z];
                        if (stage_cost != 0.0) {
                            rewards.coeffRef(static_cast<Eigen::Index>(s_from), static_cast<Eigen::Index>(a)) = stage_cost;
                        }
                    }

                    // Absorbing violation state self-loop
                    t_trips.emplace_back(static_cast<int>(viol_s), static_cast<int>(viol_s), 1.0);
                    if (c_ego != 0.0) {
                        rewards.coeffRef(static_cast<Eigen::Index>(viol_s), static_cast<Eigen::Index>(a)) = c_ego;
                    }
                }

                trans[a].setFromTriplets(t_trips.begin(), t_trips.end());
                trans[a].makeCompressed();
                obs[a].setFromTriplets(o_trips.begin(), o_trips.end());
                obs[a].makeCompressed();
            }
            rewards.makeCompressed();

            return SparseModel(NO_CHECK, S, A, 1, trans, rewards, obs, ter, vio, problem.discount);
        }

        bool isEgoStateValid(const interaction::InteractionScene& scene) {
            const auto st = interaction::validateAgentState(scene.ego, scene.timestamp);
            return st == interaction::ObservationStatus::Valid ||
                   st == interaction::ObservationStatus::LowConfidence;
        }

        FallbackReason mapSolverStatusToFallback(const SolverStatus status) {
            switch (status) {
                case SolverStatus::Timeout:        return FallbackReason::SolverTimeout;
                case SolverStatus::Infeasible:     return FallbackReason::ConstraintInfeasible;
                case SolverStatus::NumericalError: return FallbackReason::NumericalError;
                case SolverStatus::InvalidInput:   return FallbackReason::InvalidScene;
                case SolverStatus::Success:
                case SolverStatus::FeasibleNotConverged:
                    return FallbackReason::None;
                case SolverStatus::Failed:
                default:
                    return FallbackReason::SolverFailed;
            }
        }

        std::vector<double> makeStep0DeterministicPolicy(
            const std::vector<double>& base_gamma,
            const int horizon,
            const size_t A,
            const size_t chosen_action
        ) {
            std::vector<double> det = base_gamma;
            if (det.size() != static_cast<size_t>(horizon) * A) {
                det.assign(static_cast<size_t>(horizon) * A, 0.0);
                for (int t = 0; t < horizon; ++t) {
                    det[static_cast<size_t>(t) * A + chosen_action] = 1.0;
                }
                return det;
            }
            for (size_t a = 0; a < A; ++a) {
                det[a] = (a == chosen_action) ? 1.0 : 0.0;
            }
            return det;
        }

        std::vector<double> makeConstantPolicy(const int horizon, const size_t A, const size_t chosen_action) {
            std::vector<double> pol(static_cast<size_t>(horizon) * A, 0.0);
            for (int t = 0; t < horizon; ++t) {
                pol[static_cast<size_t>(t) * A + chosen_action] = 1.0;
            }
            return pol;
        }

    } // namespace

    // =========================================================================
    // MultiAgentPolicyOracle (Independent Pure-C++ Verification Oracle)
    // =========================================================================

    OraclePolicyEvaluation MultiAgentPolicyOracle::evaluatePolicy(
        const MultiAgentProblemSpec& problem,
        const std::vector<double>& gamma,
        const RiskAllocationStrategy risk_strategy,
        const double feasibility_tol
    ) {
        OraclePolicyEvaluation out;
        out.gamma = gamma;

        const size_t A = problem.active_actions.size();
        const int H = problem.horizon;
        const size_t K = problem.agents.size();
        if (A == 0 || H < 1 || gamma.size() != static_cast<size_t>(H) * A) {
            out.feasible = false;
            return out;
        }

        // Validate simplex bounds
        for (int t = 0; t < H; ++t) {
            double row_sum = 0.0;
            for (size_t a = 0; a < A; ++a) {
                const double g = gamma[static_cast<size_t>(t) * A + a];
                if (!std::isfinite(g) || g < -feasibility_tol || g > 1.0 + feasibility_tol) {
                    out.feasible = false;
                    return out;
                }
                row_sum += g;
            }
            if (std::fabs(row_sum - 1.0) > feasibility_tol) {
                out.feasible = false;
                return out;
            }
        }

        // 1. Discounted ego-level cost
        double total_cost = 0.0;
        double beta_t = 1.0;
        for (int t = 0; t < H; ++t) {
            double step_ego_cost = 0.0;
            for (size_t a = 0; a < A; ++a) {
                step_ego_cost += gamma[static_cast<size_t>(t) * A + a] * problem.ego_stage_cost[a];
            }
            total_cost += beta_t * step_ego_cost;
            beta_t *= problem.discount;
        }

        // 2. Per-agent exact forward propagation for cumulative first-hitting risk & interaction cost
        std::vector<double> crit_weights;
        crit_weights.reserve(K);
        for (const auto& ag : problem.agents) {
            crit_weights.push_back(ag.criticality_weight);
        }
        const auto budgets = RiskBudgetAllocator::allocate(problem.epsilon_total, K, risk_strategy, crit_weights);

        out.per_agent_risk.resize(K);
        double union_bound = 0.0;
        double survival_prod = 1.0;

        for (size_t i = 0; i < K; ++i) {
            const auto& ag = problem.agents[i];
            std::array<double, kModes> p_safe{};
            const auto b0 = sanitizeBeliefVec(ag.initial_belief);
            for (size_t z = 0; z < kModes; ++z) {
                p_safe[z] = b0[z];
            }

            AgentRiskStatus status;
            status.agent_id = ag.agent_id;
            status.allocated_budget = budgets[i];
            status.step_first_hit_risks.assign(static_cast<size_t>(H), 0.0);

            double cum_risk = 0.0;
            double disc = 1.0;
            for (int t = 0; t < H; ++t) {
                std::array<double, kModes> p_next{};
                double step_hit = 0.0;
                double step_inter_cost = 0.0;

                for (size_t a = 0; a < A; ++a) {
                    const double ga = gamma[static_cast<size_t>(t) * A + a];
                    if (ga == 0.0) continue;

                    for (size_t z = 0; z < kModes; ++z) {
                        const double pz = p_safe[z];
                        if (pz == 0.0) continue;

                        step_inter_cost += ga * pz * ag.interaction_cost[a][z];

                        const double pv = std::clamp(ag.step_violation_prob[a][z], 0.0, 1.0);
                        step_hit += ga * pz * pv;

                        const double survive = 1.0 - pv;
                        if (survive > 0.0) {
                            for (size_t zn = 0; zn < kModes; ++zn) {
                                p_next[zn] += ga * pz * survive * ag.transitions[a].probs[z][zn];
                            }
                        }
                    }
                }

                total_cost += disc * step_inter_cost;
                status.step_first_hit_risks[static_cast<size_t>(t)] = step_hit;
                cum_risk += step_hit;
                p_safe = p_next;
                disc *= problem.discount;
            }

            status.cumulative_risk = cum_risk;
            status.within_individual_budget = (cum_risk <= status.allocated_budget + feasibility_tol);
            out.per_agent_risk[i] = std::move(status);

            union_bound += cum_risk;
            survival_prod *= std::clamp(1.0 - cum_risk, 0.0, 1.0);
        }

        out.expected_cost = total_cost;
        out.union_bound_risk = union_bound;
        out.independent_union_risk = 1.0 - survival_prod;
        out.feasible = (union_bound <= problem.epsilon_total + feasibility_tol);
        return out;
    }

    OraclePolicyEvaluation MultiAgentPolicyOracle::findReferenceOptimalPolicy(
        const MultiAgentProblemSpec& problem,
        const int grid_steps,
        const RiskAllocationStrategy risk_strategy,
        const double feasibility_tol
    ) {
        const size_t A = problem.active_actions.size();
        const int H = problem.horizon;
        OraclePolicyEvaluation best;
        best.expected_cost = std::numeric_limits<double>::infinity();
        best.feasible = false;

        if (A == 0 || H < 1) {
            return best;
        }

        auto consider = [&](const std::vector<double>& cand_gamma) {
            OraclePolicyEvaluation ev = evaluatePolicy(problem, cand_gamma, risk_strategy, feasibility_tol);
            if (!ev.feasible) return;
            if (!best.feasible || ev.expected_cost < best.expected_cost - 1e-12) {
                best = std::move(ev);
            }
        };

        // 1. All deterministic action sequences (A^H) when small (H <= 3)
        if (H <= 3) {
            uint64_t total_det = 1;
            for (int t = 0; t < H; ++t) total_det *= A;
            for (uint64_t code = 0; code < total_det; ++code) {
                std::vector<double> g(static_cast<size_t>(H) * A, 0.0);
                uint64_t tmp = code;
                for (int t = 0; t < H; ++t) {
                    const size_t a = static_cast<size_t>(tmp % A);
                    tmp /= A;
                    g[static_cast<size_t>(t) * A + a] = 1.0;
                }
                consider(g);
            }
        }

        // 2. For H == 1, exact analytical optimal LP solution over all vertices and pairwise mixtures!
        if (H == 1) {
            std::vector<double> cost_a(A, 0.0);
            std::vector<double> risk_a(A, 0.0);
            for (size_t a = 0; a < A; ++a) {
                std::vector<double> g(A, 0.0);
                g[a] = 1.0;
                auto ev = evaluatePolicy(problem, g, risk_strategy, feasibility_tol);
                cost_a[a] = ev.expected_cost;
                risk_a[a] = ev.union_bound_risk;
                consider(g);
            }
            for (size_t a1 = 0; a1 < A; ++a1) {
                for (size_t a2 = a1 + 1; a2 < A; ++a2) {
                    const double r1 = risk_a[a1];
                    const double r2 = risk_a[a2];
                    if (std::fabs(r1 - r2) > 1e-12) {
                        const double w1 = (problem.epsilon_total - r2) / (r1 - r2);
                        if (w1 >= 0.0 && w1 <= 1.0) {
                            std::vector<double> g(A, 0.0);
                            g[a1] = w1;
                            g[a2] = 1.0 - w1;
                            consider(g);
                        }
                    }
                }
            }
            return best;
        }

        // 3. For H == 2, also search pairwise mixtures at t=0 combined with deterministic t=1
        // and pairwise mixtures at t=1 combined with deterministic t=0
        if (H == 2) {
            const int steps = std::max(10, grid_steps);
            for (size_t a1 = 0; a1 < A; ++a1) {
                for (size_t a2 = a1 + 1; a2 < A; ++a2) {
                    for (size_t b_det = 0; b_det < A; ++b_det) {
                        for (int k = 1; k < steps; ++k) {
                            const double w = static_cast<double>(k) / static_cast<double>(steps);
                            std::vector<double> g1(2 * A, 0.0);
                            g1[a1] = w;
                            g1[a2] = 1.0 - w;
                            g1[A + b_det] = 1.0;
                            consider(g1);

                            std::vector<double> g2(2 * A, 0.0);
                            g2[b_det] = 1.0;
                            g2[A + a1] = w;
                            g2[A + a2] = 1.0 - w;
                            consider(g2);
                        }
                    }
                }
            }
        }

        return best;
    }

    // =========================================================================
    // MultiAgentCPOMDPBuilder
    // =========================================================================

    MultiAgentCPOMDPBuilder::MultiAgentCPOMDPBuilder(const MultiAgentDecisionConfig& config)
        : config_(config), response_model_(config.response_config) {}

    void MultiAgentCPOMDPBuilder::setConfig(const MultiAgentDecisionConfig& config) {
        config_ = config;
        response_model_.setConfig(config.response_config);
    }

    ActionMask MultiAgentCPOMDPBuilder::computeActionMask(
        const interaction::InteractionScene& scene,
        const std::vector<interaction::AgentKinematicState>& selected_agents
    ) const {
        if (!config_.auto_mask_actions) {
            ActionMask mask = config_.manual_action_mask;
            // Abort is always kept admissible as emergency fallback unless explicitly disabled by test
            return mask;
        }

        ActionMask mask;
        mask.allowed.fill(false);

        bool has_lead = false;
        bool has_adjacent = false;
        bool has_conflict = !scene.conflict_zones.empty();

        for (const auto& ag : selected_agents) {
            const auto ctx = response_model_.extractContext(scene, ag, 0.5);
            if (ctx.geometry == interaction::InteractionGeometry::LeadFollowing) {
                has_lead = true;
            } else if (ctx.geometry == interaction::InteractionGeometry::AdjacentMerge) {
                has_adjacent = true;
            } else if (ctx.geometry == interaction::InteractionGeometry::CrossingConflict ||
                       ctx.geometry == interaction::InteractionGeometry::OncomingConflict) {
                has_conflict = true;
            }
        }

        // Keep is always admissible for lane keeping / cruise
        mask.setAllowed(EgoBehavior::Keep, true);
        // Follow is admissible only when a lead vehicle is present
        mask.setAllowed(EgoBehavior::Follow, has_lead);
        // Yield and Proceed are admissible whenever an interaction/conflict/adjacent vehicle exists
        mask.setAllowed(EgoBehavior::Yield, has_lead || has_adjacent || has_conflict);
        mask.setAllowed(EgoBehavior::Proceed, has_adjacent || has_conflict);
        // Merge and Overtake require explicit corridor permission
        mask.setAllowed(EgoBehavior::Merge, config_.allow_merge_maneuver);
        mask.setAllowed(EgoBehavior::Overtake, config_.allow_overtake_maneuver && has_lead);
        // Abort is always admissible as emergency fallback
        mask.setAllowed(EgoBehavior::Abort, true);

        return mask;
    }

    MultiAgentProblemSpec MultiAgentCPOMDPBuilder::buildProblem(
        const interaction::InteractionScene& scene,
        const std::vector<interaction::AgentKinematicState>& selected_agents,
        const std::vector<interaction::AgentIntentBelief>& agent_beliefs,
        const std::vector<double>& agent_criticality_scores,
        const std::map<int64_t, double>& cooperativeness_priors
    ) const {
        MultiAgentProblemSpec spec;
        spec.timestamp = scene.timestamp;
        spec.horizon = std::max(1, config_.horizon);
        spec.discount = std::clamp(config_.discount, 1e-4, 1.0);
        spec.epsilon_total = std::clamp(config_.epsilon_total, 0.0, 1.0);

        const ActionMask mask = computeActionMask(scene, selected_agents);
        spec.active_actions = mask.activeActions();
        const size_t A = spec.active_actions.size();
        spec.ego_stage_cost.assign(A, 0.0);

        // Extract contexts for all selected agents once
        const size_t K = selected_agents.size();
        std::vector<interaction::InteractionContext> contexts;
        contexts.reserve(K);
        bool any_higher_priority_agent = false;
        for (size_t i = 0; i < K; ++i) {
            double coop = 0.5;
            auto it = cooperativeness_priors.find(selected_agents[i].id);
            if (it != cooperativeness_priors.end()) {
                coop = std::clamp(it->second, 0.0, 1.0);
            }
            auto ctx = response_model_.extractContext(scene, selected_agents[i], coop);
            if (ctx.agent_priority == interaction::TrafficPriority::AgentHasPriority) {
                any_higher_priority_agent = true;
            }
            contexts.push_back(ctx);
        }

        const auto& w = config_.cost_weights;

        // Ego-level Progress + Rule + Comfort stage costs (MinimizeCost)
        for (size_t a_idx = 0; a_idx < A; ++a_idx) {
            const EgoBehavior act = spec.active_actions[a_idx];
            double c_progress = 0.0;
            double c_rule = 0.0;
            double c_comfort = 0.0;

            switch (act) {
                case EgoBehavior::Proceed:
                    c_progress = 0.10;
                    c_comfort = 0.10;
                    c_rule = any_higher_priority_agent ? 0.65 : 0.05;
                    break;
                case EgoBehavior::Overtake:
                    c_progress = 0.08;
                    c_comfort = 0.35;
                    c_rule = any_higher_priority_agent ? 0.50 : 0.15;
                    break;
                case EgoBehavior::Keep:
                    c_progress = 0.18;
                    c_comfort = 0.05;
                    c_rule = 0.05;
                    break;
                case EgoBehavior::Merge:
                    c_progress = 0.15;
                    c_comfort = 0.25;
                    c_rule = any_higher_priority_agent ? 0.35 : 0.10;
                    break;
                case EgoBehavior::Follow:
                    c_progress = 0.45;
                    c_comfort = 0.12;
                    c_rule = 0.0;
                    break;
                case EgoBehavior::Yield:
                    c_progress = 0.95;
                    c_comfort = 0.30;
                    c_rule = 0.0;
                    break;
                case EgoBehavior::Abort:
                    c_progress = 1.85;
                    c_comfort = 0.95;
                    c_rule = 0.0;
                    break;
                case EgoBehavior::Count:
                    break;
            }

            spec.ego_stage_cost[a_idx] =
                w.w_progress * c_progress +
                w.w_rule * c_rule +
                w.w_comfort * c_comfort;
        }

        // Per-agent transition, step violation probability, and interaction + uncertainty cost
        spec.agents.reserve(K);
        const double ego_speed = scene.ego.speed().value_or(0.0);
        const double ego_len = scene.ego.length.value_or(4.5);

        for (size_t i = 0; i < K; ++i) {
            const auto& ag = selected_agents[i];
            const auto& ctx = contexts[i];

            AgentDecisionModelSpec ag_spec;
            ag_spec.agent_id = ag.id;
            ag_spec.criticality_weight = (i < agent_criticality_scores.size())
                ? std::max(0.05, agent_criticality_scores[i])
                : std::max(0.05, ctx.interaction_strength);

            if (i < agent_beliefs.size() && agent_beliefs[i].valid && agent_beliefs[i].isValidProbabilityVector()) {
                ag_spec.initial_belief = sanitizeBeliefVec(agent_beliefs[i].mode_probabilities);
            } else {
                ag_spec.initial_belief.assign(kModes, 1.0 / static_cast<double>(kModes));
            }

            const double entropy = normalizedShannonEntropy(ag_spec.initial_belief);
            const double ag_speed = ag.speed().value_or(0.0);
            const double ag_len = ag.length.value_or(4.5);

            // Physical exposure g in [0, 1] combining interaction strength, gap/distance, and closing speed
            double exposure = ctx.interaction_strength;
            if (ctx.geometry == interaction::InteractionGeometry::LeadFollowing) {
                const double net_gap = std::max(0.5, ctx.longitudinal_gap_m - 0.5 * (ego_len + ag_len));
                const double v_close = std::max(0.0, ego_speed - ag_speed);
                const double gap_term = std::clamp(1.0 - net_gap / 30.0, 0.05, 1.0);
                const double ttc_term = (v_close > 0.2)
                    ? std::clamp(1.0 - (net_gap / v_close) / 5.0, 0.0, 1.0)
                    : 0.0;
                exposure = std::clamp(std::max(exposure, 0.65 * gap_term + 0.35 * ttc_term), 0.05, 1.0);
            } else if (ctx.geometry == interaction::InteractionGeometry::AdjacentMerge) {
                const double lon_term = std::clamp(1.0 - std::fabs(ctx.longitudinal_gap_m) / 22.0, 0.05, 1.0);
                exposure = std::clamp(0.5 * exposure + 0.5 * lon_term, 0.05, 1.0);
            } else if (ctx.geometry == interaction::InteractionGeometry::CrossingConflict ||
                       ctx.geometry == interaction::InteractionGeometry::OncomingConflict) {
                const double cz_term = std::isfinite(ctx.dist_to_conflict_zone_m)
                    ? std::clamp(1.0 - ctx.dist_to_conflict_zone_m / 35.0, 0.08, 1.0)
                    : std::clamp(1.0 - ctx.distance_m / 45.0, 0.05, 1.0);
                exposure = std::clamp(std::max(exposure, cz_term), 0.08, 1.0);
            } else {
                exposure = std::clamp(exposure * 0.1, 0.0, 0.05);
            }

            ag_spec.transitions.resize(A);
            ag_spec.step_violation_prob.resize(A);
            ag_spec.interaction_cost.resize(A);

            for (size_t a_idx = 0; a_idx < A; ++a_idx) {
                const EgoBehavior act = spec.active_actions[a_idx];
                ag_spec.transitions[a_idx] = response_model_.computeTransition(
                    config_.step_dt_s, act, ctx
                );

                // Uncertainty risk aversion penalty for aggressive actions when intent entropy is high
                double unc_factor = 0.0;
                switch (act) {
                    case EgoBehavior::Overtake: unc_factor = 0.75; break;
                    case EgoBehavior::Proceed:  unc_factor = 0.55; break;
                    case EgoBehavior::Merge:    unc_factor = 0.45; break;
                    case EgoBehavior::Keep:     unc_factor = 0.25; break;
                    case EgoBehavior::Follow:   unc_factor = 0.08; break;
                    case EgoBehavior::Yield:    unc_factor = 0.02; break;
                    case EgoBehavior::Abort:    unc_factor = 0.00; break;
                    case EgoBehavior::Count:    unc_factor = 0.00; break;
                }
                const double c_uncertainty = w.w_uncertainty * entropy * exposure * unc_factor;

                for (size_t z_idx = 0; z_idx < kModes; ++z_idx) {
                    const auto z = static_cast<interaction::ManeuverMode>(z_idx);
                    double pv = 0.0001;
                    double c_inter = 0.0;

                    if (ctx.geometry == interaction::InteractionGeometry::LeadFollowing) {
                        const bool lead_braking = (z == interaction::ManeuverMode::Brake ||
                                                   z == interaction::ManeuverMode::Yield);
                        if (act == EgoBehavior::Keep || act == EgoBehavior::Proceed) {
                            pv = lead_braking ? (0.38 * exposure) : (0.006 * exposure);
                            c_inter = lead_braking ? (1.40 * exposure) : (0.05 * exposure);
                        } else if (act == EgoBehavior::Overtake) {
                            pv = lead_braking ? (0.28 * exposure) : (0.030 * exposure);
                            c_inter = lead_braking ? (0.90 * exposure) : (0.15 * exposure);
                        } else if (act == EgoBehavior::Follow) {
                            pv = lead_braking ? (0.012 * exposure) : (0.002 * exposure);
                            c_inter = lead_braking ? (0.12 * exposure) : (0.02 * exposure);
                        } else if (act == EgoBehavior::Yield) {
                            pv = 0.0015 * exposure;
                            c_inter = 0.04 * exposure;
                        } else if (act == EgoBehavior::Merge) {
                            pv = lead_braking ? (0.08 * exposure) : (0.025 * exposure);
                            c_inter = 0.25 * exposure;
                        } else { // Abort
                            pv = 0.0005 * exposure;
                            c_inter = 0.0;
                        }
                    } else if (ctx.geometry == interaction::InteractionGeometry::AdjacentMerge) {
                        const bool adj_merging = (z == interaction::ManeuverMode::Merge);
                        const bool adj_yielding = (z == interaction::ManeuverMode::Yield ||
                                                   z == interaction::ManeuverMode::Brake);
                        if (act == EgoBehavior::Keep || act == EgoBehavior::Proceed) {
                            pv = adj_merging ? (0.34 * exposure) : (adj_yielding ? 0.004 * exposure : 0.018 * exposure);
                            c_inter = adj_merging ? (1.35 * exposure) : (0.08 * exposure);
                        } else if (act == EgoBehavior::Merge) {
                            pv = adj_yielding ? (0.015 * exposure) : (0.30 * exposure);
                            c_inter = adj_yielding ? (0.10 * exposure) : (1.15 * exposure);
                        } else if (act == EgoBehavior::Overtake) {
                            pv = adj_merging ? (0.40 * exposure) : (0.05 * exposure);
                            c_inter = adj_merging ? (1.50 * exposure) : (0.30 * exposure);
                        } else if (act == EgoBehavior::Follow) {
                            pv = adj_merging ? (0.035 * exposure) : (0.004 * exposure);
                            c_inter = adj_merging ? (0.25 * exposure) : (0.05 * exposure);
                        } else if (act == EgoBehavior::Yield) {
                            pv = 0.002 * exposure;
                            c_inter = adj_merging ? (0.02 * exposure) : (0.10 * exposure);
                        } else { // Abort
                            pv = 0.0006 * exposure;
                            c_inter = 0.0;
                        }
                    } else if (ctx.geometry == interaction::InteractionGeometry::CrossingConflict ||
                               ctx.geometry == interaction::InteractionGeometry::OncomingConflict) {
                        const bool agent_yielding = (z == interaction::ManeuverMode::Yield ||
                                                     z == interaction::ManeuverMode::Brake);
                        const bool agent_assertive = (z == interaction::ManeuverMode::Accelerate ||
                                                      z == interaction::ManeuverMode::KeepLane ||
                                                      z == interaction::ManeuverMode::Turn);
                        if (act == EgoBehavior::Proceed || act == EgoBehavior::Keep || act == EgoBehavior::Overtake) {
                            pv = agent_yielding ? (0.010 * exposure)
                                                : (agent_assertive ? (0.42 * exposure) : (0.18 * exposure));
                            c_inter = agent_yielding ? (0.08 * exposure) : (1.50 * exposure);
                        } else if (act == EgoBehavior::Merge) {
                            pv = agent_yielding ? (0.015 * exposure) : (0.32 * exposure);
                            c_inter = agent_yielding ? (0.12 * exposure) : (1.20 * exposure);
                        } else if (act == EgoBehavior::Follow) {
                            pv = agent_yielding ? (0.006 * exposure) : (0.12 * exposure);
                            c_inter = agent_yielding ? (0.06 * exposure) : (0.50 * exposure);
                        } else if (act == EgoBehavior::Yield) {
                            pv = 0.0015 * exposure;
                            c_inter = agent_yielding ? (0.15 * exposure) : (0.03 * exposure);
                        } else { // Abort
                            pv = 0.0005 * exposure;
                            c_inter = 0.0;
                        }
                    } else {
                        // NonInteractive
                        pv = 0.0001;
                        c_inter = 0.0;
                    }

                    ag_spec.step_violation_prob[a_idx][z_idx] = std::clamp(pv, 0.0, 0.99);
                    ag_spec.interaction_cost[a_idx][z_idx] = w.w_interaction * c_inter + c_uncertainty;
                }
            }

            spec.agents.push_back(std::move(ag_spec));
        }

        return spec;
    }

    // =========================================================================
    // MultiAgentDecisionMPC
    // =========================================================================

    namespace {
        interaction::BayesianIntentConfig makeIntentConfig(const MultiAgentDecisionConfig& config) {
            interaction::BayesianIntentConfig ic;
            ic.response_model = config.response_config;
            return ic;
        }
    } // namespace

    MultiAgentDecisionMPC::MultiAgentDecisionMPC(const MultiAgentDecisionConfig& config)
        : config_(config),
          selector_(config.selection_config),
          intent_estimator_(makeIntentConfig(config)),
          factor_estimator_(config.factor_config),
          builder_(config) {}

    void MultiAgentDecisionMPC::setConfig(const MultiAgentDecisionConfig& config) {
        config_ = config;
        selector_.setConfig(config.selection_config);
        intent_estimator_.setConfig(makeIntentConfig(config));
        factor_estimator_.setConfig(config.factor_config);
        builder_.setConfig(config);
    }

    void MultiAgentDecisionMPC::reset() {
        intent_estimator_.reset();
        last_behavior_ = EgoBehavior::Keep;
        has_previous_step_ = false;
        last_gamma_.clear();
        last_active_actions_.clear();
        step_counter_ = 0;
    }

    void MultiAgentDecisionMPC::setAgentCooperativenessPrior(
        const int64_t agent_id,
        const double cooperativeness
    ) {
        cooperativeness_priors_[agent_id] = std::clamp(cooperativeness, 0.0, 1.0);
    }

    std::vector<double> MultiAgentDecisionMPC::remapAndShiftWarmStart(
        const std::vector<EgoBehavior>& target_actions,
        const int target_horizon,
        const std::vector<double>& prev_gamma,
        const std::vector<EgoBehavior>& prev_actions
    ) const {
        const size_t A_prev = prev_actions.size();
        const size_t A_tgt = target_actions.size();
        if (A_prev == 0 || A_tgt == 0 || target_horizon < 1) {
            return {};
        }
        if (prev_gamma.empty() || prev_gamma.size() % A_prev != 0) {
            return {};
        }
        const int H_prev = static_cast<int>(prev_gamma.size() / A_prev);
        if (H_prev < 1) return {};

        // Shift forward by 1 step in the previous action basis
        const std::vector<double> shifted_prev = shiftPolicyForWarmStart(prev_gamma, H_prev, A_prev, true);

        // Map onto current step's active action set (handling masked/unmasked changes cleanly)
        std::vector<double> out(static_cast<size_t>(target_horizon) * A_tgt, 0.0);
        for (int t = 0; t < target_horizon; ++t) {
            const int t_src = std::min(t, H_prev - 1);
            double row_sum = 0.0;
            for (size_t a_tgt = 0; a_tgt < A_tgt; ++a_tgt) {
                double p = 0.0;
                for (size_t a_prev = 0; a_prev < A_prev; ++a_prev) {
                    if (prev_actions[a_prev] == target_actions[a_tgt]) {
                        p = shifted_prev[static_cast<size_t>(t_src) * A_prev + a_prev];
                        break;
                    }
                }
                // Keep slightly interior for IPOPT / SLSQP numerical smoothness
                const double val = std::max(1e-4, p);
                out[static_cast<size_t>(t) * A_tgt + a_tgt] = val;
                row_sum += val;
            }
            if (row_sum > 0.0) {
                for (size_t a_tgt = 0; a_tgt < A_tgt; ++a_tgt) {
                    out[static_cast<size_t>(t) * A_tgt + a_tgt] /= row_sum;
                }
            } else {
                for (size_t a_tgt = 0; a_tgt < A_tgt; ++a_tgt) {
                    out[static_cast<size_t>(t) * A_tgt + a_tgt] = 1.0 / static_cast<double>(A_tgt);
                }
            }
        }
        return out;
    }

    EgoBehavior MultiAgentDecisionMPC::selectSafeFallbackBehavior(
        const std::vector<EgoBehavior>& active_actions
    ) const {
        auto has = [&](const EgoBehavior b) {
            return std::find(active_actions.begin(), active_actions.end(), b) != active_actions.end();
        };
        if (has(EgoBehavior::Abort))  return EgoBehavior::Abort;
        if (has(EgoBehavior::Yield))  return EgoBehavior::Yield;
        if (has(EgoBehavior::Follow)) return EgoBehavior::Follow;
        if (!active_actions.empty())  return active_actions.front();
        return EgoBehavior::Abort;
    }

    DecisionResult MultiAgentDecisionMPC::solveProblem(
        const MultiAgentProblemSpec& problem,
        const std::vector<double>& warm_start_gamma,
        const std::vector<EgoBehavior>& warm_start_actions
    ) {
        const auto t_cycle_start = std::chrono::steady_clock::now();
        DecisionResult res;
        res.timestamp = problem.timestamp;
        res.backend = config_.solver_backend;
        res.active_actions = problem.active_actions;
        res.step0_action_probs.fill(0.0);
        res.risk_report.epsilon_total = problem.epsilon_total;

        std::string validation_err;
        if (!isValidProblemSpec(problem, validation_err)) {
            res.fallback_triggered = true;
            res.fallback_reason = problem.active_actions.empty()
                ? FallbackReason::NoActiveActions
                : FallbackReason::InvalidScene;
            res.behavior = selectSafeFallbackBehavior(problem.active_actions);
            res.solver_status_label = "InvalidInput";
            res.message = validation_err;
            res.total_cycle_time_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t_cycle_start
            ).count();
            return res;
        }

        const size_t A = problem.active_actions.size();
        const size_t K = problem.agents.size();
        const int H = problem.horizon;

        // Build block-diagonal SparseModel (S = max(1, 7*K))
        Belief belief;
        const SparseModel model = buildBlockDiagonalSparseModel(problem, belief);

        // Exact Union Bound mapping: V_model = (1/K) * sum_i P(C_i) <= epsilon_total / K
        const double k_denom = static_cast<double>(std::max<size_t>(1, K));
        const double eps_solver = problem.epsilon_total / k_denom;
        const double solver_feas_tol = config_.feasibility_tol / k_denom;

        // Prepare optional warm-start
        std::vector<double> init_gamma;
        if (config_.enable_warm_start) {
            if (!warm_start_gamma.empty() && !warm_start_actions.empty()) {
                init_gamma = remapAndShiftWarmStart(problem.active_actions, H, warm_start_gamma, warm_start_actions);
            } else if (!warm_start_gamma.empty() && warm_start_gamma.size() == static_cast<size_t>(H) * A) {
                init_gamma = warm_start_gamma;
            }
        }
        res.used_warm_start = !init_gamma.empty();

        // Dispatch to audited M0/M0.5 NLOPT or IPOPT backend
        SolveResult sr;
        const bool use_multistart = config_.enable_multi_start && H >= 2 && config_.multi_start_count > 1;
        if (config_.solver_backend == SolverBackend::NLOPT) {
            POMDPSolver_NLOPT solver(H, eps_solver, ObjectiveSense::MinimizeCost);
            solver.setFtolAbs(1e-9);
            solver.setXtolRel(1e-9);
            solver.setMaxEvaluations(config_.max_solver_evals);
            solver.setMaxTime(config_.max_solve_time_sec);
            solver.setFeasibilityTolerance(solver_feas_tol);
            sr = use_multistart
                ? solver.solveStepMultiStart(model, belief, init_gamma, config_.multi_start_count)
                : solver.solveStep(model, belief, init_gamma);
        } else {
            POMDPSolver_IPOPT solver(H, eps_solver, ObjectiveSense::MinimizeCost);
            solver.setTolerance(1e-8);
            solver.setMaxIterations(std::min(config_.max_solver_evals, 3000));
            solver.setMaxCpuTime(config_.max_solve_time_sec);
            solver.setPrintLevel(0);
            solver.setFeasibilityTolerance(solver_feas_tol);
            sr = use_multistart
                ? solver.solveStepMultiStart(model, belief, init_gamma, config_.multi_start_count)
                : solver.solveStep(model, belief, init_gamma);
        }

        res.solve_time_ms = sr.solve_time_sec * 1000.0;
        res.solver_iterations = sr.iterations;
        res.solver_evals = sr.objective_evals;
        res.solver_converged = sr.converged;
        res.max_simplex_residual = sr.max_simplex_residual;
        res.max_bound_violation = sr.max_bound_violation;
        res.solver_status_label = toString(sr.status);
        res.message = sr.message;

        // Helper to trigger explicit, auditable fallback without relaxing constraints
        auto applyFallback = [&](const FallbackReason reason, const std::string& msg) {
            res.fallback_triggered = true;
            res.fallback_reason = reason;
            res.feasible = false;
            res.behavior = selectSafeFallbackBehavior(problem.active_actions);
            res.message = msg;

            // Evaluate the fallback behavior honestly with the independent oracle
            size_t fb_idx = 0;
            for (size_t a = 0; a < A; ++a) {
                if (problem.active_actions[a] == res.behavior) {
                    fb_idx = a;
                    break;
                }
            }
            const auto fb_gamma = makeConstantPolicy(H, A, fb_idx);
            const auto fb_eval = MultiAgentPolicyOracle::evaluatePolicy(
                problem, fb_gamma, config_.risk_strategy, config_.feasibility_tol
            );
            res.expected_cost = fb_eval.expected_cost;
            res.extracted_action_risk = fb_eval.union_bound_risk;
            res.policy_expected_risk = fb_eval.union_bound_risk;
            res.risk_report.epsilon_total = problem.epsilon_total;
            res.risk_report.union_bound_risk = fb_eval.union_bound_risk;
            res.risk_report.independent_union_risk = fb_eval.independent_union_risk;
            res.risk_report.constraint_residual = fb_eval.union_bound_risk - problem.epsilon_total;
            res.risk_report.union_bound_satisfied = fb_eval.feasible;
            res.risk_report.per_agent = fb_eval.per_agent_risk;
            double bsum = 0.0;
            bool all_ok = true;
            for (const auto& ar : fb_eval.per_agent_risk) {
                bsum += ar.allocated_budget;
                if (!ar.within_individual_budget) all_ok = false;
            }
            res.risk_report.allocated_budget_sum = bsum;
            res.risk_report.all_individual_budgets_satisfied = all_ok;
            res.step0_action_probs.fill(0.0);
            res.step0_action_probs[static_cast<size_t>(res.behavior)] = 1.0;

            res.total_cycle_time_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t_cycle_start
            ).count();
            return res;
        };

        if (!sr.isUsable() || sr.gamma.size() != static_cast<size_t>(H) * A) {
            return applyFallback(
                mapSolverStatusToFallback(sr.status),
                "Solver returned unusable status (" + std::string(toString(sr.status)) + "): " + sr.message
            );
        }

        // Independent exact verification of solver policy via MultiAgentPolicyOracle
        const OraclePolicyEvaluation pol_eval = MultiAgentPolicyOracle::evaluatePolicy(
            problem, sr.gamma, config_.risk_strategy, config_.feasibility_tol
        );

        res.gamma_policy = sr.gamma;
        res.expected_cost = pol_eval.expected_cost;
        res.policy_expected_risk = pol_eval.union_bound_risk;

        res.risk_report.epsilon_total = problem.epsilon_total;
        res.risk_report.union_bound_risk = pol_eval.union_bound_risk;
        res.risk_report.independent_union_risk = pol_eval.independent_union_risk;
        res.risk_report.constraint_residual = pol_eval.union_bound_risk - problem.epsilon_total;
        res.risk_report.union_bound_satisfied = pol_eval.feasible;
        res.risk_report.per_agent = pol_eval.per_agent_risk;

        double budget_sum = 0.0;
        bool all_ind_ok = true;
        for (const auto& ar : pol_eval.per_agent_risk) {
            budget_sum += ar.allocated_budget;
            if (!ar.within_individual_budget) all_ind_ok = false;
        }
        res.risk_report.allocated_budget_sum = budget_sum;
        res.risk_report.all_individual_budgets_satisfied = all_ind_ok;

        if (!pol_eval.feasible || (config_.enforce_per_agent_budget && !all_ind_ok)) {
            return applyFallback(
                FallbackReason::RiskVerificationFailed,
                "Independent risk verification failed: union_bound_risk=" +
                std::to_string(pol_eval.union_bound_risk) +
                " > epsilon_total=" + std::to_string(problem.epsilon_total)
            );
        }

        // Populate step-0 probability vector mapped onto full 7-behavior space (masked actions remain 0)
        for (size_t a = 0; a < A; ++a) {
            res.step0_action_probs[static_cast<size_t>(problem.active_actions[a])] = sr.gamma[a];
        }

        // Extract executable EgoBehavior according to explicit ActionExtractionMode
        auto findArgmaxAction = [&]() {
            size_t best_a = 0;
            double best_p = sr.gamma[0];
            for (size_t a = 1; a < A; ++a) {
                const double p = sr.gamma[a];
                if (p > best_p + 1e-9 ||
                    (std::fabs(p - best_p) <= 1e-9 &&
                     behaviorSafetyRank(problem.active_actions[a]) >
                     behaviorSafetyRank(problem.active_actions[best_a]))) {
                    best_p = p;
                    best_a = a;
                }
            }
            return best_a;
        };

        size_t chosen_idx = 0;
        double chosen_det_risk = pol_eval.union_bound_risk;

        if (config_.extraction_mode == ActionExtractionMode::DeterministicArgmax) {
            chosen_idx = findArgmaxAction();
            const auto det_gamma = makeStep0DeterministicPolicy(sr.gamma, H, A, chosen_idx);
            chosen_det_risk = MultiAgentPolicyOracle::evaluatePolicy(
                problem, det_gamma, config_.risk_strategy, config_.feasibility_tol
            ).union_bound_risk;
        } else if (config_.extraction_mode == ActionExtractionMode::RiskSafeDeterministic) {
            const size_t argmax_idx = findArgmaxAction();
            const auto argmax_det = makeStep0DeterministicPolicy(sr.gamma, H, A, argmax_idx);
            const auto argmax_eval = MultiAgentPolicyOracle::evaluatePolicy(
                problem, argmax_det, config_.risk_strategy, config_.feasibility_tol
            );
            if (argmax_eval.feasible) {
                chosen_idx = argmax_idx;
                chosen_det_risk = argmax_eval.union_bound_risk;
            } else {
                // Optimal policy is mixed on the active chance constraint boundary;
                // select lowest-cost single action whose deterministic execution remains feasible.
                bool found_safe = false;
                double best_safe_cost = std::numeric_limits<double>::infinity();
                for (size_t a = 0; a < A; ++a) {
                    const auto cand_det = makeStep0DeterministicPolicy(sr.gamma, H, A, a);
                    const auto cand_eval = MultiAgentPolicyOracle::evaluatePolicy(
                        problem, cand_det, config_.risk_strategy, config_.feasibility_tol
                    );
                    if (cand_eval.feasible && cand_eval.expected_cost < best_safe_cost - 1e-12) {
                        best_safe_cost = cand_eval.expected_cost;
                        chosen_idx = a;
                        chosen_det_risk = cand_eval.union_bound_risk;
                        found_safe = true;
                    }
                }
                if (!found_safe) {
                    for (size_t a = 0; a < A; ++a) {
                        const auto cand_const = makeConstantPolicy(H, A, a);
                        const auto cand_eval = MultiAgentPolicyOracle::evaluatePolicy(
                            problem, cand_const, config_.risk_strategy, config_.feasibility_tol
                        );
                        if (cand_eval.feasible && cand_eval.expected_cost < best_safe_cost - 1e-12) {
                            best_safe_cost = cand_eval.expected_cost;
                            chosen_idx = a;
                            chosen_det_risk = cand_eval.union_bound_risk;
                            found_safe = true;
                        }
                    }
                }
                if (!found_safe) {
                    return applyFallback(
                        FallbackReason::RiskVerificationFailed,
                        "No deterministic step-0 action satisfies epsilon_total under RiskSafeDeterministic extraction"
                    );
                }
            }
        } else { // StochasticSeededSample
            std::mt19937_64 rng(config_.stochastic_seed + step_counter_);
            std::uniform_real_distribution<double> u01(0.0, 1.0);
            const double draw = u01(rng);
            double cdf = 0.0;
            chosen_idx = A - 1;
            for (size_t a = 0; a < A; ++a) {
                cdf += std::max(0.0, sr.gamma[a]);
                if (draw <= cdf) {
                    chosen_idx = a;
                    break;
                }
            }
            const auto det_gamma = makeStep0DeterministicPolicy(sr.gamma, H, A, chosen_idx);
            chosen_det_risk = MultiAgentPolicyOracle::evaluatePolicy(
                problem, det_gamma, config_.risk_strategy, config_.feasibility_tol
            ).union_bound_risk;
        }

        res.behavior = problem.active_actions[chosen_idx];
        res.extracted_action_risk = chosen_det_risk;
        res.feasible = true;
        res.fallback_triggered = false;
        res.fallback_reason = FallbackReason::None;
        res.total_cycle_time_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t_cycle_start
        ).count();
        ++step_counter_;
        return res;
    }

    DecisionResult MultiAgentDecisionMPC::planWithBeliefs(
        const interaction::InteractionScene& scene,
        const std::vector<interaction::AgentKinematicState>& selected_agents,
        const std::vector<interaction::AgentIntentBelief>& agent_beliefs,
        const std::vector<double>& criticality_scores
    ) {
        if (!isEgoStateValid(scene)) {
            DecisionResult res;
            res.timestamp = scene.timestamp;
            res.backend = config_.solver_backend;
            res.behavior = EgoBehavior::Abort;
            res.fallback_triggered = true;
            res.fallback_reason = FallbackReason::InvalidScene;
            res.solver_status_label = "InvalidInput";
            res.message = "Invalid ego kinematic state in InteractionScene";
            return res;
        }

        // Run M3 factorized belief inference over the provided unary beliefs & sparse graph
        const auto graph = factor_estimator_.buildInteractionGraph(scene, selected_agents, agent_beliefs);
        const auto factor_res = factor_estimator_.infer(graph);

        const auto problem = builder_.buildProblem(
            scene, selected_agents, factor_res.marginals, criticality_scores, cooperativeness_priors_
        );

        DecisionResult res = solveProblem(
            problem,
            config_.enable_warm_start ? last_gamma_ : std::vector<double>{},
            config_.enable_warm_start ? last_active_actions_ : std::vector<EgoBehavior>{}
        );

        res.belief_stats = factor_res.stats;
        res.agent_beliefs = factor_res.marginals;
        res.selected_agent_ids.reserve(selected_agents.size());
        for (const auto& ag : selected_agents) {
            res.selected_agent_ids.push_back(ag.id);
        }

        if (res.feasible && !res.gamma_policy.empty()) {
            last_gamma_ = res.gamma_policy;
            last_active_actions_ = res.active_actions;
        }
        last_behavior_ = res.behavior;
        has_previous_step_ = true;
        return res;
    }

    DecisionResult MultiAgentDecisionMPC::step(const interaction::InteractionScene& scene) {
        const auto t_start = std::chrono::steady_clock::now();

        if (!isEgoStateValid(scene)) {
            DecisionResult res;
            res.timestamp = scene.timestamp;
            res.backend = config_.solver_backend;
            res.behavior = EgoBehavior::Abort;
            res.fallback_triggered = true;
            res.fallback_reason = FallbackReason::InvalidScene;
            res.solver_status_label = "InvalidInput";
            res.message = "Invalid ego kinematic state in InteractionScene";
            res.total_cycle_time_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t_start
            ).count();
            return res;
        }

        // 1. M1: Select Top-K key interactive agents
        const auto sel = selector_.select(scene);

        // Build criticality lookup for selected agents
        std::vector<double> crit_scores;
        crit_scores.reserve(sel.selected_agents.size());
        for (const auto& ag : sel.selected_agents) {
            double sc = 1.0;
            for (const auto& s : sel.all_scores) {
                if (s.agent_id == ag.id) {
                    sc = std::max(0.05, s.total_score);
                    break;
                }
            }
            crit_scores.push_back(sc);
        }

        // 2. M1 + M2: Update per-agent Bayesian beliefs conditioned on previous executed ego behavior
        const EgoBehavior prev_action = has_previous_step_ ? last_behavior_ : EgoBehavior::Keep;
        std::vector<interaction::AgentIntentBelief> unary_beliefs;
        unary_beliefs.reserve(sel.selected_agents.size());
        for (const auto& ag : sel.selected_agents) {
            double coop = 0.5;
            auto it = cooperativeness_priors_.find(ag.id);
            if (it != cooperativeness_priors_.end()) {
                coop = it->second;
            }
            unary_beliefs.push_back(intent_estimator_.updateAgent(scene, ag.id, prev_action, coop));
        }

        // 3. M3 + M4: Factorized Belief + Multi-Agent C-POMDP solve + Risk verification + Extraction
        DecisionResult res = planWithBeliefs(scene, sel.selected_agents, unary_beliefs, crit_scores);
        res.total_cycle_time_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t_start
        ).count();
        return res;
    }

} // namespace MPC_POMDP::decision
