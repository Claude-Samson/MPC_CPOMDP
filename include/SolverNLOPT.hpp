#ifndef MPC_POMDP_SOLVER_HEADER_FILE
#define MPC_POMDP_SOLVER_HEADER_FILE

#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include <nlopt.hpp>

#include "CPOMDPObjective.hpp"
#include "Model.hpp"
#include "SolverTypes.hpp"
#include "utilities/Seeder.hpp"
#include "utilities/Utils.hpp"

namespace MPC_POMDP {

	/**
	 * @brief C-POMDP MPC solver backed by NLOPT (LD_SLSQP).
	 *
	 * Optimizes open-loop per-step action distributions gamma_0 .. gamma_{H-1}
	 * subject to per-step simplex normalization constraints and a cumulative
	 * first-hitting chance constraint over predicted steps t = 1 .. H.
	 *
	 * Supports explicit ObjectiveSense (default MinimizeCost for backward compatibility
	 * with historical POMDP files in input/) and structured SolveResult reporting.
	 */
	class POMDPSolver_NLOPT {
		public:
			explicit POMDPSolver_NLOPT(
				int h,
				double e,
				ObjectiveSense sense = ObjectiveSense::MinimizeCost
			);

			void setHorizon(int h);
			int getHorizon() const;

			void setEpsilon(double e);
			double getEpsilon() const;

			void setObjectiveSense(ObjectiveSense sense);
			ObjectiveSense getObjectiveSense() const;

			void setFtolAbs(double ftol_abs);
			double getFtolAbs() const;

			void setXtolRel(double xtol_rel);
			double getXtolRel() const;

			void setMaxEvaluations(int max_eval);
			int getMaxEvaluations() const;

			void setMaxTime(double max_time_sec);
			double getMaxTime() const;

			void setFeasibilityTolerance(double tol);
			double getFeasibilityTolerance() const;

			void setEnableWarmStart(bool enable) { enable_warm_start_ = enable; }
			bool getEnableWarmStart() const { return enable_warm_start_; }

			/**
			 * @brief Solves a single MPC optimization step for the given model and belief.
			 */
			template<typename M, typename B>
			SolveResult solveStep(const M& model, const B& belief) const;

			/**
			 * @brief Solves a single MPC optimization step with an optional warm-start policy guess.
			 */
			template<typename M, typename B>
			SolveResult solveStep(
				const M& model,
				const B& belief,
				const std::vector<double>& initial_gamma
			) const;

			/**
			 * @brief Deterministic multi-start optimization for non-convex H >= 2 models.
			 */
			template<typename M, typename B>
			SolveResult solveStepMultiStart(
				const M& model,
				const B& belief,
				const std::vector<double>& warm_start_gamma = {},
				int max_starts = 4
			) const;

			/**
			 * @brief Rolling-horizon episode execution (backward-compatible entry point).
			 *
			 * Halts cleanly if solveStep fails or returns an unusable policy instead of
			 * sampling from uninitialized or infeasible gamma.
			 */
			template<typename M, typename B>
			void operator()(const M& model, size_t init_state, B& belief);

			const SolveResult& getLastStepResult() const { return last_step_result_; }
			bool getLastEpisodeSucceeded() const { return last_episode_succeeded_; }

		private:
			size_t S = 0, A = 0, O = 0;
			int horizon_ = 1;
			double epsilon_ = 0.05;
			ObjectiveSense sense_ = ObjectiveSense::MinimizeCost;
			double ftol_abs_ = 1e-8;
			double xtol_rel_ = 1e-8;
			int max_eval_ = 2000;
			double max_time_ = 0.0;
			double feasibility_tol_ = 1e-5;
			bool enable_warm_start_ = true;

			SolveResult last_step_result_;
			bool last_episode_succeeded_ = false;

			mutable RandomEngine rand_;

			template<typename M>
			struct OptimizerData {
				const M& model;
				Belief belief;
				double epsilon;
				int horizon;
				ObjectiveSense sense;
				int obj_evals;
				bool numerical_error;
				ObjectiveWorkspace ws;
			};

			template<typename M>
			struct EqConData {
				const M& model;
				int horizon;
				int N;
			};

			template<typename M>
			static double cost(const std::vector<double>& gamma, std::vector<double>& grad, void* fdata);

			template<typename M>
			static double ineq_con(const std::vector<double>& gamma, std::vector<double>& grad, void* cdata);

			template<typename M>
			static double eq_con(const std::vector<double>& gamma, std::vector<double>& grad, void* cdata);

			template<typename M>
			static void eq_con_vec(unsigned int m, double* result, unsigned int n, const double* gamma, double* grad, void* cdata);

			template<typename M>
			static void ineq_con_vec(unsigned int m, double* result, unsigned int n, const double* gamma, double* grad, void* cdata);

			template<typename M>
			static void ineq_con_vec_2(unsigned int m, double* result, unsigned int n, const double* gamma, double* grad, void* cdata);
	};

	template<typename M, typename B>
	SolveResult POMDPSolver_NLOPT::solveStep(const M& model, const B& belief) const {
		return solveStep(model, belief, {});
	}

	template<typename M, typename B>
	SolveResult POMDPSolver_NLOPT::solveStep(
		const M& model,
		const B& belief,
		const std::vector<double>& initial_gamma
	) const {
		SolveResult res;
		const auto t_start = std::chrono::steady_clock::now();

		const size_t model_S = model.getS();
		const size_t model_A = model.getA();
		if (model_S == 0 || model_A == 0 || !isValidBelief(belief, model_S)) {
			res.status = SolverStatus::InvalidInput;
			res.message = "Invalid model dimensions or belief vector";
			return res;
		}

		const Belief dense_belief = toDenseBelief(belief);
		const size_t n = static_cast<size_t>(horizon_) * model_A;

		OptimizerData<M> OD{model, dense_belief, epsilon_, horizon_, sense_, 0, false, ObjectiveWorkspace{}};
		OD.ws.prepare(model_S, model_A, horizon_, model.getDiscount());
		OD.ws.prepareViolationCache(model);
		EqConData<M> eqcon_data{model, horizon_, 0};

		nlopt::opt opt(nlopt::LD_SLSQP, static_cast<unsigned int>(n));
		opt.set_min_objective(cost<M>, &OD);
		opt.add_inequality_constraint(ineq_con<M>, &OD, 1e-8);

		opt.set_lower_bounds(0.0);
		opt.set_upper_bounds(1.0);

		std::vector<double> eq_tol(static_cast<size_t>(horizon_), 1e-8);
		opt.add_equality_mconstraint(eq_con_vec<M>, &eqcon_data, eq_tol);

		opt.set_ftol_abs(ftol_abs_);
		opt.set_xtol_rel(xtol_rel_);
		if (max_eval_ > 0) {
			opt.set_maxeval(max_eval_);
		}
		if (max_time_ > 0.0) {
			opt.set_maxtime(max_time_);
		}

		std::vector<double> gamma;
		if (initial_gamma.empty() || !sanitizeInitialPolicy(initial_gamma, horizon_, model_A, gamma)) {
			gamma.assign(n, 1.0 / static_cast<double>(model_A));
		}
		double opt_val = 0.0;
		nlopt::result nlopt_status = nlopt::FAILURE;
		bool threw_roundoff = false;
		bool threw_exception = false;
		std::string exc_msg;

		try {
			nlopt_status = opt.optimize(gamma, opt_val);
		} catch (const nlopt::roundoff_limited& e) {
			threw_roundoff = true;
			nlopt_status = nlopt::ROUNDOFF_LIMITED;
			exc_msg = e.what();
		} catch (const std::exception& e) {
			threw_exception = true;
			exc_msg = e.what();
		}

		const auto t_end = std::chrono::steady_clock::now();
		res.solve_time_sec = std::chrono::duration<double>(t_end - t_start).count();
		res.raw_status = static_cast<int>(nlopt_status);
		res.objective_evals = OD.obj_evals;
		res.iterations = OD.obj_evals;

		if (OD.numerical_error || !isFiniteArray(gamma.data(), n)) {
			res.status = SolverStatus::NumericalError;
			res.message = exc_msg.empty() ? "Non-finite value during NLOPT optimization" : exc_msg;
			return res;
		}

		if (threw_exception && !threw_roundoff) {
			res.status = SolverStatus::Failed;
			res.message = "NLOPT exception: " + exc_msg;
			return res;
		}

		double true_obj = 0.0;
		double true_vio = 0.0;
		const bool obj_ok = evaluateObjectiveAndGrad(model, dense_belief, horizon_, gamma.data(), true_obj, nullptr, OD.ws);
		const bool vio_ok = evaluateViolationAndGrad(model, dense_belief, horizon_, gamma.data(), true_vio, nullptr, OD.ws);
		if (!obj_ok || !vio_ok) {
			res.status = SolverStatus::NumericalError;
			res.message = "Non-finite objective or constraint evaluation on returned iterate";
			return res;
		}

		double max_simplex_res = 0.0;
		double max_bound_viol = 0.0;
		computePolicyResiduals(gamma.data(), horizon_, model_A, max_simplex_res, max_bound_viol);

		res.objective_value = true_obj;
		res.violation_probability = true_vio;
		res.max_simplex_residual = max_simplex_res;
		res.max_bound_violation = max_bound_viol;
		res.feasible = (max_simplex_res <= feasibility_tol_) &&
		               (max_bound_viol <= feasibility_tol_) &&
		               (true_vio <= epsilon_ + feasibility_tol_);

		if (nlopt_status == nlopt::MAXTIME_REACHED) {
			res.status = SolverStatus::Timeout;
			res.message = "NLOPT_MAXTIME_REACHED";
		} else if (nlopt_status == nlopt::MAXEVAL_REACHED) {
			res.converged = false;
			if (res.feasible) {
				res.status = SolverStatus::FeasibleNotConverged;
				res.message = "NLOPT_MAXEVAL_REACHED (feasible)";
				res.gamma = std::move(gamma);
			} else {
				res.status = SolverStatus::Infeasible;
				res.message = "NLOPT_MAXEVAL_REACHED (infeasible)";
			}
		} else if (threw_roundoff || nlopt_status == nlopt::ROUNDOFF_LIMITED) {
			res.converged = false;
			if (res.feasible) {
				res.status = SolverStatus::FeasibleNotConverged;
				res.message = "NLOPT_ROUNDOFF_LIMITED (feasible)";
				res.gamma = std::move(gamma);
			} else {
				res.status = SolverStatus::Infeasible;
				res.message = "NLOPT_ROUNDOFF_LIMITED (infeasible)";
			}
		} else if (nlopt_status > 0) {
			res.converged = true;
			if (res.feasible) {
				res.status = SolverStatus::Success;
				res.message = "NLOPT_SUCCESS";
				res.gamma = std::move(gamma);
			} else {
				res.status = SolverStatus::Infeasible;
				res.message = "NLOPT returned positive status but iterate violates constraints";
			}
		} else {
			res.status = res.feasible ? SolverStatus::Failed : SolverStatus::Infeasible;
			res.message = "NLOPT failed with code " + std::to_string(static_cast<int>(nlopt_status));
		}

		return res;
	}

	template<typename M, typename B>
	SolveResult POMDPSolver_NLOPT::solveStepMultiStart(
		const M& model,
		const B& belief,
		const std::vector<double>& warm_start_gamma,
		const int max_starts
	) const {
		const size_t model_S = model.getS();
		const size_t model_A = model.getA();
		if (model_S == 0 || model_A == 0 || !isValidBelief(belief, model_S)) {
			SolveResult bad;
			bad.status = SolverStatus::InvalidInput;
			bad.message = "Invalid model dimensions or belief vector";
			return bad;
		}

		const auto t_total_start = std::chrono::steady_clock::now();
		const Belief dense_belief = toDenseBelief(belief);
		const auto seeds = buildDeterministicMultiStartSeeds(
			model, dense_belief, horizon_, sense_, warm_start_gamma, max_starts
		);

		SolveResult best;
		SolveResult last_failure;
		int total_iters = 0;
		int total_evals = 0;
		int ran = 0;

		for (const auto& seed : seeds) {
			SolveResult cand = solveStep(model, dense_belief, seed);
			++ran;
			total_iters += cand.iterations;
			total_evals += cand.objective_evals;

			if (isBetterSolveResult(cand, best, sense_)) {
				best = std::move(cand);
			} else if (!best.isUsable()) {
				last_failure = std::move(cand);
			}

			if (max_time_ > 0.0) {
				const double elapsed = std::chrono::duration<double>(
					std::chrono::steady_clock::now() - t_total_start
				).count();
				if (elapsed >= max_time_) {
					break;
				}
			}
		}

		SolveResult& out = best.isUsable() ? best : last_failure;
		out.iterations = total_iters;
		out.objective_evals = total_evals;
		out.starts_evaluated = ran;
		out.solve_time_sec = std::chrono::duration<double>(
			std::chrono::steady_clock::now() - t_total_start
		).count();
		return out;
	}

	template<typename M, typename B>
	void POMDPSolver_NLOPT::operator()(const M& model, const size_t init_state, B& belief) {
		S = model.getS();
		A = model.getA();
		O = model.getO();
		last_episode_succeeded_ = false;
		last_step_result_ = SolveResult{};

		std::ofstream ofs, ofs_time;
		ofs.open("results.POMDP", std::ofstream::out | std::ofstream::trunc);
		ofs_time.open("opt_time_res.POMDP", std::ofstream::out | std::ofstream::app);

		int timestep = 0;
		size_t curr_state = init_state;
		double tot_cost = 0.0;
		std::vector<double> warm_gamma;

		while (!model.isTermination(curr_state)) {
			last_step_result_ = enable_warm_start_
				? solveStep(model, belief, warm_gamma)
				: solveStep(model, belief);

			std::cout << "Step: " << timestep << std::endl;
			std::cout << "Status: " << toString(last_step_result_.status)
			          << " (" << last_step_result_.message << ")" << std::endl;
			std::cout << "Computational time for this step is : " << last_step_result_.solve_time_sec << std::endl;
			ofs_time << last_step_result_.solve_time_sec << std::endl;

			if (!last_step_result_.isUsable()) {
				std::cerr << "NLOPT solve failed at step " << timestep
				          << " with status " << toString(last_step_result_.status)
				          << ": " << last_step_result_.message << std::endl;
				ofs << "Step: " << timestep << " FAILED (" << toString(last_step_result_.status) << ")" << std::endl;
				ofs.close();
				ofs_time.close();
				return;
			}

			const std::vector<double>& gamma = last_step_result_.gamma;
			if (enable_warm_start_) {
				warm_gamma = shiftPolicyForWarmStart(gamma, horizon_, A, true);
			}
			const double cost_temp = last_step_result_.objective_value;

			ofs << "Step: " << timestep << std::endl;
			ofs << "Cost: " << cost_temp << std::endl;
			for (size_t i = 0; i < static_cast<size_t>(horizon_) * A; ++i) {
				ofs << gamma[i] << " ";
			}
			ofs << std::endl;

			tot_cost += cost_temp;

			const size_t action = sampleProbability(A, gamma, rand_);
			const std::tuple<size_t, size_t, double> SOR = model.propagateSOR(curr_state, action);

			B belief_temp(static_cast<Eigen::Index>(S));
			const BeliefUpdateStatus b_status = tryUpdateBelief(model, belief, action, std::get<1>(SOR), &belief_temp);
			if (b_status != BeliefUpdateStatus::Success) {
				std::cerr << "Belief update failed at step " << timestep
				          << " (zero-likelihood or invalid observation)" << std::endl;
				ofs.close();
				ofs_time.close();
				return;
			}
			belief = std::move(belief_temp);

			ofs << "A: " << action << " S: " << std::get<0>(SOR) << " O: " << std::get<1>(SOR) << std::endl;
			ofs << "Belief: " << std::endl;
			if constexpr (std::is_same_v<B, Belief>) {
				for (size_t i = 0; i < S; ++i) {
					if (checkDifferentSmall(belief(static_cast<Eigen::Index>(i)), 0.0)) {
						ofs << "S: " << i << " B: " << belief(static_cast<Eigen::Index>(i)) << std::endl;
					}
				}
			} else if constexpr (std::is_same_v<B, SparseBelief>) {
				for (size_t i = 0; i < S; ++i) {
					if (checkDifferentSmall(belief.coeff(static_cast<Eigen::Index>(i)), 0.0)) {
						ofs << "S: " << i << " B: " << belief.coeff(static_cast<Eigen::Index>(i)) << std::endl;
					}
				}
			}
			ofs << std::endl;

			curr_state = std::get<0>(SOR);
			++timestep;
		}

		(void)tot_cost;
		last_episode_succeeded_ = true;
		ofs.close();
		ofs_time.close();
	}

	template<typename M>
	double POMDPSolver_NLOPT::cost(const std::vector<double>& gamma, std::vector<double>& grad, void* fdata) {
		auto* bm = reinterpret_cast<OptimizerData<M>*>(fdata);
		++bm->obj_evals;

		double raw_obj = 0.0;
		double* grad_ptr = grad.empty() ? nullptr : grad.data();
		if (!evaluateObjectiveAndGrad(bm->model, bm->belief, bm->horizon, gamma.data(), raw_obj, grad_ptr, bm->ws)) {
			bm->numerical_error = true;
			throw std::runtime_error("Non-finite value in objective evaluation");
		}

		const double sign = objectiveMinimizationSign(bm->sense);
		if (sign < 0.0 && grad_ptr != nullptr) {
			for (double& g : grad) {
				g = -g;
			}
		}
		return sign * raw_obj;
	}

	template<typename M>
	double POMDPSolver_NLOPT::ineq_con(const std::vector<double>& gamma, std::vector<double>& grad, void* cdata) {
		auto* bm = reinterpret_cast<OptimizerData<M>*>(cdata);

		double vio_prob = 0.0;
		double* grad_ptr = grad.empty() ? nullptr : grad.data();
		if (!evaluateViolationAndGrad(bm->model, bm->belief, bm->horizon, gamma.data(), vio_prob, grad_ptr, bm->ws)) {
			bm->numerical_error = true;
			throw std::runtime_error("Non-finite value in violation constraint evaluation");
		}
		// NLOPT convention: constraint <= 0 means feasible.
		return vio_prob - bm->epsilon;
	}

	template<typename M>
	double POMDPSolver_NLOPT::eq_con(const std::vector<double>& gamma, std::vector<double>& grad, void* cdata) {
		auto* ed = reinterpret_cast<EqConData<M>*>(cdata);
		const M& m = ed->model;
		const int h = ed->horizon;
		const int N = ed->N;
		const size_t A = m.getA();

		if (N < 0 || N >= h) {
			throw std::invalid_argument("Equality constraint index out of horizon range");
		}

		if (!grad.empty()) {
			std::fill(grad.begin(), grad.end(), 0.0);
			for (size_t a = 0; a < A; ++a) {
				grad[static_cast<size_t>(N) * A + a] = 1.0;
			}
		}

		double res = 0.0;
		for (size_t a = 0; a < A; ++a) {
			res += gamma[static_cast<size_t>(N) * A + a];
		}
		return res - 1.0;
	}

	template<typename M>
	void POMDPSolver_NLOPT::eq_con_vec(unsigned int ms, double* result, unsigned int n, const double* gamma, double* grad, void* cdata) {
		auto* ed = reinterpret_cast<EqConData<M>*>(cdata);
		const size_t A = ed->model.getA();
		const int h = ed->horizon;

		if (grad) {
			for (size_t i = 0; i < ms; ++i) {
				for (size_t j = 0; j < n; ++j) {
					grad[i * n + j] = (j >= i * A && j < (i + 1) * A) ? 1.0 : 0.0;
				}
			}
		}

		for (int t = 0; t < h; ++t) {
			double res = 0.0;
			for (size_t a = 0; a < A; ++a) {
				res += gamma[static_cast<size_t>(t) * A + a];
			}
			result[t] = res - 1.0;
		}
	}

	template<typename M>
	void POMDPSolver_NLOPT::ineq_con_vec(unsigned int ms, double* result, unsigned int n, const double* gamma, double* grad, void* cdata) {
		eq_con_vec<M>(ms, result, n, gamma, grad, cdata);
	}

	template<typename M>
	void POMDPSolver_NLOPT::ineq_con_vec_2(unsigned int ms, double* result, unsigned int n, const double* gamma, double* grad, void* cdata) {
		auto* ed = reinterpret_cast<EqConData<M>*>(cdata);
		const size_t A = ed->model.getA();
		const int h = ed->horizon;

		if (grad) {
			for (size_t i = 0; i < ms; ++i) {
				for (size_t j = 0; j < n; ++j) {
					grad[i * n + j] = (j >= i * A && j < (i + 1) * A) ? -1.0 : 0.0;
				}
			}
		}

		for (int t = 0; t < h; ++t) {
			double res = 0.0;
			for (size_t a = 0; a < A; ++a) {
				res += gamma[static_cast<size_t>(t) * A + a];
			}
			result[t] = -res + 1.0;
		}
	}

} // namespace MPC_POMDP

#endif
