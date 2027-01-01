#include "SolverIPOPT.hpp"

#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <stdexcept>

#include "CPOMDPObjective.hpp"
#include "IpIpoptApplication.hpp"
#include "IpSolveStatistics.hpp"

namespace MPC_POMDP {

	namespace {

		SparseModel convertDenseToSparse(const Model& model) {
			const size_t S = model.getS();
			const size_t A = model.getA();
			const size_t O = model.getO();

			SparseModel::TransitionMatrix T(A, SparseMatrix2D(static_cast<Eigen::Index>(S), static_cast<Eigen::Index>(S)));
			SparseModel::ObservationMatrix W(A, SparseMatrix2D(static_cast<Eigen::Index>(S), static_cast<Eigen::Index>(O)));
			SparseModel::RewardMatrix R(static_cast<Eigen::Index>(S), static_cast<Eigen::Index>(A));

			for (size_t a = 0; a < A; ++a) {
				const auto& Ta = model.getTransitionFunction(a);
				for (size_t s = 0; s < S; ++s) {
					for (size_t s1 = 0; s1 < S; ++s1) {
						const double p = Ta(static_cast<Eigen::Index>(s), static_cast<Eigen::Index>(s1));
						if (p != 0.0) {
							T[a].insert(static_cast<Eigen::Index>(s), static_cast<Eigen::Index>(s1)) = p;
						}
					}
				}
				T[a].makeCompressed();

				const auto& Wa = model.getObservationFunction(a);
				for (size_t s = 0; s < S; ++s) {
					for (size_t o = 0; o < O; ++o) {
						const double p = Wa(static_cast<Eigen::Index>(s), static_cast<Eigen::Index>(o));
						if (p != 0.0) {
							W[a].insert(static_cast<Eigen::Index>(s), static_cast<Eigen::Index>(o)) = p;
						}
					}
				}
				W[a].makeCompressed();
			}

			const auto& Rd = model.getRewardFunction();
			for (size_t s = 0; s < S; ++s) {
				for (size_t a = 0; a < A; ++a) {
					const double r = Rd(static_cast<Eigen::Index>(s), static_cast<Eigen::Index>(a));
					if (r != 0.0) {
						R.insert(static_cast<Eigen::Index>(s), static_cast<Eigen::Index>(a)) = r;
					}
				}
			}
			R.makeCompressed();

			return SparseModel(
				NO_CHECK,
				S, A, O,
				T, R, W,
				model.getTerminationFunction(),
				model.getViolationFunction(),
				model.getDiscount()
			);
		}

		std::string ipoptStatusToString(const ApplicationReturnStatus status) {
			switch (status) {
				case Solve_Succeeded:                 return "Solve_Succeeded";
				case Solved_To_Acceptable_Level:      return "Solved_To_Acceptable_Level";
				case Infeasible_Problem_Detected:     return "Infeasible_Problem_Detected";
				case Search_Direction_Becomes_Too_Small: return "Search_Direction_Becomes_Too_Small";
				case Diverging_Iterates:              return "Diverging_Iterates";
				case User_Requested_Stop:             return "User_Requested_Stop";
				case Feasible_Point_Found:            return "Feasible_Point_Found";
				case Maximum_Iterations_Exceeded:     return "Maximum_Iterations_Exceeded";
				case Restoration_Failed:              return "Restoration_Failed";
				case Error_In_Step_Computation:       return "Error_In_Step_Computation";
				case Maximum_CpuTime_Exceeded:        return "Maximum_CpuTime_Exceeded";
				case Not_Enough_Degrees_Of_Freedom:   return "Not_Enough_Degrees_Of_Freedom";
				case Invalid_Problem_Definition:      return "Invalid_Problem_Definition";
				case Invalid_Option:                  return "Invalid_Option";
				case Invalid_Number_Detected:         return "Invalid_Number_Detected";
				case Unrecoverable_Exception:         return "Unrecoverable_Exception";
				case NonIpopt_Exception_Thrown:       return "NonIpopt_Exception_Thrown";
				case Insufficient_Memory:             return "Insufficient_Memory";
				case Internal_Error:                  return "Internal_Error";
				default:                              return "Unknown_IPOPT_Status";
			}
		}

	} // namespace

	POMDPSolver_IPOPT::POMDPSolver_IPOPT(const int h, const double e, const ObjectiveSense sense)
		: sense_(sense), rand_(Seeder::getSeed())
	{
		setHorizon(h);
		setEpsilon(e);
	}

	void POMDPSolver_IPOPT::setHorizon(const int h) {
		if (h < 1) throw std::invalid_argument("Horizon must be >= 1");
		horizon_ = h;
	}

	int POMDPSolver_IPOPT::getHorizon() const {
		return horizon_;
	}

	void POMDPSolver_IPOPT::setEpsilon(const double e) {
		if (!std::isfinite(e) || e > 1.0 || e < 0.0) {
			throw std::invalid_argument("Epsilon must be finite and in [0, 1]");
		}
		epsilon_ = e;
	}

	double POMDPSolver_IPOPT::getEpsilon() const {
		return epsilon_;
	}

	void POMDPSolver_IPOPT::setObjectiveSense(const ObjectiveSense sense) {
		sense_ = sense;
	}

	ObjectiveSense POMDPSolver_IPOPT::getObjectiveSense() const {
		return sense_;
	}

	void POMDPSolver_IPOPT::setLinearSolver(const std::string& linear_solver) {
		if (linear_solver.empty()) {
			throw std::invalid_argument("IPOPT linear_solver must not be empty");
		}
		linear_solver_ = linear_solver;
	}

	const std::string& POMDPSolver_IPOPT::getLinearSolver() const {
		return linear_solver_;
	}

	void POMDPSolver_IPOPT::setTolerance(const double tol) {
		if (!std::isfinite(tol) || tol <= 0.0) {
			throw std::invalid_argument("Tolerance must be > 0");
		}
		tol_ = tol;
	}

	double POMDPSolver_IPOPT::getTolerance() const {
		return tol_;
	}

	void POMDPSolver_IPOPT::setMaxIterations(const int max_iter) {
		if (max_iter < 0) {
			throw std::invalid_argument("max_iter must be >= 0");
		}
		max_iter_ = max_iter;
	}

	int POMDPSolver_IPOPT::getMaxIterations() const {
		return max_iter_;
	}

	void POMDPSolver_IPOPT::setMaxCpuTime(const double max_cpu_time_sec) {
		if (!std::isfinite(max_cpu_time_sec) || max_cpu_time_sec < 0.0) {
			throw std::invalid_argument("max_cpu_time must be >= 0");
		}
		max_cpu_time_ = max_cpu_time_sec;
	}

	double POMDPSolver_IPOPT::getMaxCpuTime() const {
		return max_cpu_time_;
	}

	void POMDPSolver_IPOPT::setUseExactHessian(const bool use_exact) {
		use_exact_hessian_ = use_exact;
	}

	bool POMDPSolver_IPOPT::getUseExactHessian() const {
		return use_exact_hessian_;
	}

	void POMDPSolver_IPOPT::setPrintLevel(const int level) {
		print_level_ = level;
	}

	int POMDPSolver_IPOPT::getPrintLevel() const {
		return print_level_;
	}

	void POMDPSolver_IPOPT::setFeasibilityTolerance(const double tol) {
		if (!std::isfinite(tol) || tol <= 0.0) {
			throw std::invalid_argument("Feasibility tolerance must be > 0");
		}
		feasibility_tol_ = tol;
	}

	double POMDPSolver_IPOPT::getFeasibilityTolerance() const {
		return feasibility_tol_;
	}

	void POMDPSolver_IPOPT::setEnableWarmStart(const bool enable) {
		enable_warm_start_ = enable;
	}

	bool POMDPSolver_IPOPT::getEnableWarmStart() const {
		return enable_warm_start_;
	}

	SolveResult POMDPSolver_IPOPT::solveStep(const SparseModel& model, const Belief& belief) const {
		return solveStep(model, belief, {});
	}

	SolveResult POMDPSolver_IPOPT::solveStep(
		const SparseModel& model,
		const Belief& belief,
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

		SmartPtr<POMDP_NLP> mynlp = new POMDP_NLP(
			model, belief, horizon_, epsilon_, sense_, use_exact_hessian_
		);
		if (!initial_gamma.empty()) {
			mynlp->setInitialGuess(initial_gamma);
		}
		SmartPtr<IpoptApplication> app = IpoptApplicationFactory();

		app->Options()->SetIntegerValue("print_level", print_level_);
		app->Options()->SetStringValue("sb", "yes");
		app->Options()->SetNumericValue("tol", tol_);
		app->Options()->SetNumericValue("constr_viol_tol", std::min(tol_, feasibility_tol_));
		app->Options()->SetNumericValue("bound_relax_factor", std::min(1e-8, tol_ * 0.1));
		app->Options()->SetStringValue("mu_strategy", "adaptive");
		app->Options()->SetStringValue("hessian_approximation", use_exact_hessian_ ? "exact" : "limited-memory");
		if (!app->Options()->SetStringValue("linear_solver", linear_solver_)) {
			const auto t_end = std::chrono::steady_clock::now();
			res.solve_time_sec = std::chrono::duration<double>(t_end - t_start).count();
			res.raw_status = static_cast<int>(Invalid_Option);
			res.status = SolverStatus::Failed;
			res.message = "Invalid IPOPT linear_solver option: " + linear_solver_;
			return res;
		}
		app->Options()->SetIntegerValue("max_iter", max_iter_);
		if (max_cpu_time_ > 0.0) {
			app->Options()->SetNumericValue("max_cpu_time", max_cpu_time_);
		}

		ApplicationReturnStatus init_status = app->Initialize();
		if (init_status != Solve_Succeeded) {
			const auto t_end = std::chrono::steady_clock::now();
			res.solve_time_sec = std::chrono::duration<double>(t_end - t_start).count();
			res.raw_status = static_cast<int>(init_status);
			res.status = SolverStatus::Failed;
			res.message = "IPOPT Initialize failed: " + ipoptStatusToString(init_status);
			return res;
		}

		mynlp->resetSolution();
		ApplicationReturnStatus status = app->OptimizeTNLP(mynlp);
		const auto t_end = std::chrono::steady_clock::now();

		res.solve_time_sec = std::chrono::duration<double>(t_end - t_start).count();
		res.raw_status = static_cast<int>(status);
		res.message = ipoptStatusToString(status);
		res.objective_evals = mynlp->getObjectiveEvalCount();
		if (IsValid(app->Statistics())) {
			res.iterations = static_cast<int>(app->Statistics()->IterationCount());
		}

		const size_t expected_n = static_cast<size_t>(horizon_) * model_A;
		if (!mynlp->hasSolution() || mynlp->getSolution().size() != expected_n) {
			if (status == Maximum_CpuTime_Exceeded) {
				res.status = SolverStatus::Timeout;
			} else if (status == Infeasible_Problem_Detected) {
				res.status = SolverStatus::Infeasible;
			} else if (status == Invalid_Number_Detected || status == Diverging_Iterates) {
				res.status = SolverStatus::NumericalError;
			} else {
				res.status = SolverStatus::Failed;
			}
			return res;
		}

		const std::vector<double>& candidate = mynlp->getSolution();
		if (!isFiniteArray(candidate.data(), expected_n)) {
			res.status = SolverStatus::NumericalError;
			res.message += " (non-finite solution vector)";
			return res;
		}

		double true_obj = 0.0;
		double true_vio = 0.0;
		const bool obj_ok = evaluateObjectiveAndGrad(model, belief, horizon_, candidate.data(), true_obj, nullptr);
		const bool vio_ok = evaluateViolationAndGrad(model, belief, horizon_, candidate.data(), true_vio, nullptr);
		if (!obj_ok || !vio_ok) {
			res.status = SolverStatus::NumericalError;
			res.message += " (non-finite objective or constraint evaluation)";
			return res;
		}

		double max_simplex_res = 0.0;
		double max_bound_viol = 0.0;
		computePolicyResiduals(candidate.data(), horizon_, model_A, max_simplex_res, max_bound_viol);

		res.objective_value = true_obj;
		res.violation_probability = true_vio;
		res.max_simplex_residual = max_simplex_res;
		res.max_bound_violation = max_bound_viol;
		res.feasible = (max_simplex_res <= feasibility_tol_) &&
		               (max_bound_viol <= feasibility_tol_) &&
		               (true_vio <= epsilon_ + feasibility_tol_);

		if (status == Solve_Succeeded) {
			res.converged = true;
			if (res.feasible) {
				res.status = SolverStatus::Success;
				res.gamma = candidate;
			} else {
				res.status = SolverStatus::Infeasible;
				res.message += " (solution failed independent feasibility verification)";
			}
		} else if (status == Solved_To_Acceptable_Level ||
		           status == Feasible_Point_Found ||
		           status == Search_Direction_Becomes_Too_Small) {
			res.converged = false;
			if (res.feasible) {
				res.status = SolverStatus::FeasibleNotConverged;
				res.gamma = candidate;
			} else {
				res.status = SolverStatus::Infeasible;
			}
		} else if (status == Maximum_CpuTime_Exceeded) {
			res.status = SolverStatus::Timeout;
		} else if (status == Maximum_Iterations_Exceeded) {
			res.converged = false;
			if (res.feasible) {
				res.status = SolverStatus::FeasibleNotConverged;
				res.gamma = candidate;
			} else {
				res.status = SolverStatus::Infeasible;
			}
		} else if (status == Infeasible_Problem_Detected) {
			res.status = SolverStatus::Infeasible;
		} else if (status == Invalid_Number_Detected || status == Diverging_Iterates) {
			res.status = SolverStatus::NumericalError;
		} else {
			res.status = SolverStatus::Failed;
		}

		return res;
	}

	SolveResult POMDPSolver_IPOPT::solveStepMultiStart(
		const SparseModel& model,
		const Belief& belief,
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
		const auto seeds = buildDeterministicMultiStartSeeds(
			model, belief, horizon_, sense_, warm_start_gamma, max_starts
		);

		SolveResult best;
		SolveResult last_failure;
		int total_iters = 0;
		int total_evals = 0;
		int ran = 0;

		for (const auto& seed : seeds) {
			SolveResult cand = solveStep(model, belief, seed);
			++ran;
			total_iters += cand.iterations;
			total_evals += cand.objective_evals;

			if (isBetterSolveResult(cand, best, sense_)) {
				best = std::move(cand);
			} else if (!best.isUsable()) {
				last_failure = std::move(cand);
			}

			if (max_cpu_time_ > 0.0) {
				const double elapsed = std::chrono::duration<double>(
					std::chrono::steady_clock::now() - t_total_start
				).count();
				if (elapsed >= max_cpu_time_) {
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

	SolveResult POMDPSolver_IPOPT::solveStep(const Model& model, const Belief& belief) const {
		return solveStep(convertDenseToSparse(model), belief, {});
	}

	SolveResult POMDPSolver_IPOPT::solveStep(
		const Model& model,
		const Belief& belief,
		const std::vector<double>& initial_gamma
	) const {
		return solveStep(convertDenseToSparse(model), belief, initial_gamma);
	}

	void POMDPSolver_IPOPT::operator()(const SparseModel& model, const size_t init_state, Belief& belief) {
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
				std::cerr << "IPOPT solve failed at step " << timestep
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

			Belief belief_temp(static_cast<Eigen::Index>(S));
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
			for (size_t i = 0; i < S; ++i) {
				if (checkDifferentSmall(belief(static_cast<Eigen::Index>(i)), 0.0)) {
					ofs << "S: " << i << " B: " << belief(static_cast<Eigen::Index>(i)) << std::endl;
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

} // namespace MPC_POMDP
