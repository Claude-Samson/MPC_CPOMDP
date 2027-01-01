#ifndef MPC_POMDP_SOLVER_IPOPT_HEADER_FILE
#define MPC_POMDP_SOLVER_IPOPT_HEADER_FILE

#include <string>
#include <vector>

#include "SparseModel.hpp"
#include "Model.hpp"
#include "POMDP_NLP.hpp"
#include "SolverTypes.hpp"
#include "utilities/Seeder.hpp"
#include "utilities/Utils.hpp"

namespace MPC_POMDP {

	/**
	 * @brief C-POMDP MPC solver backed by IPOPT.
	 *
	 * Optimizes open-loop per-step action distributions gamma_0 .. gamma_{H-1}
	 * subject to simplex constraints and a cumulative first-hitting chance constraint
	 * over predicted steps t = 1 .. H.
	 *
	 * Supports explicit ObjectiveSense (default MinimizeCost for backward compatibility
	 * with the historical POMDP files in input/) and structured SolveResult reporting.
	 */
	class POMDPSolver_IPOPT {
		public:
			explicit POMDPSolver_IPOPT(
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

			void setLinearSolver(const std::string& linear_solver);
			const std::string& getLinearSolver() const;

			void setTolerance(double tol);
			double getTolerance() const;

			void setMaxIterations(int max_iter);
			int getMaxIterations() const;

			void setMaxCpuTime(double max_cpu_time_sec);
			double getMaxCpuTime() const;

			void setUseExactHessian(bool use_exact);
			bool getUseExactHessian() const;

			void setPrintLevel(int level);
			int getPrintLevel() const;

			void setFeasibilityTolerance(double tol);
			double getFeasibilityTolerance() const;

			void setEnableWarmStart(bool enable);
			bool getEnableWarmStart() const;

			/**
			 * @brief Solves a single MPC step for a given SparseModel and belief.
			 */
			SolveResult solveStep(const SparseModel& model, const Belief& belief) const;

			/**
			 * @brief Solves a single MPC step with an optional warm-start policy guess.
			 */
			SolveResult solveStep(
				const SparseModel& model,
				const Belief& belief,
				const std::vector<double>& initial_gamma
			) const;

			/**
			 * @brief Deterministic multi-start optimization for non-convex H >= 2 models.
			 * Evaluates up to max_starts deterministic interior-simplex seeds (warm-start,
			 * uniform, objective-greedy, violation-safest, and vertex-biased seeds) and
			 * returns the best feasible solution.
			 */
			SolveResult solveStepMultiStart(
				const SparseModel& model,
				const Belief& belief,
				const std::vector<double>& warm_start_gamma = {},
				int max_starts = 4
			) const;

			/**
			 * @brief Solves a single MPC step for a dense Model (converts internally to SparseModel).
			 */
			SolveResult solveStep(const Model& model, const Belief& belief) const;
			SolveResult solveStep(
				const Model& model,
				const Belief& belief,
				const std::vector<double>& initial_gamma
			) const;

			/**
			 * @brief Rolling-horizon episode execution (backward-compatible entry point).
			 *
			 * Halts cleanly if solveStep fails or returns an unusable policy instead of
			 * sampling from uninitialized or infeasible gamma.
			 */
			void operator()(const SparseModel& model, size_t init_state, Belief& belief);

			const SolveResult& getLastStepResult() const { return last_step_result_; }
			bool getLastEpisodeSucceeded() const { return last_episode_succeeded_; }

		private:
			size_t S = 0, A = 0, O = 0;
			int horizon_ = 1;
			double epsilon_ = 0.05;
			ObjectiveSense sense_ = ObjectiveSense::MinimizeCost;
			std::string linear_solver_ = "mumps";
			double tol_ = 1e-7;
			int max_iter_ = 3000;
			double max_cpu_time_ = 0.0;
			bool use_exact_hessian_ = false;
			int print_level_ = 0;
			double feasibility_tol_ = 1e-5;
			bool enable_warm_start_ = true;

			SolveResult last_step_result_;
			bool last_episode_succeeded_ = false;

			mutable RandomEngine rand_;
	};

} // namespace MPC_POMDP

#endif
