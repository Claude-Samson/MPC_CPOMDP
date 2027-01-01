#ifndef MPC_POMDP_POMDP_NLP_HEADER_FILE
#define MPC_POMDP_POMDP_NLP_HEADER_FILE

#include <limits>
#include <vector>

#include "IpTNLP.hpp"
#include "CPOMDPObjective.hpp"
#include "SparseModel.hpp"
#include "DefTypes.hpp"
#include "SolverTypes.hpp"

using namespace Ipopt;

namespace MPC_POMDP {
	class POMDP_NLP: public TNLP
	{
	public:
		POMDP_NLP(
			const SparseModel& m_in,
			const Belief& b_in,
			int horizon_in,
			double epsilon_in,
			ObjectiveSense sense_in = ObjectiveSense::MinimizeCost,
			bool use_exact_hessian_in = false
		);

		virtual ~POMDP_NLP();

		/**
		 * @brief Explicitly updates the owned belief copy for rolling-horizon re-solves.
		 */
		void setBelief(const Belief& b_in);

		/**
		 * @brief Sets an optional warm-start initial guess (sanitized to the simplex);
		 * passing an empty vector resets to uniform 1/A starting point.
		 */
		void setInitialGuess(const std::vector<double>& x0);

		/**
		 * @brief Resets stored solution buffers before an optimization run.
		 */
		void resetSolution();

		bool hasSolution() const { return has_solution_; }
		const std::vector<double>& getSolution() const { return final_x_; }
		const std::vector<double>& getFinalConstraints() const { return final_g_; }
		double getFinalObjective() const { return final_obj_; }
		SolverReturn getFinalStatus() const { return final_status_; }
		int getObjectiveEvalCount() const { return obj_eval_count_; }
		ObjectiveSense getObjectiveSense() const { return sense_; }
		bool usesExactHessian() const { return use_exact_hessian_; }

		/**@name Overloaded from TNLP */
		//@{
		virtual bool get_nlp_info(
			Index&          n,
			Index&          m,
			Index&          nnz_jac_g,
			Index&          nnz_h_lag,
			IndexStyleEnum& index_style
		);

		virtual bool get_bounds_info(
			Index   n,
			Number* x_l,
			Number* x_u,
			Index   m,
			Number* g_l,
			Number* g_u
		);

		virtual bool get_starting_point(
			Index   n,
			bool    init_x,
			Number* x,
			bool    init_z,
			Number* z_L,
			Number* z_U,
			Index   m,
			bool    init_lambda,
			Number* lambda
		);

		virtual bool eval_f(
			Index         n,
			const Number* x,
			bool          new_x,
			Number&       obj_value
		);

		virtual bool eval_grad_f(
			Index         n,
			const Number* x,
			bool          new_x,
			Number*       grad_f
		);

		virtual bool eval_g(
			Index         n,
			const Number* x,
			bool          new_x,
			Index         m,
			Number*       g
		);

		virtual bool eval_jac_g(
			Index         n,
			const Number* x,
			bool          new_x,
			Index         m,
			Index         nele_jac,
			Index*        iRow,
			Index*        jCol,
			Number*       values
		);

		virtual bool eval_h(
			Index         n,
			const Number* x,
			bool          new_x,
			Number        obj_factor,
			Index         m,
			const Number* lambda,
			bool          new_lambda,
			Index         nele_hess,
			Index*        iRow,
			Index*        jCol,
			Number*       values
		);

		virtual void finalize_solution(
			SolverReturn               status,
			Index                      n,
			const Number*              x,
			const Number*              z_L,
			const Number*              z_U,
			Index                      m,
			const Number*              g,
			const Number*              lambda,
			Number                     obj_value,
			const IpoptData*           ip_data,
			IpoptCalculatedQuantities* ip_cq
		);
		//@}

	private:
		const SparseModel& m_;
		Belief b_;
		int horizon_;
		double epsilon_;
		ObjectiveSense sense_;
		bool use_exact_hessian_;
		std::vector<double> initial_x_;
		mutable ObjectiveWorkspace ws_;

		// Stored solution from finalize_solution (no global file I/O race).
		bool has_solution_ = false;
		SolverReturn final_status_ = UNASSIGNED;
		std::vector<double> final_x_;
		std::vector<double> final_g_;
		double final_obj_ = std::numeric_limits<double>::quiet_NaN();
		int obj_eval_count_ = 0;

		POMDP_NLP(const POMDP_NLP&);
		POMDP_NLP& operator=(const POMDP_NLP&);
	};

}

#endif
