#include "POMDP_NLP.hpp"

#include <cmath>
#include <stdexcept>
#include <vector>

#include "CPOMDPObjective.hpp"

using namespace Ipopt;

#ifdef __GNUC__
#pragma GCC diagnostic ignored "-Wunused-parameter"
#endif

namespace MPC_POMDP {

	POMDP_NLP::POMDP_NLP(
		const SparseModel& m_in,
		const Belief& b_in,
		const int horizon_in,
		const double epsilon_in,
		const ObjectiveSense sense_in,
		const bool use_exact_hessian_in
	)
		: m_(m_in),
		  b_(b_in),
		  horizon_(horizon_in),
		  epsilon_(epsilon_in),
		  sense_(sense_in),
		  use_exact_hessian_(use_exact_hessian_in)
	{
		if (horizon_ < 1) {
			throw std::invalid_argument("POMDP_NLP: horizon must be >= 1");
		}
		if (!std::isfinite(epsilon_) || epsilon_ < 0.0 || epsilon_ > 1.0) {
			throw std::invalid_argument("POMDP_NLP: epsilon must be in [0, 1]");
		}
	}

	POMDP_NLP::~POMDP_NLP() {}

	void POMDP_NLP::setBelief(const Belief& b_in) {
		b_ = b_in;
	}

	void POMDP_NLP::setInitialGuess(const std::vector<double>& x0) {
		if (x0.empty()) {
			initial_x_.clear();
			return;
		}
		std::vector<double> clean;
		if (sanitizeInitialPolicy(x0, horizon_, m_.getA(), clean)) {
			initial_x_ = std::move(clean);
		} else {
			initial_x_.clear();
		}
	}

	void POMDP_NLP::resetSolution() {
		has_solution_ = false;
		final_status_ = UNASSIGNED;
		final_x_.clear();
		final_g_.clear();
		final_obj_ = std::numeric_limits<double>::quiet_NaN();
		obj_eval_count_ = 0;
	}

	bool POMDP_NLP::get_nlp_info(
		Index&          n,
		Index&          m,
		Index&          nnz_jac_g,
		Index&          nnz_h_lag,
		IndexStyleEnum& index_style
	)
	{
		const size_t A = m_.getA();
		if (A == 0 || horizon_ < 1) {
			return false;
		}
		n = static_cast<Index>(static_cast<size_t>(horizon_) * A);
		m = static_cast<Index>(1 + horizon_);

		// Row 0 (cumulative violation probability) depends on all n variables.
		// Rows 1..horizon_ (per-step simplex equality) have A ones each, totaling n entries.
		nnz_jac_g = 2 * n;

		// Exact Hessian has A*A*H*(H-1)/2 off-block lower-triangular entries;
		// limited-memory mode reports 0 Hessian nonzeros per IPOPT TNLP contract.
		nnz_h_lag = use_exact_hessian_
			? static_cast<Index>(exactHessianNNZ(horizon_, A))
			: 0;

		index_style = TNLP::C_STYLE;
		return true;
	}

	bool POMDP_NLP::get_bounds_info(
		Index   n,
		Number* x_l,
		Number* x_u,
		Index   m,
		Number* g_l,
		Number* g_u
	)
	{
		const Index expected_n = static_cast<Index>(static_cast<size_t>(horizon_) * m_.getA());
		const Index expected_m = static_cast<Index>(1 + horizon_);
		if (n != expected_n || m != expected_m || !x_l || !x_u || !g_l || !g_u) {
			return false;
		}

		for (Index i = 0; i < n; ++i) {
			x_l[i] = 0.0;
			x_u[i] = 1.0;
		}

		// One-sided upper bound: cumulative violation probability <= epsilon_.
		// Unbounded below (-2e19) prevents an artificial IPOPT log-barrier at g[0] = 0.
		g_l[0] = -2.0e19;
		g_u[0] = epsilon_;

		// Per-step simplex equality constraints: sum_a gamma_{t,a} == 1.
		for (Index i = 1; i < m; ++i) {
			g_l[i] = 1.0;
			g_u[i] = 1.0;
		}

		return true;
	}

	bool POMDP_NLP::get_starting_point(
		Index   n,
		bool    init_x,
		Number* x,
		bool    init_z,
		Number* z_L,
		Number* z_U,
		Index   m,
		bool    init_lambda,
		Number* lambda
	)
	{
		const Index expected_n = static_cast<Index>(static_cast<size_t>(horizon_) * m_.getA());
		const Index expected_m = static_cast<Index>(1 + horizon_);
		if (n != expected_n || m != expected_m || !init_x || init_z || init_lambda || !x) {
			return false;
		}

		if (initial_x_.size() == static_cast<size_t>(n)) {
			for (Index i = 0; i < n; ++i) {
				x[i] = initial_x_[static_cast<size_t>(i)];
			}
			return true;
		}

		// Uniform simplex starting point per time step: sum_a gamma_{t,a} == 1.
		const double init_val = 1.0 / static_cast<double>(m_.getA());
		for (Index i = 0; i < n; ++i) {
			x[i] = init_val;
		}
		return true;
	}

	bool POMDP_NLP::eval_f(
		Index         n,
		const Number* x,
		bool          new_x,
		Number&       obj_value
	)
	{
		const Index expected_n = static_cast<Index>(static_cast<size_t>(horizon_) * m_.getA());
		if (n != expected_n || !x) {
			return false;
		}

		++obj_eval_count_;
		double raw_obj = 0.0;
		if (!evaluateObjectiveAndGrad(m_, b_, horizon_, x, raw_obj, nullptr, ws_)) {
			return false;
		}

		obj_value = objectiveMinimizationSign(sense_) * raw_obj;
		return std::isfinite(obj_value);
	}

	bool POMDP_NLP::eval_grad_f(
		Index         n,
		const Number* x,
		bool          new_x,
		Number*       grad_f
	)
	{
		const Index expected_n = static_cast<Index>(static_cast<size_t>(horizon_) * m_.getA());
		if (n != expected_n || !x || !grad_f) {
			return false;
		}

		double raw_obj = 0.0;
		if (!evaluateObjectiveAndGrad(m_, b_, horizon_, x, raw_obj, grad_f, ws_)) {
			return false;
		}

		const double sign = objectiveMinimizationSign(sense_);
		if (sign < 0.0) {
			for (Index i = 0; i < n; ++i) {
				grad_f[i] = -grad_f[i];
			}
		}
		return true;
	}

	bool POMDP_NLP::eval_g(
		Index         n,
		const Number* x,
		bool          new_x,
		Index         m,
		Number*       g
	)
	{
		const size_t A = m_.getA();
		const Index expected_n = static_cast<Index>(static_cast<size_t>(horizon_) * A);
		const Index expected_m = static_cast<Index>(1 + horizon_);
		if (n != expected_n || m != expected_m || !x || !g) {
			return false;
		}

		double vio_prob = 0.0;
		if (!evaluateViolationAndGrad(m_, b_, horizon_, x, vio_prob, nullptr, ws_)) {
			return false;
		}
		g[0] = vio_prob;

		for (int t = 0; t < horizon_; ++t) {
			double sum = 0.0;
			for (size_t a = 0; a < A; ++a) {
				sum += x[static_cast<size_t>(t) * A + a];
			}
			g[1 + t] = sum;
		}

		return isFiniteArray(g, static_cast<size_t>(m));
	}

	bool POMDP_NLP::eval_jac_g(
		Index         n,
		const Number* x,
		bool          new_x,
		Index         m,
		Index         nele_jac,
		Index*        iRow,
		Index*        jCol,
		Number*       values
	)
	{
		const size_t A = m_.getA();
		const Index expected_n = static_cast<Index>(static_cast<size_t>(horizon_) * A);
		const Index expected_m = static_cast<Index>(1 + horizon_);
		if (n != expected_n || m != expected_m || nele_jac != 2 * expected_n) {
			return false;
		}

		if (values == nullptr) {
			if (!iRow || !jCol) return false;
			Index idx = 0;
			for (Index col = 0; col < n; ++col) {
				iRow[idx] = 0;
				jCol[idx] = col;
				++idx;
			}
			for (Index row = 1; row < m; ++row) {
				for (size_t a = 0; a < A; ++a) {
					iRow[idx] = row;
					jCol[idx] = static_cast<Index>(static_cast<size_t>(row - 1) * A + a);
					++idx;
				}
			}
			return idx == nele_jac;
		}

		if (!x) return false;
		double vio_prob = 0.0;
		if (!evaluateViolationAndGrad(m_, b_, horizon_, x, vio_prob, values, ws_)) {
			return false;
		}

		for (Index i = n; i < nele_jac; ++i) {
			values[i] = 1.0;
		}
		return true;
	}

	bool POMDP_NLP::eval_h(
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
	)
	{
		const size_t A = m_.getA();
		const Index expected_n = static_cast<Index>(static_cast<size_t>(horizon_) * A);
		const Index expected_m = static_cast<Index>(1 + horizon_);
		if (n != expected_n || m != expected_m) {
			return false;
		}

		// Limited-memory mode: explicitly decline exact Hessian per IPOPT TNLP contract.
		if (!use_exact_hessian_) {
			return false;
		}

		const Index expected_nnz = static_cast<Index>(exactHessianNNZ(horizon_, A));
		if (nele_hess != expected_nnz) {
			return false;
		}

		if (values == nullptr) {
			if (expected_nnz > 0 && (!iRow || !jCol)) {
				return false;
			}
			fillExactHessianStructure(horizon_, A, iRow, jCol);
			return true;
		}

		if (!x || !lambda) {
			return false;
		}

		// Only constraint 0 (violation prob) is nonlinear; equality constraints 1..H are linear.
		return evaluateExactLagrangianHessian(
			m_, b_, horizon_, sense_, x, obj_factor, lambda[0], values, ws_
		);
	}

	void POMDP_NLP::finalize_solution(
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
	)
	{
		final_status_ = status;
		final_obj_ = obj_value;
		if (x && n > 0) {
			final_x_.assign(x, x + n);
		} else {
			final_x_.clear();
		}
		if (g && m > 0) {
			final_g_.assign(g, g + m);
		} else {
			final_g_.clear();
		}
		has_solution_ = !final_x_.empty();
	}

} // namespace MPC_POMDP
