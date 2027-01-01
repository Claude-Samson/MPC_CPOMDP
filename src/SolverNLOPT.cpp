#include "SolverNLOPT.hpp"

#include <cmath>
#include <stdexcept>

namespace MPC_POMDP {

	POMDPSolver_NLOPT::POMDPSolver_NLOPT(const int h, const double e, const ObjectiveSense sense)
		: sense_(sense), rand_(Seeder::getSeed())
	{
		setHorizon(h);
		setEpsilon(e);
	}

	void POMDPSolver_NLOPT::setHorizon(const int h) {
		if (h < 1) throw std::invalid_argument("Horizon must be >= 1");
		horizon_ = h;
	}

	int POMDPSolver_NLOPT::getHorizon() const {
		return horizon_;
	}

	void POMDPSolver_NLOPT::setEpsilon(const double e) {
		if (!std::isfinite(e) || e > 1.0 || e < 0.0) {
			throw std::invalid_argument("Epsilon must be finite and in [0, 1]");
		}
		epsilon_ = e;
	}

	double POMDPSolver_NLOPT::getEpsilon() const {
		return epsilon_;
	}

	void POMDPSolver_NLOPT::setObjectiveSense(const ObjectiveSense sense) {
		sense_ = sense;
	}

	ObjectiveSense POMDPSolver_NLOPT::getObjectiveSense() const {
		return sense_;
	}

	void POMDPSolver_NLOPT::setFtolAbs(const double ftol_abs) {
		if (!std::isfinite(ftol_abs) || ftol_abs < 0.0) {
			throw std::invalid_argument("ftol_abs must be >= 0");
		}
		ftol_abs_ = ftol_abs;
	}

	double POMDPSolver_NLOPT::getFtolAbs() const {
		return ftol_abs_;
	}

	void POMDPSolver_NLOPT::setXtolRel(const double xtol_rel) {
		if (!std::isfinite(xtol_rel) || xtol_rel < 0.0) {
			throw std::invalid_argument("xtol_rel must be >= 0");
		}
		xtol_rel_ = xtol_rel;
	}

	double POMDPSolver_NLOPT::getXtolRel() const {
		return xtol_rel_;
	}

	void POMDPSolver_NLOPT::setMaxEvaluations(const int max_eval) {
		if (max_eval < 0) throw std::invalid_argument("max_eval must be >= 0");
		max_eval_ = max_eval;
	}

	int POMDPSolver_NLOPT::getMaxEvaluations() const {
		return max_eval_;
	}

	void POMDPSolver_NLOPT::setMaxTime(const double max_time_sec) {
		if (!std::isfinite(max_time_sec) || max_time_sec < 0.0) {
			throw std::invalid_argument("max_time must be >= 0");
		}
		max_time_ = max_time_sec;
	}

	double POMDPSolver_NLOPT::getMaxTime() const {
		return max_time_;
	}

	void POMDPSolver_NLOPT::setFeasibilityTolerance(const double tol) {
		if (!std::isfinite(tol) || tol <= 0.0) {
			throw std::invalid_argument("Feasibility tolerance must be > 0");
		}
		feasibility_tol_ = tol;
	}

	double POMDPSolver_NLOPT::getFeasibilityTolerance() const {
		return feasibility_tol_;
	}

} // namespace MPC_POMDP
