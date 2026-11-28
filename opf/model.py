"""Economic dispatch and DC optimal power flow as convex QPs in CVXPY.

Both models are built once with CVXPY parameters for the load and line-rating
scale factors, so a sweep re-solves the same compiled problem instead of
rebuilding it. The default solver is Clarabel, an interior-point method for
convex conic programs (which include QPs) that returns accurate dual values;
the electricity prices are read directly from those duals.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import cvxpy as cp
import numpy as np

from opf.case import Case

DEFAULT_SOLVER = cp.CLARABEL
# Tighter than Clarabel's defaults (1e-8), so the duals (prices) are accurate
# to about 1e-9; each solve still takes about a millisecond.
CLARABEL_TOLERANCES = dict(tol_gap_abs=1e-10, tol_gap_rel=1e-10, tol_feas=1e-10, tol_ktratio=1e-8)


def _solve(problem: cp.Problem, solver: str, opts: dict) -> None:
    if solver == cp.CLARABEL:
        opts = {**CLARABEL_TOLERANCES, **opts}
    problem.solve(solver=solver, **opts)


@dataclass
class Result:
    """Solution of one ED or DC-OPF problem."""

    status: str                      # "optimal" or "infeasible"
    cost: float = np.nan             # $/h
    dispatch: np.ndarray = field(default_factory=lambda: np.array([]))   # MW per generator
    lmp: np.ndarray = field(default_factory=lambda: np.array([]))        # $/MWh per bus (ED: one value)
    flows: np.ndarray = field(default_factory=lambda: np.array([]))      # MW per line (DC-OPF only)
    loading: np.ndarray = field(default_factory=lambda: np.array([]))    # |flow| / rating
    binding_lines: list[int] = field(default_factory=list)              # lines at their rating
    solve_time: float = np.nan       # seconds reported by the solver

    @property
    def optimal(self) -> bool:
        return self.status == "optimal"


def _status(problem: cp.Problem) -> str:
    """Map CVXPY's status to "optimal" or "infeasible"; stop on anything else."""
    if problem.status == cp.OPTIMAL:
        return "optimal"
    if problem.status == cp.OPTIMAL_INACCURATE:
        # Can happen very close to the infeasibility boundary: the solution is
        # usable but less precise than requested, so keep it and say so.
        warnings.warn("solver reported an inaccurate optimal solution", RuntimeWarning)
        return "optimal"
    if problem.status in (cp.INFEASIBLE, cp.INFEASIBLE_INACCURATE):
        return "infeasible"
    raise RuntimeError(f"solver returned status '{problem.status}'")


def _cost(case: Case, p: cp.Expression) -> cp.Expression:
    return case.b @ p + case.c @ cp.square(p)


class EconomicDispatch:
    """min sum(b_i P_i + c_i P_i^2)  s.t.  sum(P) = D * load_scale,  P_min <= P <= P_max."""

    def __init__(self, case: Case):
        self.case = case
        self.load_scale = cp.Parameter(nonneg=True, value=1.0)
        self.p = cp.Variable(case.n_gen)
        self.balance = cp.sum(self.p) == case.demand.sum() * self.load_scale
        self.gen_lower = self.p >= case.p_min
        self.gen_upper = self.p <= case.p_max
        constraints = [self.balance, self.gen_lower, self.gen_upper]
        self.problem = cp.Problem(cp.Minimize(_cost(case, self.p)), constraints)

    def solve(self, load_scale: float = 1.0, solver: str = DEFAULT_SOLVER, **opts) -> Result:
        self.load_scale.value = load_scale
        _solve(self.problem, solver, opts)
        status = _status(self.problem)
        if status != "optimal":
            return Result(status=status)
        # CVXPY's dual for "lhs == rhs" has the sign of d(cost)/d(lhs - rhs);
        # the price is d(cost)/d(demand), which is the negative of that.
        price = -float(self.balance.dual_value)
        return Result(
            status=status,
            cost=float(self.problem.value),
            dispatch=np.asarray(self.p.value).copy(),
            lmp=np.array([price]),
            solve_time=self.problem.solver_stats.solve_time or np.nan,
        )


    def kkt_residual(self) -> float:
        """Largest violation of the KKT conditions at the last solution.

        Stationarity for generator i is
            b_i + 2 c_i P_i - lambda - mu_lower_i + mu_upper_i = 0,
        so a generator strictly inside its limits runs at marginal cost = lambda,
        one at P_max has marginal cost = lambda - mu_upper_i <= lambda, and one at
        P_min has marginal cost = lambda + mu_lower_i >= lambda. The check uses
        the solver's multipliers, so it is valid whether or not limits are binding.
        (CVXPY's sign convention: its balance dual y equals -lambda.)
        """
        case = self.case
        p = self.p.value
        y = float(self.balance.dual_value)
        mu_lo, mu_hi = self.gen_lower.dual_value, self.gen_upper.dual_value
        terms = [
            np.abs(case.b + 2 * case.c * p + y - mu_lo + mu_hi).max(),          # stationarity
            abs(p.sum() - case.demand.sum() * self.load_scale.value),          # balance
            max(0.0, (case.p_min - p).max(), (p - case.p_max).max()),          # limits
            max(0.0, -min(mu_lo.min(), mu_hi.min())),                          # dual feasibility
            np.abs(np.concatenate([mu_lo * (case.p_min - p),
                                   mu_hi * (p - case.p_max)])).max(),          # complementarity
        ]
        return float(max(terms))

    def limit_multipliers(self) -> tuple[np.ndarray, np.ndarray]:
        """Multipliers (mu_lower, mu_upper) of the generator limits at the last solution."""
        return (np.asarray(self.gen_lower.dual_value).copy(),
                np.asarray(self.gen_upper.dual_value).copy())


class DCOPF:
    """DC optimal power flow on the full network.

    Variables: generator outputs P (MW) and bus voltage angles theta (rad).
        min   sum(b_i P_i + c_i P_i^2)
        s.t.  C_g P - S_base * B_bus theta = d * load_scale     (power balance at every bus, dual = LMP)
              theta_ref = 0
              |S_base * diag(1/x) C theta| <= F_max * rate_scale (line ratings)
              P_min <= P <= P_max
    """

    def __init__(self, case: Case):
        self.case = case
        n_bus, n_gen, n_line = case.n_bus, case.n_gen, case.n_line

        # Incidence matrices: C (line x bus, +1 at from-bus, -1 at to-bus), C_g (bus x gen)
        incidence = np.zeros((n_line, n_bus))
        incidence[np.arange(n_line), case.from_bus] = 1.0
        incidence[np.arange(n_line), case.to_bus] = -1.0
        gen_map = np.zeros((n_bus, n_gen))
        gen_map[case.gen_bus, np.arange(n_gen)] = 1.0
        self.flow_matrix = case.base_mva * np.diag(1.0 / case.x) @ incidence   # flows = F theta, MW
        self.b_bus = incidence.T @ np.diag(1.0 / case.x) @ incidence

        self.load_scale = cp.Parameter(nonneg=True, value=1.0)
        self.rate_scale = cp.Parameter(nonneg=True, value=1.0)
        self.p = cp.Variable(n_gen)
        self.theta = cp.Variable(n_bus)
        flows = self.flow_matrix @ self.theta

        self.balance = (gen_map @ self.p - case.base_mva * self.b_bus @ self.theta
                        == case.demand * self.load_scale)
        limited = np.isfinite(case.rating)
        rating = case.rating[limited]
        self.limited = limited
        self.reference = self.theta[case.ref_bus] == 0
        self.line_upper = flows[limited] <= rating * self.rate_scale
        self.line_lower = -flows[limited] <= rating * self.rate_scale
        self.gen_lower = self.p >= case.p_min
        self.gen_upper = self.p <= case.p_max
        self.gen_map = gen_map
        constraints = [self.balance, self.reference, self.line_upper, self.line_lower,
                       self.gen_lower, self.gen_upper]
        self.problem = cp.Problem(cp.Minimize(_cost(case, self.p)), constraints)

    def solve(self, load_scale: float = 1.0, rate_scale: float = 1.0,
              solver: str = DEFAULT_SOLVER, **opts) -> Result:
        self.load_scale.value = load_scale
        self.rate_scale.value = rate_scale
        _solve(self.problem, solver, opts)
        status = _status(self.problem)
        if status != "optimal":
            return Result(status=status)

        flows = self.flow_matrix @ self.theta.value
        rating = self.case.rating * rate_scale
        loading = np.abs(flows) / rating
        # A line is binding when its flow is at the rating (checked on the flows,
        # not the duals, because interior-point duals are never exactly zero).
        binding = [k for k in range(self.case.n_line) if loading[k] >= 1.0 - 1e-6]
        return Result(
            status=status,
            cost=float(self.problem.value),
            dispatch=np.asarray(self.p.value).copy(),
            lmp=-np.asarray(self.balance.dual_value).copy(),
            flows=flows,
            loading=loading,
            binding_lines=binding,
            solve_time=self.problem.solver_stats.solve_time or np.nan,
        )

    def kkt_residual(self, result: Result, rate_scale: float = 1.0) -> float:
        """Largest violation of the KKT conditions at the last solution.

        Uses CVXPY's own sign convention (Lagrangian = cost + sum of dual * constraint),
        so it checks the solver's primal and dual values independently of the
        price sign flip used for the LMPs. Call it right after solve().
        """
        case = self.case
        p, theta = self.p.value, self.theta.value
        y = self.balance.dual_value                     # balance rows
        z = float(self.reference.dual_value)            # theta_ref = 0
        mu_up, mu_dn = self.line_upper.dual_value, self.line_lower.dual_value
        mu_lo, mu_hi = self.gen_lower.dual_value, self.gen_upper.dual_value
        f_lim = self.flow_matrix[self.limited]

        grad_p = case.b + 2 * case.c * p + self.gen_map.T @ y - mu_lo + mu_hi
        grad_theta = -case.base_mva * self.b_bus.T @ y + f_lim.T @ (mu_up - mu_dn)
        grad_theta[case.ref_bus] += z
        rating = case.rating[self.limited] * rate_scale
        flows = f_lim @ theta
        terms = [
            np.abs(grad_p).max(),                                            # stationarity in P
            np.abs(grad_theta).max(),                                        # stationarity in theta
            np.abs(self.gen_map @ p - case.base_mva * self.b_bus @ theta
                   - case.demand * self.load_scale.value).max(),             # balance
            max(0.0, (np.abs(flows) - rating).max()),                        # line limits
            max(0.0, (case.p_min - p).max(), (p - case.p_max).max()),        # generator limits
            max(0.0, -min(mu_up.min(), mu_dn.min(), mu_lo.min(), mu_hi.min())),  # dual feasibility
            np.abs(np.concatenate([mu_up * (flows - rating), mu_dn * (-flows - rating),
                                   mu_lo * (case.p_min - p), mu_hi * (p - case.p_max)])).max(),  # complementarity
        ]
        return float(max(terms))

