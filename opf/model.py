"""Economic dispatch and security-constrained DC optimal power flow in CVXPY.

Both models are convex QPs built once with CVXPY parameters for the demand and
line-rating scale factors, so a sweep re-solves the same compiled problem
instead of rebuilding it. The default solver is Clarabel, an interior-point method for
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


def _solve(problem: cp.Problem, solver: str, opts: dict) -> str:
    """Solve and return "optimal", "infeasible" or "unknown"."""
    if solver == cp.CLARABEL:
        opts = {**CLARABEL_TOLERANCES, "max_iter": 500, **opts}
    try:
        problem.solve(solver=solver, **opts)
    except cp.error.SolverError:
        # The problem object may still hold the previous solve's status, so the
        # failure is reported explicitly instead of read from problem.status.
        return "unknown"
    return _status(problem)


@dataclass
class Result:
    """Solution of one ED or SC-OPF problem."""

    status: str                      # "optimal" or "infeasible"
    cost: float = np.nan             # $/h
    dispatch: np.ndarray = field(default_factory=lambda: np.array([]))   # MW per generator
    lmp: np.ndarray = field(default_factory=lambda: np.array([]))        # $/MWh per bus (ED: one value)
    flows: np.ndarray = field(default_factory=lambda: np.array([]))      # MW per line, intact network
    loading: np.ndarray = field(default_factory=lambda: np.array([]))    # |flow| / rating, intact network
    worst_loading: np.ndarray = field(default_factory=lambda: np.array([]))  # max over all outages
    binding_lines: list[int] = field(default_factory=list)              # at rating, intact network
    binding_outages: list[tuple[int, int]] = field(default_factory=list)  # (outaged line, line at rating)
    solve_time: float = np.nan       # seconds reported by the solver

    @property
    def optimal(self) -> bool:
        return self.status == "optimal"


def _status(problem: cp.Problem) -> str:
    """Map CVXPY's status to "optimal", "infeasible" or "unknown".

    "unknown" means the solver stopped without deciding. With this model it only
    happens within about 1e-4 of the feasibility boundary, where the feasible
    region shrinks to almost a single point and interior-point methods stall.
    """
    if problem.status in (cp.USER_LIMIT, None) or problem.status == cp.SOLVER_ERROR:
        return "unknown"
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
        status = _solve(self.problem, solver, opts)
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


def network_matrices(case: Case, in_service: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Flow matrix F (flows = F theta, MW) and B_bus for the lines in service."""
    lines = np.flatnonzero(in_service)
    incidence = np.zeros((len(lines), case.n_bus))
    incidence[np.arange(len(lines)), case.from_bus[lines]] = 1.0
    incidence[np.arange(len(lines)), case.to_bus[lines]] = -1.0
    flow_matrix = case.base_mva * np.diag(1.0 / case.x[lines]) @ incidence
    b_bus = incidence.T @ np.diag(1.0 / case.x[lines]) @ incidence
    return flow_matrix, b_bus


def splits_network(case: Case, line: int) -> list[int]:
    """Buses cut off from the reference bus if `line` is out (empty list if none)."""
    neighbours = {b: set() for b in range(case.n_bus)}
    for k in range(case.n_line):
        if k != line:
            neighbours[case.from_bus[k]].add(case.to_bus[k])
            neighbours[case.to_bus[k]].add(case.from_bus[k])
    reached, stack = {case.ref_bus}, [case.ref_bus]
    while stack:
        for nxt in neighbours[stack.pop()] - reached:
            reached.add(nxt)
            stack.append(nxt)
    return [b for b in range(case.n_bus) if b not in reached]


class SCOPF:
    """Preventive N-1 security-constrained DC optimal power flow.

    One generator dispatch P must keep every line within its rating in the intact
    network AND after the outage of any single line that leaves the network
    connected. Each case (intact + every secured outage) has its own bus angles
    theta_c, because flows re-route after an outage; P is shared, because the
    dispatch is fixed before the outage happens ("preventive" security).

        min   sum(b_i P_i + c_i P_i^2)
        s.t.  for every case c (intact network and each secured outage):
                C_g P - S_base * B_c theta_c = d               (balance)
                theta_c[ref] = 0
                |S_base * diag(1/x_c) C_c theta_c| <= F_max * rate_scale
              P_min <= P <= P_max

    Outages that cut a bus off cannot be secured by any dispatch: the buses
    beyond them lose supply whatever P is. They are excluded and listed in
    `unsecurable`. Pass contingencies=[] to get plain DC-OPF (intact network only).
    Post-outage limits use the same ratings as normal operation, because this
    case gives identical normal and emergency ratings.
    """

    def __init__(self, case: Case, contingencies: list[int] | None = None):
        self.case = case
        if contingencies is None:
            self.unsecurable = {k: splits_network(case, k) for k in range(case.n_line)
                                if splits_network(case, k)}
            contingencies = [k for k in range(case.n_line) if k not in self.unsecurable]
        else:
            self.unsecurable = {}
        self.contingencies = list(contingencies)

        n_bus, n_gen = case.n_bus, case.n_gen
        gen_map = np.zeros((n_bus, n_gen))
        gen_map[case.gen_bus, np.arange(n_gen)] = 1.0
        self.gen_map = gen_map

        self.demand = cp.Parameter(n_bus, nonneg=True, value=case.demand.copy())
        self.rate_scale = cp.Parameter(nonneg=True, value=1.0)
        self.p = cp.Variable(n_gen)
        self.gen_lower = self.p >= case.p_min
        self.gen_upper = self.p <= case.p_max
        constraints = [self.gen_lower, self.gen_upper]

        # One network copy per case: index 0 is the intact network.
        self.cases = []
        for outage in [None] + self.contingencies:
            in_service = np.ones(case.n_line, dtype=bool)
            if outage is not None:
                in_service[outage] = False
            flow_matrix, b_bus = network_matrices(case, in_service)
            limited = np.isfinite(case.rating[in_service])
            rating = case.rating[in_service][limited]
            theta = cp.Variable(n_bus)
            flows = flow_matrix[limited] @ theta
            c = dict(
                outage=outage, lines=np.flatnonzero(in_service)[limited], theta=theta,
                flow_matrix=flow_matrix[limited], b_bus=b_bus,
                balance=gen_map @ self.p - case.base_mva * b_bus @ theta == self.demand,
                reference=theta[case.ref_bus] == 0,
                upper=flows <= rating * self.rate_scale,
                lower=-flows <= rating * self.rate_scale,
            )
            self.cases.append(c)
            constraints += [c["balance"], c["reference"], c["upper"], c["lower"]]
        self.problem = cp.Problem(cp.Minimize(_cost(case, self.p)), constraints)

    def _set(self, load_scale: float, rate_scale: float, extra_demand: np.ndarray | None) -> None:
        demand = self.case.demand * load_scale
        if extra_demand is not None:
            demand = demand + extra_demand
        self.demand.value = demand
        self.rate_scale.value = rate_scale

    def solve(self, load_scale: float = 1.0, rate_scale: float = 1.0,
              extra_demand: np.ndarray | None = None,
              solver: str = DEFAULT_SOLVER, **opts) -> Result:
        """Solve for scaled demand (plus optional extra MW per bus) and line ratings."""
        self._set(load_scale, rate_scale, extra_demand)
        status = _solve(self.problem, solver, opts)
        if status != "optimal":
            return Result(status=status)

        case = self.case
        # The demand d_k appears in the balance row of EVERY case, so the price at
        # bus k (d cost / d d_k) is the sum of its multipliers across all cases.
        # CVXPY's dual has the sign of d cost / d(lhs - rhs), hence the minus.
        lmp = -sum(np.asarray(c["balance"].dual_value) for c in self.cases)

        loading_by_case = []
        binding_outages = []
        for c in self.cases:
            loading = np.zeros(case.n_line)
            loading[c["lines"]] = np.abs(c["flow_matrix"] @ c["theta"].value) / (
                case.rating[c["lines"]] * rate_scale)
            loading_by_case.append(loading)
            if c["outage"] is not None:
                binding_outages += [(c["outage"], k) for k in np.flatnonzero(loading >= 1 - 1e-6)]
        intact = self.cases[0]
        flows = np.zeros(case.n_line)
        flows[intact["lines"]] = intact["flow_matrix"] @ intact["theta"].value
        return Result(
            status=status,
            cost=float(self.problem.value),
            dispatch=np.asarray(self.p.value).copy(),
            lmp=lmp,
            flows=flows,
            loading=loading_by_case[0],
            worst_loading=np.max(loading_by_case, axis=0),
            # A line is binding when its flow is at the rating; checked on flows,
            # not duals, because interior-point duals are never exactly zero.
            binding_lines=[int(k) for k in np.flatnonzero(loading_by_case[0] >= 1 - 1e-6)],
            binding_outages=binding_outages,
            solve_time=self.problem.solver_stats.solve_time or np.nan,
        )

    def kkt_residual(self) -> float:
        """Largest violation of the KKT conditions at the last solution.

        Uses CVXPY's sign convention (Lagrangian = cost + sum of dual * constraint),
        so it checks the solver's primal and dual values independently of the
        sign flip used for the LMPs. Call it right after solve().
        """
        case = self.case
        p = self.p.value
        mu_lo, mu_hi = self.gen_lower.dual_value, self.gen_upper.dual_value
        grad_p = case.b + 2 * case.c * p - mu_lo + mu_hi
        terms = [max(0.0, (case.p_min - p).max(), (p - case.p_max).max()),
                 np.abs(np.concatenate([mu_lo * (case.p_min - p), mu_hi * (p - case.p_max)])).max()]
        duals = [mu_lo, mu_hi]
        for c in self.cases:
            theta, y = c["theta"].value, c["balance"].dual_value
            mu_up, mu_dn = c["upper"].dual_value, c["lower"].dual_value
            rating = case.rating[c["lines"]] * self.rate_scale.value
            flows = c["flow_matrix"] @ theta
            grad_p = grad_p + self.gen_map.T @ y
            grad_theta = (-case.base_mva * c["b_bus"].T @ y
                          + c["flow_matrix"].T @ (mu_up - mu_dn))
            grad_theta[case.ref_bus] += float(c["reference"].dual_value)
            terms += [
                np.abs(grad_theta).max(),                                          # stationarity in theta_c
                np.abs(self.gen_map @ p - case.base_mva * c["b_bus"] @ theta
                       - self.demand.value).max(),                                 # balance
                max(0.0, (np.abs(flows) - rating).max()),                          # line limits
                np.abs(np.concatenate([mu_up * (flows - rating),
                                       mu_dn * (-flows - rating)])).max(),         # complementarity
            ]
            duals += [mu_up, mu_dn]
        terms.append(np.abs(grad_p).max())                                         # stationarity in P
        terms.append(max(0.0, -min(d.min() for d in duals)))                       # dual feasibility
        return float(max(terms))
