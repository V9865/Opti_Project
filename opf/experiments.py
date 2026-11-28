"""Experiments: validation, rating and demand sweeps, boundaries and price checks.

Every function returns plain Python data; run_all.py writes it to results/.
"""

from __future__ import annotations

import warnings

import cvxpy as cp
import numpy as np

from opf.case import Case
from opf.model import DCOPF, EconomicDispatch

def _osqp_settings() -> dict:
    """Tight OSQP settings; the polish option was renamed in OSQP 1.0."""
    from importlib.metadata import version
    major = int(version("osqp").split(".")[0])
    polish = "polishing" if major >= 1 else "polish"
    return {"eps_abs": 1e-8, "eps_rel": 1e-8, "max_iter": 1_000_000, polish: True}


OSQP_SETTINGS = _osqp_settings()


def validation(case: Case) -> list[dict]:
    """Check Clarabel against a second solver (OSQP) and against the KKT conditions."""
    rows = []
    ed = EconomicDispatch(case)
    # Base case (all generators inside their limits) and 300 MW (some at P_max),
    # so the KKT check is exercised with binding generator limits as well.
    for label, load in [("base", 1.0), ("300 MW", 300 / case.demand.sum())]:
        main = ed.solve(load_scale=load)
        kkt = ed.kkt_residual()
        other = ed.solve(load_scale=load, solver=cp.OSQP, **OSQP_SETTINGS)
        rows.append(dict(
            problem="ED", scenario=label, cost=main.cost,
            osqp_cost_diff=abs(other.cost - main.cost),
            osqp_max_dp=np.abs(other.dispatch - main.dispatch).max(),
            osqp_max_dlmp=np.abs(other.lmp - main.lmp).max(),
            kkt_residual=kkt,
            solve_time_ms=1e3 * main.solve_time,
        ))

    dc = DCOPF(case)
    for label, load, rate in [("base", 1.0, 1.0), ("ratings 75%", 1.0, 0.75),
                              ("ratings 72%", 1.0, 0.72), ("load 120%", 1.2, 1.0)]:
        main = dc.solve(load_scale=load, rate_scale=rate)
        kkt = dc.kkt_residual()
        other = dc.solve(load_scale=load, rate_scale=rate, solver=cp.OSQP, **OSQP_SETTINGS)
        rows.append(dict(
            problem="DC-OPF", scenario=label, cost=main.cost,
            osqp_cost_diff=abs(other.cost - main.cost),
            osqp_max_dp=np.abs(other.dispatch - main.dispatch).max(),
            osqp_max_dlmp=np.abs(other.lmp - main.lmp).max(),
            kkt_residual=kkt,
            solve_time_ms=1e3 * main.solve_time,
        ))
    return rows


def congestion_sweep(case: Case, start: float = 1.0, stop: float = 0.70,
                     step: float = 0.005) -> list[dict]:
    """Scale every line rating from `start` down to `stop` and record the results."""
    model = DCOPF(case)
    rows = []
    for scale in np.round(np.arange(start, stop - 1e-9, -step), 3):
        r = model.solve(rate_scale=scale)
        row = dict(scale=float(scale), status=r.status)
        if r.optimal:
            row.update(
                cost=r.cost, lmp_min=r.lmp.min(), lmp_max=r.lmp.max(),
                lmp_spread=r.lmp.max() - r.lmp.min(),
                binding_lines=";".join(case.line_name(k) for k in r.binding_lines),
                **{f"P{i + 1}": v for i, v in enumerate(r.dispatch)},
                **{f"lmp_bus{case.bus_ids[k]}": v for k, v in enumerate(r.lmp)},
            )
        rows.append(row)
    return rows


def ed_demand_sweep(case: Case, start: float = 0.5, stop: float = 1.75,
                    step: float = 0.025) -> list[dict]:
    """Economic dispatch (no network) for load scale factors from `start` to `stop`.

    Shows how the single system price rises with total demand and where each
    generator reaches its limit. It says nothing about the network: for that,
    see network_demand_sweep().
    """
    model = EconomicDispatch(case)
    rows = []
    for scale in np.round(np.arange(start, stop + 1e-9, step), 3):
        r = model.solve(load_scale=scale)
        row = dict(scale=float(scale), demand_mw=case.demand.sum() * scale, status=r.status)
        if r.optimal:
            mu_lo, mu_hi = model.limit_multipliers()
            row.update(cost=r.cost, price=r.lmp[0],
                       **{f"P{i + 1}": v for i, v in enumerate(r.dispatch)},
                       **{f"mu_upper{i + 1}": v for i, v in enumerate(mu_hi)})
        rows.append(row)
    return rows


def network_demand_sweep(case: Case, start: float = 0.5, stop: float = 1.75,
                         step: float = 0.025, rate_scale: float = 1.0) -> list[dict]:
    """DC-OPF for the same load scale factors, with the full network and line limits.

    Every bus load is scaled by the same factor. The cost difference from
    economic dispatch is the cost of congestion, and the LMP spread shows how
    far nodal prices separate.
    """
    network, no_network = DCOPF(case), EconomicDispatch(case)
    rows = []
    for scale in np.round(np.arange(start, stop + 1e-9, step), 3):
        r = network.solve(load_scale=scale, rate_scale=rate_scale)
        e = no_network.solve(load_scale=scale)
        row = dict(scale=float(scale), demand_mw=case.demand.sum() * scale, status=r.status,
                   ed_status=e.status, ed_cost=e.cost if e.optimal else np.nan)
        if r.optimal:
            row.update(
                cost=r.cost, congestion_cost=r.cost - e.cost,
                lmp_min=r.lmp.min(), lmp_max=r.lmp.max(), lmp_spread=r.lmp.max() - r.lmp.min(),
                binding_lines=";".join(case.line_name(k) for k in r.binding_lines),
                **{f"lmp_bus{case.bus_ids[k]}": v for k, v in enumerate(r.lmp)},
            )
        rows.append(row)
    return rows


def generator_limit_demands(case: Case) -> list[tuple[int, float, float]]:
    """(generator, price, total demand) at which each generator reaches P_max.

    From the KKT conditions, at price lam every generator produces
    clip((lam - b_i) / (2 c_i), P_min, P_max). Generator j hits its limit at
    lam_j = b_j + 2 c_j P_max_j, and the demand at that price is the sum of
    all outputs. These are the kinks in the price-demand curve.
    """
    out = []
    for j in range(case.n_gen):
        lam = case.b[j] + 2 * case.c[j] * case.p_max[j]
        demand = np.clip((lam - case.b) / (2 * case.c), case.p_min, case.p_max).sum()
        out.append((j + 1, float(lam), float(demand)))
    return sorted(out, key=lambda item: item[2])


def boundary(case: Case, low: float, high: float, test, vary: str = "rate",
             tol: float = 1e-5) -> float:
    """Bisect for the scale factor where test(result) switches.

    test(result) must be True at `high` and False at `low`. `vary` chooses which
    factor changes: "rate" (line ratings) or "load" (every bus demand). A solve
    that ends "unknown" (possible only right at the feasibility boundary) is not
    "optimal", so every test below counts it on the infeasible side.
    """
    model = DCOPF(case)
    while high - low > tol:
        mid = 0.5 * (low + high)
        with warnings.catch_warnings():
            # Right at the feasibility boundary the solver may report reduced
            # accuracy; that is expected here and does not change the answer.
            warnings.simplefilter("ignore")
            result = model.solve(rate_scale=mid) if vary == "rate" else model.solve(load_scale=mid)
        if test(result):
            high = mid
        else:
            low = mid
    return 0.5 * (low + high)


def first_congestion_scale(case: Case) -> float:
    """Largest rating scale at which some line becomes binding (base demand)."""
    return boundary(case, 0.70, 1.0, lambda r: r.optimal and not r.binding_lines)


def infeasibility_scale(case: Case) -> float:
    """Rating scale below which no dispatch can meet the base demand."""
    return boundary(case, 0.50, 1.0, lambda r: r.optimal)


def first_congestion_load(case: Case) -> float:
    """Smallest load scale at which some line becomes binding (full ratings)."""
    # test is True on the high side, so ask "is it congested or infeasible?"
    return boundary(case, 0.5, 2.0, lambda r: not (r.optimal and not r.binding_lines), vary="load")


def max_network_load(case: Case) -> float:
    """Largest load scale the network can carry within its line ratings."""
    return boundary(case, 0.5, 2.0, lambda r: not r.optimal, vary="load")


def price_check(case: Case, bus: int, rate_scale: float = 1.0,
                steps: tuple[float, ...] = (1.0, 0.1, 0.01, 0.001)) -> list[dict]:
    """Add a little demand at one bus and compare the cost increase per MW with its LMP.

    The LMP is a derivative: the cost of the next small amount of power. For a
    small step the cost increase per MW matches it. A large step can push other
    lines to their limits, which raises the cost faster than the LMP predicts.
    The extra demand is a parameter value, so one compiled model serves all steps.
    """
    k = int(np.flatnonzero(case.bus_ids == bus)[0])
    model = DCOPF(case)
    base = model.solve(rate_scale=rate_scale)
    rows = []
    for step in steps:
        extra = np.zeros(case.n_bus)
        extra[k] = step
        perturbed = model.solve(rate_scale=rate_scale, extra_demand=extra)
        rows.append(dict(
            bus=bus, rate_scale=rate_scale, step_mw=step, lmp=base.lmp[k],
            cost_increase_per_mw=(perturbed.cost - base.cost) / step,
            binding_lines_after=";".join(case.line_name(j) for j in perturbed.binding_lines),
        ))
    return rows
