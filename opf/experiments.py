"""Experiments: validation, congestion sweep, demand sweep and price checks.

Every function returns plain Python data; run_all.py writes it to results/.
"""

from __future__ import annotations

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
    main = ed.solve()
    other = ed.solve(solver=cp.OSQP, **OSQP_SETTINGS)
    marginal = case.b + 2 * case.c * main.dispatch
    rows.append(dict(
        problem="ED", scenario="base", cost=main.cost,
        osqp_cost_diff=abs(other.cost - main.cost),
        osqp_max_dp=np.abs(other.dispatch - main.dispatch).max(),
        osqp_max_dlmp=np.abs(other.lmp - main.lmp).max(),
        # ED check: every generator strictly inside its limits runs at marginal cost = price
        kkt_residual=np.abs(marginal - main.lmp[0]).max(),
        solve_time_ms=1e3 * main.solve_time,
    ))

    dc = DCOPF(case)
    for label, load, rate in [("base", 1.0, 1.0), ("ratings 75%", 1.0, 0.75),
                              ("ratings 72%", 1.0, 0.72), ("load 120%", 1.2, 1.0)]:
        main = dc.solve(load_scale=load, rate_scale=rate)
        kkt = dc.kkt_residual(main, rate)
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


def demand_sweep(case: Case, start: float = 0.5, stop: float = 1.75,
                 step: float = 0.025) -> list[dict]:
    """Economic dispatch for load scale factors from `start` to `stop`."""
    model = EconomicDispatch(case)
    rows = []
    for scale in np.round(np.arange(start, stop + 1e-9, step), 3):
        r = model.solve(load_scale=scale)
        row = dict(scale=float(scale), demand_mw=case.demand.sum() * scale, status=r.status)
        if r.optimal:
            row.update(cost=r.cost, price=r.lmp[0],
                       **{f"P{i + 1}": v for i, v in enumerate(r.dispatch)})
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


def boundary(case: Case, low: float, high: float, test, tol: float = 1e-5) -> float:
    """Bisect for the rating scale where test(result) changes from True (high) to False (low)."""
    model = DCOPF(case)
    while high - low > tol:
        mid = 0.5 * (low + high)
        if test(model.solve(rate_scale=mid)):
            high = mid
        else:
            low = mid
    return 0.5 * (low + high)


def first_congestion_scale(case: Case) -> float:
    """Largest rating scale at which some line becomes binding."""
    return boundary(case, 0.70, 1.0, lambda r: r.optimal and not r.binding_lines)


def infeasibility_scale(case: Case) -> float:
    """Rating scale below which no dispatch can meet the demand."""
    return boundary(case, 0.50, 1.0, lambda r: r.optimal)


def price_check(case: Case, bus: int, rate_scale: float = 1.0,
                steps: tuple[float, ...] = (1.0, 0.1, 0.01, 0.001)) -> list[dict]:
    """Add a little demand at one bus and compare the cost increase per MW with its LMP.

    The LMP is a derivative: the cost of the next small amount of power. For a
    small step the cost increase per MW matches it. A large step can push other
    lines to their limits, which raises the cost faster than the LMP predicts.
    """
    k = int(np.flatnonzero(case.bus_ids == bus)[0])
    base = DCOPF(case).solve(rate_scale=rate_scale)
    rows = []
    for step in steps:
        perturbed_case = Case(**{**case.__dict__, "demand": case.demand.copy()})
        perturbed_case.demand[k] += step
        perturbed = DCOPF(perturbed_case).solve(rate_scale=rate_scale)
        rows.append(dict(
            bus=bus, rate_scale=rate_scale, step_mw=step, lmp=base.lmp[k],
            cost_increase_per_mw=(perturbed.cost - base.cost) / step,
            binding_lines_after=";".join(case.line_name(j) for j in perturbed.binding_lines),
        ))
    return rows
