"""Experiments: validation, rating and demand sweeps, boundaries and price checks.

The network model throughout is the N-1 security-constrained DC-OPF (SCOPF).

Every function returns plain Python data; run_all.py writes it to results/.
"""

from __future__ import annotations

import warnings

import cvxpy as cp
import numpy as np

from opf.case import Case
from opf.model import SCOPF, EconomicDispatch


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

    sc = SCOPF(case)
    for label, load, rate in [("base", 1.0, 1.0), ("ratings 95%", 1.0, 0.95),
                              ("load 105%", 1.05, 1.0)]:
        main = sc.solve(load_scale=load, rate_scale=rate)
        kkt = sc.kkt_residual()
        other = sc.solve(load_scale=load, rate_scale=rate, solver=cp.OSQP, **OSQP_SETTINGS)
        rows.append(dict(
            problem="SC-OPF", scenario=label, cost=main.cost,
            osqp_cost_diff=abs(other.cost - main.cost),
            osqp_max_dp=np.abs(other.dispatch - main.dispatch).max(),
            osqp_max_dlmp=np.abs(other.lmp - main.lmp).max(),
            kkt_residual=kkt,
            solve_time_ms=1e3 * main.solve_time,
        ))
    return rows


def _binding_text(case: Case, result) -> tuple[str, str]:
    """Binding lines in the intact network, and 'outage>line' pairs after outages."""
    intact = ";".join(case.line_name(k) for k in result.binding_lines)
    outages = ";".join(f"{case.line_name(a)} out>{case.line_name(b)}"
                       for a, b in result.binding_outages)
    return intact, outages


def rating_sweep(case: Case, start: float = 1.30, stop: float = 0.90,
                 step: float = 0.005) -> list[dict]:
    """SC-OPF with every line rating scaled from `start` down to `stop` (base demand)."""
    model = SCOPF(case)
    rows = []
    for scale in np.round(np.arange(start, stop - 1e-9, -step), 3):
        r = model.solve(rate_scale=scale)
        row = dict(scale=float(scale), status=r.status)
        if r.optimal:
            intact, outages = _binding_text(case, r)
            row.update(
                cost=r.cost, lmp_min=r.lmp.min(), lmp_max=r.lmp.max(),
                lmp_spread=r.lmp.max() - r.lmp.min(),
                binding_intact=intact, binding_after_outage=outages,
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
    """SC-OPF for the same load scale factors, compared with economic dispatch.

    Every bus load is scaled by the same factor. The cost difference from
    economic dispatch is what the network and N-1 security add, and the LMP
    spread shows how far nodal prices separate.
    """
    network, no_network = SCOPF(case), EconomicDispatch(case)
    rows = []
    for scale in np.round(np.arange(start, stop + 1e-9, step), 3):
        r = network.solve(load_scale=scale, rate_scale=rate_scale)
        e = no_network.solve(load_scale=scale)
        row = dict(scale=float(scale), demand_mw=case.demand.sum() * scale, status=r.status,
                   ed_status=e.status, ed_cost=e.cost if e.optimal else np.nan)
        if r.optimal:
            intact, outages = _binding_text(case, r)
            row.update(
                cost=r.cost, network_cost=r.cost - e.cost,
                lmp_min=r.lmp.min(), lmp_max=r.lmp.max(), lmp_spread=r.lmp.max() - r.lmp.min(),
                binding_intact=intact, binding_after_outage=outages,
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
    that ends "unknown" (only possible within about 1e-4 of the feasibility
    boundary) counts as infeasible, the safe side.
    """
    model = SCOPF(case)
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


def _unconstrained(result) -> bool:
    """Optimal with no line at its rating, in the intact network or after any outage."""
    return result.optimal and not result.binding_lines and not result.binding_outages


def first_binding_scale(case: Case) -> float:
    """Largest rating scale at which a line limit (intact or post-outage) binds."""
    return boundary(case, 0.5, 2.0, _unconstrained)


def infeasibility_scale(case: Case) -> float:
    """Rating scale below which no dispatch is N-1 secure."""
    return boundary(case, 0.5, 2.0, lambda r: r.optimal)


def first_binding_load(case: Case) -> float:
    """Smallest load scale at which a line limit (intact or post-outage) binds."""
    return boundary(case, 0.3, 2.0, lambda r: not _unconstrained(r), vary="load")


def max_secure_load(case: Case) -> float:
    """Largest load scale for which an N-1 secure dispatch exists."""
    return boundary(case, 0.3, 2.0, lambda r: not r.optimal, vary="load")


def price_check(case: Case, bus: int, rate_scale: float = 1.0,
                steps: tuple[float, ...] = (1.0, 0.1, 0.01, 0.001)) -> list[dict]:
    """Add a little demand at one bus and compare the cost increase per MW with its LMP.

    The LMP is a derivative: the cost of the next small amount of power. For a
    small step the cost increase per MW matches it. A large step can change which
    limits bind, which changes the cost faster than the LMP predicts.
    """
    k = int(np.flatnonzero(case.bus_ids == bus)[0])
    model = SCOPF(case)
    base = model.solve(rate_scale=rate_scale)
    rows = []
    for step in steps:
        extra = np.zeros(case.n_bus)
        extra[k] = step
        perturbed = model.solve(rate_scale=rate_scale, extra_demand=extra)
        rows.append(dict(
            bus=bus, rate_scale=rate_scale, step_mw=step, lmp=base.lmp[k],
            status_after=perturbed.status,
            cost_increase_per_mw=(perturbed.cost - base.cost) / step,
            binding_after_outage=";".join(f"{case.line_name(a)} out>{case.line_name(b)}"
                                          for a, b in perturbed.binding_outages),
        ))
    return rows
