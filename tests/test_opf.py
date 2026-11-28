"""Tests: data loading, model results, prices and experiment helpers."""

from pathlib import Path

import cvxpy as cp
import numpy as np
import pytest

from opf import experiments
from opf.case import Case, load_case
from opf.model import DCOPF, EconomicDispatch, network_matrices

CASE = load_case(Path(__file__).resolve().parents[1] / "data" / "case30.m")


@pytest.fixture(scope="module")
def dcopf() -> DCOPF:
    return DCOPF(CASE)


# ----------------------------------------------------------------- data
def test_case_dimensions() -> None:
    assert (CASE.n_bus, CASE.n_gen, CASE.n_line) == (30, 6, 41)
    assert CASE.demand.sum() == pytest.approx(189.2)
    assert CASE.base_mva == 100
    assert CASE.bus_ids[CASE.ref_bus] == 1


def test_generator_data() -> None:
    np.testing.assert_allclose(CASE.b, [2.0, 1.75, 1.0, 3.25, 3.0, 3.0])
    np.testing.assert_allclose(CASE.c, [0.02, 0.0175, 0.0625, 0.00834, 0.025, 0.025])
    np.testing.assert_allclose(CASE.p_max, [80, 80, 50, 55, 30, 40])
    assert list(CASE.bus_ids[CASE.gen_bus]) == [1, 2, 22, 27, 23, 13]


def test_all_lines_have_finite_ratings() -> None:
    assert np.all(np.isfinite(CASE.rating))
    assert CASE.rating.min() >= 16 and CASE.rating.max() <= 130


def test_b_bus_has_rank_n_minus_one() -> None:
    _, b_bus = network_matrices(CASE)
    assert np.linalg.matrix_rank(b_bus) == CASE.n_bus - 1


# ----------------------------------------------------- economic dispatch
def test_economic_dispatch_base_case() -> None:
    r = EconomicDispatch(CASE).solve()
    assert r.optimal
    assert r.cost == pytest.approx(565.2060, abs=1e-3)
    assert r.lmp[0] == pytest.approx(3.7892, abs=1e-4)
    np.testing.assert_allclose(r.dispatch, [44.73, 58.26, 22.31, 32.33, 15.78, 15.78], atol=5e-3)


def test_equal_marginal_cost() -> None:
    r = EconomicDispatch(CASE).solve()
    marginal = CASE.b + 2 * CASE.c * r.dispatch
    np.testing.assert_allclose(marginal, r.lmp[0], atol=1e-6)


def test_generator_at_limit_has_lower_marginal_cost() -> None:
    # At 300 MW some generators are at P_max; KKT says their marginal cost <= price.
    r = EconomicDispatch(CASE).solve(load_scale=300 / 189.2)
    marginal = CASE.b + 2 * CASE.c * r.dispatch
    at_max = r.dispatch >= CASE.p_max - 1e-6
    assert at_max.any()
    assert np.all(marginal[at_max] <= r.lmp[0] + 1e-6)
    np.testing.assert_allclose(marginal[~at_max], r.lmp[0], atol=1e-5)


def test_economic_dispatch_kkt_with_binding_limits() -> None:
    # At 300 MW generators 2, 4 and 5 are at P_max. The KKT check must use their
    # multipliers: marginal cost = price - mu_upper, not marginal cost = price.
    model = EconomicDispatch(CASE)
    r = model.solve(load_scale=300 / CASE.demand.sum())
    mu_lower, mu_upper = model.limit_multipliers()
    marginal = CASE.b + 2 * CASE.c * r.dispatch
    at_max = r.dispatch >= CASE.p_max - 1e-6
    assert list(np.flatnonzero(at_max) + 1) == [2, 4, 5]
    np.testing.assert_allclose(marginal, r.lmp[0] - mu_upper + mu_lower, atol=1e-6)
    assert np.all(mu_upper[at_max] > 0.1) and np.all(mu_upper[~at_max] < 1e-6)
    assert model.kkt_residual() < 1e-7


def test_economic_dispatch_infeasible_above_capacity() -> None:
    assert EconomicDispatch(CASE).solve(load_scale=340 / 189.2).status == "infeasible"


# ------------------------------------------------------------------ DC-OPF
def test_dcopf_base_equals_economic_dispatch(dcopf: DCOPF) -> None:
    r = dcopf.solve()
    assert r.cost == pytest.approx(EconomicDispatch(CASE).solve().cost, abs=1e-6)
    np.testing.assert_allclose(r.lmp, 3.789196, atol=1e-5)
    assert r.binding_lines == []
    assert r.loading.max() == pytest.approx(0.764, abs=1e-3)


def test_dcopf_congested_75(dcopf: DCOPF) -> None:
    r = dcopf.solve(rate_scale=0.75)
    assert r.cost == pytest.approx(565.9656, abs=1e-3)
    assert r.lmp.min() == pytest.approx(3.6524, abs=1e-3)
    assert r.lmp.max() == pytest.approx(7.1828, abs=1e-3)
    assert sorted(CASE.line_name(k) for k in r.binding_lines) == ["25-27", "6-8"]


def test_dcopf_infeasible_at_70(dcopf: DCOPF) -> None:
    assert dcopf.solve(rate_scale=0.70).status == "infeasible"


def test_power_balance_and_limits(dcopf: DCOPF) -> None:
    r = dcopf.solve(rate_scale=0.72)
    assert r.dispatch.sum() == pytest.approx(CASE.demand.sum(), abs=1e-6)   # lossless network
    assert np.all(r.loading <= 1 + 1e-7)
    assert np.all(r.dispatch >= CASE.p_min - 1e-7) and np.all(r.dispatch <= CASE.p_max + 1e-7)


@pytest.mark.parametrize("rate", [1.0, 0.75, 0.72])
def test_kkt_conditions_hold(dcopf: DCOPF, rate: float) -> None:
    dcopf.solve(rate_scale=rate)
    assert dcopf.kkt_residual() < 1e-7


@pytest.mark.parametrize("rate", [1.0, 0.75])
def test_flows_match_independent_power_flow(dcopf: DCOPF, rate: float) -> None:
    # Take only the dispatch from the optimiser, solve the DC power flow
    # B theta = injection directly, and compare flows and limits.
    r = dcopf.solve(rate_scale=rate)
    flow_matrix, b_bus = network_matrices(CASE)
    gen_map = np.zeros((CASE.n_bus, CASE.n_gen))
    gen_map[CASE.gen_bus, np.arange(CASE.n_gen)] = 1
    injection = gen_map @ r.dispatch - CASE.demand
    keep = [b for b in range(CASE.n_bus) if b != CASE.ref_bus]
    theta = np.zeros(CASE.n_bus)
    theta[keep] = np.linalg.solve(CASE.base_mva * b_bus[np.ix_(keep, keep)], injection[keep])
    flows = flow_matrix @ theta
    np.testing.assert_allclose(flows, r.flows, atol=1e-6)
    assert np.all(np.abs(flows) <= CASE.rating * rate + 1e-6)


def test_extra_demand_matches_a_rebuilt_model(dcopf: DCOPF) -> None:
    # Extra demand set through the parameter must give the same answer as a
    # model built from scratch with that demand in the data.
    extra = np.zeros(CASE.n_bus)
    extra[np.flatnonzero(CASE.bus_ids == 8)[0]] = 1.0
    via_parameter = dcopf.solve(rate_scale=0.75, extra_demand=extra)
    rebuilt = DCOPF(Case(**{**CASE.__dict__, "demand": CASE.demand + extra})).solve(rate_scale=0.75)
    assert via_parameter.optimal and rebuilt.optimal
    assert via_parameter.cost == pytest.approx(rebuilt.cost, abs=1e-8)
    np.testing.assert_allclose(via_parameter.lmp, rebuilt.lmp, atol=1e-7)


@pytest.mark.filterwarnings("ignore:Solution may be inaccurate")
def test_failed_solve_is_unknown_not_stale(dcopf: DCOPF) -> None:
    # After a good solve, a solve stopped by its iteration limit must report
    # "unknown" instead of returning the previous result.
    assert dcopf.solve().optimal
    stopped = dcopf.solve(rate_scale=0.75, max_iter=1)
    assert stopped.status == "unknown"
    assert np.isnan(stopped.cost)


@pytest.mark.parametrize("rate", [1.0, 0.75])
def test_second_solver_agrees(dcopf: DCOPF, rate: float) -> None:
    main = dcopf.solve(rate_scale=rate)
    other = dcopf.solve(rate_scale=rate, solver=cp.OSQP, **experiments.OSQP_SETTINGS)
    assert other.cost == pytest.approx(main.cost, abs=1e-4)
    np.testing.assert_allclose(other.lmp, main.lmp, atol=1e-4)


# ------------------------------------------------------------- experiments
def test_price_is_marginal_cost() -> None:
    for rate in (1.0, 0.75):
        small = experiments.price_check(CASE, bus=8, rate_scale=rate, steps=(0.001,))[0]
        assert small["cost_increase_per_mw"] == pytest.approx(small["lmp"], rel=1e-3)


def test_generator_limit_demands() -> None:
    kinks = {g: d for g, _, d in experiments.generator_limit_demands(CASE)}
    assert kinks[4] == pytest.approx(250.29, abs=0.01)
    assert kinks[1] == pytest.approx(318.60, abs=0.01)
    assert kinks[3] == pytest.approx(CASE.p_max.sum(), abs=0.01)   # last one = total capacity


def test_boundaries() -> None:
    assert experiments.first_congestion_scale(CASE) == pytest.approx(0.7644, abs=1e-3)
    assert experiments.infeasibility_scale(CASE) == pytest.approx(0.7167, abs=1e-3)


def test_sweeps() -> None:
    sweep = experiments.congestion_sweep(CASE)
    assert len(sweep) == 61
    assert sweep[0]["binding_lines"] == ""
    assert next(r for r in sweep if r["scale"] == 0.76)["binding_lines"] == "6-8"
    assert sweep[-1]["status"] == "infeasible"
    demand = experiments.ed_demand_sweep(CASE)
    prices = [r["price"] for r in demand]
    assert all(b >= a for a, b in zip(prices, prices[1:]))   # price rises with demand


def test_network_demand_sweep() -> None:
    rows = experiments.network_demand_sweep(CASE)
    by_scale = {r["scale"]: r for r in rows}
    assert by_scale[1.0]["binding_lines"] == ""
    assert by_scale[1.0]["congestion_cost"] == pytest.approx(0, abs=1e-6)
    assert by_scale[1.2]["binding_lines"] == "25-27"
    assert by_scale[1.35]["congestion_cost"] > 1          # congestion costs money
    assert by_scale[1.35]["lmp_spread"] > 1               # and separates the prices
    assert by_scale[1.5]["status"] == "infeasible"        # network limit, not generation
    assert by_scale[1.5]["ed_status"] == "optimal"


def test_load_boundaries() -> None:
    total = CASE.demand.sum()
    assert experiments.first_congestion_load(CASE) * total == pytest.approx(222.3, abs=0.1)
    assert experiments.max_network_load(CASE) * total == pytest.approx(259.5, abs=0.1)


def test_constant_cost_term_is_added() -> None:
    # A constant a_i shifts the cost but not the dispatch or the prices.
    base = EconomicDispatch(CASE).solve()
    shifted_case = Case(**{**CASE.__dict__, "a": CASE.a + 10.0})
    shifted = DCOPF(shifted_case).solve()
    assert shifted.cost == pytest.approx(base.cost + 10.0 * CASE.n_gen, abs=1e-6)
    np.testing.assert_allclose(shifted.dispatch, base.dispatch, atol=1e-6)


def test_negative_bus_demand_is_accepted(dcopf: DCOPF) -> None:
    # A bus may have negative demand (net injection); total demand is unchanged here.
    extra = np.zeros(CASE.n_bus)
    k = int(np.flatnonzero(CASE.demand == 0)[0])
    extra[k], extra[np.argmax(CASE.demand)] = -1.0, 1.0
    assert dcopf.solve(extra_demand=extra).optimal
