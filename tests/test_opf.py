"""Tests: data loading, model results, prices and experiment helpers."""

from pathlib import Path

import cvxpy as cp
import numpy as np
import pytest

from opf import experiments
from opf.case import load_case
from opf.model import SCOPF, EconomicDispatch, network_matrices

CASE = load_case(Path(__file__).resolve().parents[1] / "data" / "case30.m")


@pytest.fixture(scope="module")
def scopf() -> SCOPF:
    return SCOPF(CASE)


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
    _, b_bus = network_matrices(CASE, np.ones(CASE.n_line, dtype=bool))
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


# ------------------------------------------------------------------ SC-OPF
def test_contingency_set(scopf: SCOPF) -> None:
    assert len(scopf.contingencies) == 38
    isolated = {CASE.line_name(k): [int(CASE.bus_ids[b]) for b in buses]
                for k, buses in scopf.unsecurable.items()}
    assert isolated == {"9-11": [11], "12-13": [13], "25-26": [26]}


def test_without_contingencies_is_plain_dcopf() -> None:
    r = SCOPF(CASE, contingencies=[]).solve()
    assert r.cost == pytest.approx(EconomicDispatch(CASE).solve().cost, abs=1e-6)
    np.testing.assert_allclose(r.lmp, 3.789196, atol=1e-5)
    assert r.binding_lines == [] and r.binding_outages == []


def test_scopf_base_case(scopf: SCOPF) -> None:
    r = scopf.solve()
    assert r.cost == pytest.approx(565.3527, abs=1e-3)
    np.testing.assert_allclose(r.dispatch, [45.55, 59.20, 22.58, 29.00, 16.44, 16.44], atol=5e-3)
    assert r.binding_lines == []                       # intact network not congested
    assert [(CASE.line_name(a), CASE.line_name(b)) for a, b in r.binding_outages] == [("28-27", "25-27")]
    assert r.lmp.min() == pytest.approx(3.7337, abs=1e-3)
    assert r.lmp.max() == pytest.approx(3.8219, abs=1e-3)


def test_dispatch_is_secure_for_every_outage(scopf: SCOPF) -> None:
    # Re-check independently: with the SC-OPF dispatch, solve the DC power flow
    # for each secured outage and confirm no line exceeds its rating.
    r = scopf.solve(rate_scale=0.95)
    gen_map = np.zeros((CASE.n_bus, CASE.n_gen))
    gen_map[CASE.gen_bus, np.arange(CASE.n_gen)] = 1
    injection = gen_map @ r.dispatch - CASE.demand
    keep = [b for b in range(CASE.n_bus) if b != CASE.ref_bus]
    for outage in scopf.contingencies:
        in_service = np.ones(CASE.n_line, dtype=bool)
        in_service[outage] = False
        flow_matrix, b_bus = network_matrices(CASE, in_service)
        theta = np.zeros(CASE.n_bus)
        theta[keep] = np.linalg.solve(CASE.base_mva * b_bus[np.ix_(keep, keep)], injection[keep])
        flows = flow_matrix @ theta
        assert np.all(np.abs(flows) <= CASE.rating[in_service] * 0.95 + 1e-6)


def test_bus8_pocket_sets_the_limits(scopf: SCOPF) -> None:
    # Bus 8 (30 MW, no generator) is fed by two 32 MW lines; after losing one,
    # the other carries all 30 MW, so ratings must be >= 30/32 of nominal.
    assert scopf.solve(rate_scale=30 / 32 + 1e-3).optimal
    assert scopf.solve(rate_scale=30 / 32 - 1e-3).status == "infeasible"


def test_power_balance_and_limits(scopf: SCOPF) -> None:
    r = scopf.solve(rate_scale=0.95)
    assert r.dispatch.sum() == pytest.approx(CASE.demand.sum(), abs=1e-6)   # lossless network
    assert np.all(r.worst_loading <= 1 + 1e-7)
    assert np.all(r.dispatch >= CASE.p_min - 1e-7) and np.all(r.dispatch <= CASE.p_max + 1e-7)


@pytest.mark.parametrize("load,rate", [(1.0, 1.0), (1.0, 0.95), (1.05, 1.0)])
def test_kkt_conditions_hold(scopf: SCOPF, load: float, rate: float) -> None:
    scopf.solve(load_scale=load, rate_scale=rate)
    assert scopf.kkt_residual() < 1e-7


@pytest.mark.parametrize("rate", [1.0, 0.95])
def test_second_solver_agrees(scopf: SCOPF, rate: float) -> None:
    main = scopf.solve(rate_scale=rate)
    other = scopf.solve(rate_scale=rate, solver=cp.OSQP, **experiments.OSQP_SETTINGS)
    assert other.cost == pytest.approx(main.cost, abs=1e-4)
    np.testing.assert_allclose(other.lmp, main.lmp, atol=1e-4)


# ------------------------------------------------------------- experiments
def test_price_is_marginal_cost() -> None:
    # The SC-OPF price is the sum of a bus's balance multipliers over all cases;
    # a finite-difference cost increase must converge to it.
    for rate in (1.0, 0.95):
        small = experiments.price_check(CASE, bus=8, rate_scale=rate, steps=(0.001,))[0]
        assert small["cost_increase_per_mw"] == pytest.approx(small["lmp"], rel=1e-3)


def test_generator_limit_demands() -> None:
    kinks = {g: d for g, _, d in experiments.generator_limit_demands(CASE)}
    assert kinks[4] == pytest.approx(250.29, abs=0.01)
    assert kinks[1] == pytest.approx(318.60, abs=0.01)
    assert kinks[3] == pytest.approx(CASE.p_max.sum(), abs=0.01)   # last one = total capacity


def test_rating_boundaries() -> None:
    assert experiments.first_binding_scale(CASE) == pytest.approx(1.2060, abs=1e-3)
    assert experiments.infeasibility_scale(CASE) == pytest.approx(30 / 32, abs=1e-4)


def test_load_boundaries() -> None:
    total = CASE.demand.sum()
    assert experiments.first_binding_load(CASE) * total == pytest.approx(178.2, abs=0.1)
    assert experiments.max_secure_load(CASE) * total == pytest.approx(total * 32 / 30, abs=0.05)


def test_sweeps() -> None:
    sweep = experiments.rating_sweep(CASE)
    assert len(sweep) == 81
    assert sweep[0]["binding_after_outage"] == ""                 # 130% ratings: no limit binds
    assert next(r for r in sweep if r["scale"] == 1.0)["binding_after_outage"] == "28-27 out>25-27"
    assert sweep[-1]["status"] == "infeasible"                    # 90%: below 30/32
    demand = experiments.ed_demand_sweep(CASE)
    prices = [r["price"] for r in demand]
    assert all(b >= a for a, b in zip(prices, prices[1:]))       # price rises with demand


def test_network_demand_sweep() -> None:
    by_scale = {r["scale"]: r for r in experiments.network_demand_sweep(CASE)}
    assert by_scale[0.9]["network_cost"] == pytest.approx(0, abs=1e-6)
    assert by_scale[1.05]["network_cost"] > 0.4                  # security costs money
    assert by_scale[1.1]["status"] == "infeasible"               # beyond 201.8 MW
    assert by_scale[1.1]["ed_status"] == "optimal"               # generation is not the limit
