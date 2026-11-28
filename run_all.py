"""Run every experiment, save tables and figures to results/, and print a summary.

    python run_all.py
"""

from __future__ import annotations

import csv
import sys
import time
from pathlib import Path

import numpy as np

from opf import experiments, plots
from opf.case import load_case
from opf.model import DCOPF, EconomicDispatch

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
LINE = "=" * 64


def write_csv(rows: list[dict], name: str) -> None:
    fields: list[str] = []
    for row in rows:
        fields += [k for k in row if k not in fields]
    with open(RESULTS / name, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")   # safe when redirected on Windows
    RESULTS.mkdir(exist_ok=True)
    start = time.perf_counter()
    case = load_case(ROOT / "data" / "case30.m")
    print(f"Loaded IEEE 30-bus case: {case.n_bus} buses, {case.n_gen} generators, "
          f"{case.n_line} lines, {case.demand.sum():.1f} MW demand")

    print("Solving and validating ...")
    ed = EconomicDispatch(case).solve()
    dc_model = DCOPF(case)
    base = dc_model.solve()
    validation = experiments.validation(case)
    write_csv(validation, "validation.csv")

    print("Running sweeps ...")
    congestion = experiments.congestion_sweep(case)
    write_csv(congestion, "congestion_sweep.csv")
    demand = experiments.ed_demand_sweep(case)
    write_csv(demand, "ed_demand_sweep.csv")
    network_demand = experiments.network_demand_sweep(case)
    write_csv(network_demand, "network_demand_sweep.csv")
    kinks = experiments.generator_limit_demands(case)
    first_congestion = experiments.first_congestion_scale(case)
    infeasible_below = experiments.infeasibility_scale(case)
    congestion_load = experiments.first_congestion_load(case)
    max_load = experiments.max_network_load(case)
    total_demand = case.demand.sum()
    checks = (experiments.price_check(case, bus=8)
              + experiments.price_check(case, bus=8, rate_scale=0.75))
    write_csv(checks, "price_check.csv")

    print("Drawing figures ...")
    plots.price_vs_demand(demand, kinks, RESULTS / "fig1_price_vs_demand.png")
    plots.cost_and_spread_vs_rating(congestion, first_congestion, infeasible_below,
                                    RESULTS / "fig2_cost_and_spread_vs_rating.png")
    plots.lmp_by_bus(case, congestion, [1.0, 0.75, 0.72], RESULTS / "fig3_lmp_by_bus.png")
    congested = dc_model.solve(rate_scale=0.75)
    plots.line_loading(case, {"ratings 100%": base.loading, "ratings 75%": congested.loading},
                       RESULTS / "fig4_line_loading.png")
    plots.network_demand(network_demand, congestion_load * total_demand, max_load * total_demand,
                         case.p_max.sum(), RESULTS / "fig5_network_demand.png")

    # ---------------------------------------------------------------- summary
    print(f"\n{LINE}\nSUMMARY OF RESULTS  (solver: CVXPY + Clarabel)\n{LINE}")
    print(f"Base case, {case.demand.sum():.1f} MW, no congestion:")
    print(f"  Minimum cost : {base.cost:.2f} $/h  (economic dispatch: {ed.cost:.2f} $/h)")
    print(f"  Price        : {base.lmp.min():.4f} $/MWh at every bus")
    print("  Dispatch (MW): " + ", ".join(f"G{i + 1} {p:.2f}" for i, p in enumerate(base.dispatch)))
    print("  Marginal cost of each generator: "
          + ", ".join(f"{m:.4f}" for m in case.b + 2 * case.c * base.dispatch))
    print("  (all equal to the price, because no generator is at a limit)")
    ed_model = EconomicDispatch(case)
    high = ed_model.solve(load_scale=300 / total_demand)
    _, mu_upper = ed_model.limit_multipliers()
    at_max = [i for i in range(case.n_gen) if high.dispatch[i] >= case.p_max[i] - 1e-6]
    print(f"  At 300 MW (price {high.lmp[0]:.4f}), generators at P_max run below the price;")
    print("  KKT: marginal cost = price - mu_upper:")
    for i in at_max:
        print(f"    G{i + 1}: {case.b[i] + 2 * case.c[i] * high.dispatch[i]:.4f} "
              f"= {high.lmp[0]:.4f} - {mu_upper[i]:.4f}")

    print("\nValidation (OSQP as a second solver; KKT residual of the Clarabel solution):")
    print(f"  {'Problem':<8}{'Scenario':<13}{'Cost':>9}{'|dCost|':>10}{'|dP|':>10}"
          f"{'|dLMP|':>10}{'KKT':>10}{'ms':>7}")
    for r in validation:
        print(f"  {r['problem']:<8}{r['scenario']:<13}{r['cost']:>9.2f}{r['osqp_cost_diff']:>10.1e}"
              f"{r['osqp_max_dp']:>10.1e}{r['osqp_max_dlmp']:>10.1e}{r['kkt_residual']:>10.1e}"
              f"{r['solve_time_ms']:>7.1f}")

    print("\nPrices are marginal costs (extra demand at bus 8, cost increase per MW vs LMP):")
    for rate in (1.0, 0.75):
        rows = [c for c in checks if c["rate_scale"] == rate]
        steps = ", ".join(f"{c['step_mw']:g} MW -> {c['cost_increase_per_mw']:.4f}" for c in rows)
        print(f"  Ratings {rate * 100:.0f}% (LMP {rows[0]['lmp']:.4f}): {steps}")
    congested_before = set(case.line_name(k) for k in dc_model.solve(rate_scale=0.75).binding_lines)
    after_1mw = next(c for c in checks if c["rate_scale"] == 0.75 and c["step_mw"] == 1.0)
    extra = sorted(set(after_1mw["binding_lines_after"].split(";")) - congested_before - {""})
    if extra:
        print(f"  (at 75%, a full 1 MW also congests line(s) {', '.join(extra)}, "
              "so the cost rises faster than the LMP)")

    print("\nLine congestion as ratings are scaled down:")
    print(f"  First congestion at {first_congestion * 100:.2f}% of ratings (line "
          + ", ".join(case.line_name(k) for k in dc_model.solve(rate_scale=first_congestion - 1e-4).binding_lines)
          + ")")
    for s in (0.75, 0.72):
        r = dc_model.solve(rate_scale=s)
        print(f"  At {s * 100:.0f}%: cost {r.cost:.2f} $/h, LMPs {r.lmp.min():.2f} to {r.lmp.max():.2f} $/MWh,"
              f" binding {', '.join(case.line_name(k) for k in r.binding_lines)}")
    print(f"  Infeasible below {infeasible_below * 100:.2f}% of ratings")

    print("\nGrowing demand with the network (DC-OPF, every bus load scaled together):")
    print(f"  First congestion at {congestion_load * total_demand:.1f} MW "
          f"(load x {congestion_load:.4f})")
    for target in (1.2, 1.35):
        r = next(x for x in network_demand if abs(x["scale"] - target) < 1e-9)
        print(f"  At {r['demand_mw']:.1f} MW: cost {r['cost']:.2f} $/h "
              f"(+{r['congestion_cost']:.2f} vs no network), LMPs {r['lmp_min']:.2f} to "
              f"{r['lmp_max']:.2f}, binding {r['binding_lines'].replace(';', ', ')}")
    print(f"  The network can carry at most {max_load * total_demand:.1f} MW, although the "
          f"generators could supply {case.p_max.sum():.0f} MW")

    in_range = [k for k in kinks if k[2] <= max(r["demand_mw"] for r in demand)]
    print("\nEconomic dispatch: demand at which each generator reaches its limit (Figure 1 kinks):")
    print("  " + ", ".join(f"G{g} {d:.2f} MW" for g, _, d in in_range))

    n_solves = len(congestion) + len(demand) + 2 * len(network_demand) + 2 * len(validation)
    print(f"\n{n_solves}+ optimisation problems solved in {time.perf_counter() - start:.1f} s")
    print(f"Tables and figures saved in {RESULTS}\n{LINE}")


if __name__ == "__main__":
    np.set_printoptions(precision=4, suppress=True)
    main()
