"""Run every experiment, save tables and figures to results/, and print a summary.

    python run_all.py
"""

from __future__ import annotations

import csv
import sys
import time
from pathlib import Path

from opf import experiments, plots
from opf.case import load_case
from opf.model import SCOPF, EconomicDispatch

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


def outages_text(case, result) -> str:
    return ", ".join(f"{case.line_name(b)} if {case.line_name(a)} is lost"
                     for a, b in result.binding_outages) or "none"


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")   # safe when redirected on Windows
    RESULTS.mkdir(exist_ok=True)
    start = time.perf_counter()
    case = load_case(ROOT / "data" / "case30.m")
    model = SCOPF(case)
    total = case.demand.sum()
    print(f"Loaded IEEE 30-bus case: {case.n_bus} buses, {case.n_gen} generators, "
          f"{case.n_line} lines, {total:.1f} MW demand")
    print(f"N-1 security: {len(model.contingencies)} single-line outages secured; "
          f"{len(model.unsecurable)} cut off a bus and cannot be secured")

    print("Solving and validating ...")
    ed = EconomicDispatch(case).solve()
    base = model.solve()
    intact_only = SCOPF(case, contingencies=[]).solve()
    validation = experiments.validation(case)
    write_csv(validation, "validation.csv")

    print("Running sweeps ...")
    ratings = experiments.rating_sweep(case)
    write_csv(ratings, "rating_sweep.csv")
    demand = experiments.ed_demand_sweep(case)
    write_csv(demand, "ed_demand_sweep.csv")
    network_demand = experiments.network_demand_sweep(case)
    write_csv(network_demand, "network_demand_sweep.csv")
    kinks = experiments.generator_limit_demands(case)
    first_binding = experiments.first_binding_scale(case)
    infeasible_below = experiments.infeasibility_scale(case)
    binding_load = experiments.first_binding_load(case)
    max_load = experiments.max_secure_load(case)
    checks = (experiments.price_check(case, bus=8)
              + experiments.price_check(case, bus=8, rate_scale=0.95))
    write_csv(checks, "price_check.csv")

    print("Drawing figures ...")
    plots.price_vs_demand(demand, kinks, RESULTS / "fig1_price_vs_demand.png")
    plots.cost_and_spread_vs_rating(ratings, first_binding, infeasible_below,
                                    RESULTS / "fig2_cost_and_spread_vs_rating.png")
    plots.lmp_by_bus(case, ratings, [1.25, 1.0, 0.94], RESULTS / "fig3_lmp_by_bus.png")
    plots.line_loading(case, {"intact network": base.loading,
                              "worst case after any single outage": base.worst_loading},
                       RESULTS / "fig4_line_loading.png")
    plots.network_demand(network_demand, binding_load * total, max_load * total,
                         case.p_max.sum(), RESULTS / "fig5_network_demand.png")

    # ---------------------------------------------------------------- summary
    print(f"\n{LINE}\nSUMMARY OF RESULTS  (N-1 SC-OPF, solver: CVXPY + Clarabel)\n{LINE}")
    print(f"Base case, {total:.1f} MW:")
    print(f"  Minimum cost : {base.cost:.2f} $/h  (intact network only {intact_only.cost:.2f}, "
          f"economic dispatch {ed.cost:.2f})")
    print(f"  Cost of N-1 security: {base.cost - intact_only.cost:.2f} $/h")
    print("  Dispatch (MW): " + ", ".join(f"G{i + 1} {p:.2f}" for i, p in enumerate(base.dispatch)))
    print(f"  Prices       : {base.lmp.min():.4f} to {base.lmp.max():.4f} $/MWh")
    print(f"  Binding limit: {outages_text(case, base)}")
    print("  Outages that cut off a bus (no dispatch can secure them):")
    for k, buses in model.unsecurable.items():
        print(f"    {case.line_name(k)} isolates bus " + ", ".join(str(case.bus_ids[b]) for b in buses))

    ed_model = EconomicDispatch(case)
    high = ed_model.solve(load_scale=300 / total)
    _, mu_upper = ed_model.limit_multipliers()
    at_max = [i for i in range(case.n_gen) if high.dispatch[i] >= case.p_max[i] - 1e-6]
    print(f"\nEconomic dispatch at 300 MW (price {high.lmp[0]:.4f}): generators at P_max run")
    print("  below the price; KKT: marginal cost = price - mu_upper:")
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
    for rate in (1.0, 0.95):
        rows = [c for c in checks if c["rate_scale"] == rate]
        steps = ", ".join(f"{c['step_mw']:g} MW -> {c['cost_increase_per_mw']:.4f}"
                          if c["status_after"] == "optimal" else f"{c['step_mw']:g} MW -> infeasible"
                          for c in rows)
        print(f"  Ratings {rate * 100:.0f}%, LMP {rows[0]['lmp']:.4f}:")
        print(f"    {steps}")

    print("\nShrinking line ratings (base demand):")
    print(f"  First binding limit at {first_binding * 100:.2f}% of ratings")
    for s in (1.0, 0.94):
        r = model.solve(rate_scale=s)
        print(f"  At {s * 100:.0f}%: cost {r.cost:.2f} $/h, LMPs {r.lmp.min():.4f} to "
              f"{r.lmp.max():.4f}; binding: {outages_text(case, r)}")
    print(f"  No N-1 secure dispatch below {infeasible_below * 100:.2f}% of ratings")

    print("\nGrowing demand (every bus load scaled together, full ratings):")
    print(f"  First binding limit at {binding_load * total:.1f} MW")
    r = next(x for x in network_demand if abs(x["scale"] - 1.05) < 1e-9)
    print(f"  At {r['demand_mw']:.1f} MW: cost {r['cost']:.2f} $/h (+{r['network_cost']:.2f} vs "
          f"economic dispatch), LMPs {r['lmp_min']:.2f} to {r['lmp_max']:.2f}")
    print(f"  Largest N-1 secure demand: {max_load * total:.1f} MW "
          f"(generators could supply {case.p_max.sum():.0f} MW)")
    print("  Bus 8 (30 MW, no generator) is fed only by lines 6-8 and 8-28, each rated 32 MW;")
    print("  after losing either, the other must carry all of bus 8's load, whatever the dispatch.")

    in_range = [k for k in kinks if k[2] <= max(r["demand_mw"] for r in demand)]
    print("\nEconomic dispatch: demand at which each generator reaches its limit (Figure 1 kinks):")
    print("  " + ", ".join(f"G{g} {d:.2f} MW" for g, _, d in in_range))

    print(f"\nAll experiments finished in {time.perf_counter() - start:.1f} s")
    print(f"Tables and figures saved in {RESULTS}\n{LINE}")


if __name__ == "__main__":
    main()
