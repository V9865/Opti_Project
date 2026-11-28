"""Run every experiment, save tables and figures to results/, and print a summary.

    python run_all.py
"""

import csv
import time
from pathlib import Path

import numpy as np

from opf import experiments, plots
from opf.case import load_case
from opf.model import DCOPF, EconomicDispatch

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"


def write_csv(rows: list[dict], name: str) -> None:
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)

    with open(RESULTS / name, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    start = time.perf_counter()

    # -------------------------------------------------- Load case
    case = load_case(ROOT / "data" / "case30.m")
    total_demand = case.demand.sum()

    # -------------------------------------------------- Solve and validate
    ed = EconomicDispatch(case).solve()
    dc_model = DCOPF(case)
    base = dc_model.solve()

    validation = experiments.validation(case)
    write_csv(validation, "validation.csv")

    # -------------------------------------------------- Parameter sweeps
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

    checks = (
        experiments.price_check(case, bus=8)
        + experiments.price_check(case, bus=8, rate_scale=0.75)
    )
    write_csv(checks, "price_check.csv")

    # -------------------------------------------------- Figures
    plots.price_vs_demand(
        demand,
        kinks,
        RESULTS / "fig1_price_vs_demand.png",
    )

    plots.cost_and_spread_vs_rating(
        congestion,
        first_congestion,
        infeasible_below,
        RESULTS / "fig2_cost_and_spread_vs_rating.png",
    )

    plots.lmp_by_bus(
        case,
        congestion,
        [1.0, 0.75, 0.72],
        RESULTS / "fig3_lmp_by_bus.png",
    )

    congested = dc_model.solve(rate_scale=0.75)
    plots.line_loading(
        case,
        {
            "ratings 100%": base.loading,
            "ratings 75%": congested.loading,
        },
        RESULTS / "fig4_line_loading.png",
    )

    plots.network_demand(
        network_demand,
        congestion_load * total_demand,
        max_load * total_demand,
        case.p_max.sum(),
        RESULTS / "fig5_network_demand.png",
    )

    # -------------------------------------------------- Summary of results
    elapsed = time.perf_counter() - start

    # 1. Dataset summary
    print("\nOPTIMIZATION PROJECT — RESULTS SUMMARY\n")
    print(
        f"Dataset: IEEE 30-bus | {case.n_bus} buses | {case.n_gen} generators | "
        f"{case.n_line} lines | {total_demand:.1f} MW demand\n"
    )

    # 2. Base-case comparison
    uniform_price = np.allclose(base.lmp, base.lmp[0], atol=1e-4)
    price_note = "(uniform across all buses)" if uniform_price else "(varies by bus)"
    dispatch_str = ", ".join(
        f"G{i + 1}: {p:.1f} MW" for i, p in enumerate(base.dispatch)
    )

    print("BASE CASE")
    print(f"- Economic Dispatch cost: ${ed.cost:.2f}/hour")
    print(f"- DC-OPF cost: ${base.cost:.2f}/hour")
    print(f"- System marginal price: ${base.lmp.min():.2f}/MWh {price_note}")
    print(f"- Generator dispatch: {dispatch_str}\n")

    # 3. Validation summary
    max_solver_diff = max(
        max(r["osqp_cost_diff"], r["osqp_max_dp"], r["osqp_max_dlmp"])
        for r in validation
    )
    max_kkt = max(r["kkt_residual"] for r in validation)
    solvers_agree = "PASS" if max_solver_diff < 1e-4 else "FAIL"

    print("VALIDATION")
    print(f"- Clarabel vs OSQP: {solvers_agree} (max diff: {max_solver_diff:.1e})")
    print(f"- Maximum KKT residual: {max_kkt:.1e}\n")

    # 4. Congestion analysis
    first_cong_lines = ", ".join(
        case.line_name(k)
        for k in dc_model.solve(rate_scale=first_congestion - 1e-4).binding_lines
    )
    binding_75 = ", ".join(case.line_name(k) for k in congested.binding_lines)

    print("CONGESTION")
    print(f"- First congestion: {first_congestion * 100:.1f}% line ratings (line {first_cong_lines})")
    print(f"- At 75% ratings: cost ${congested.cost:.2f}/hour")
    print(f"- LMP range: ${congested.lmp.min():.2f}–${congested.lmp.max():.2f}/MWh")
    print(f"- Binding lines: {binding_75}")
    print(f"- Infeasible below: {infeasible_below * 100:.1f}% line ratings\n")

    # 5. Demand analysis
    print("DEMAND")
    print(f"- First congestion: {congestion_load * total_demand:.1f} MW")
    print(f"- Maximum network-supported demand: {max_load * total_demand:.1f} MW")
    print(f"- Total generator capacity: {case.p_max.sum():.1f} MW\n")

    # 6. Execution summary
    print(f"Execution time: {elapsed:.1f} seconds")
    print("Outputs saved in: results/\n")


if __name__ == "__main__":
    np.set_printoptions(precision=4, suppress=True)
    main()
