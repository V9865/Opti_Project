"""The four result figures, saved as PNG files."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")   # write files only, never open windows
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from opf.case import Case  # noqa: E402

COLORS = ["tab:red", "tab:purple", "tab:brown", "tab:green", "tab:orange", "tab:cyan"]


def _save(fig, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def price_vs_demand(demand_rows: list[dict], kinks: list[tuple[int, float, float]],
                    path: Path) -> None:
    """Figure 1: economic-dispatch price against total demand, kinks marked."""
    rows = [r for r in demand_rows if r["status"] == "optimal"]
    demand = [r["demand_mw"] for r in rows]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(demand, [r["price"] for r in rows], "o-", ms=3, lw=1.2, label="Price λ")
    for gen, _, d in kinks:
        if min(demand) <= d <= max(demand):
            ax.axvline(d, ls=":", lw=1.4, color=COLORS[(gen - 1) % len(COLORS)],
                       label=f"G{gen} at its limit ({d:.2f} MW)")
    ax.set(xlabel="Total demand (MW)", ylabel="Price λ ($/MWh)",
           title="Figure 1: Economic dispatch price vs demand")
    ax.grid(alpha=0.3)
    ax.legend()
    _save(fig, path)


def cost_and_spread_vs_rating(sweep_rows: list[dict], first_binding: float,
                              infeasible_below: float, path: Path) -> None:
    """Figure 2: SC-OPF cost and LMP spread as line ratings shrink."""
    rows = [r for r in sweep_rows if r["status"] == "optimal"]
    scale = [r["scale"] for r in rows]
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(8, 7), sharex=True)
    top.plot(scale, [r["cost"] for r in rows], "o-", ms=3)
    top.set(ylabel="Total cost ($/h)",
            title="Figure 2: SC-OPF cost and price spread vs line-rating scale")
    bottom.plot(scale, [r["lmp_spread"] for r in rows], "o-", ms=3, color="tab:orange")
    bottom.set(xlabel="Line-rating scale factor", ylabel="LMP spread, max − min ($/MWh)")
    low = min(r["scale"] for r in sweep_rows)
    for ax in (top, bottom):
        ax.axvspan(low, infeasible_below, color="tab:red", alpha=0.15,
                   label=f"No N-1 secure dispatch (below {infeasible_below:.4f})")
        ax.axvline(first_binding, ls="--", color="gray",
                   label=f"First binding limit ({first_binding:.4f})")
        ax.grid(alpha=0.3)
    bottom.legend(loc="upper left")
    bottom.invert_xaxis()
    _save(fig, path)


def lmp_by_bus(case: Case, sweep_rows: list[dict], scales: list[float], path: Path) -> None:
    """Figure 3: SC-OPF LMP at every bus for a few rating scales."""
    width = 0.8 / len(scales)
    x = np.arange(case.n_bus)
    fig, ax = plt.subplots(figsize=(12, 5))
    for i, s in enumerate(scales):
        row = next(r for r in sweep_rows if abs(r["scale"] - s) < 1e-9)
        lmps = [row[f"lmp_bus{b}"] for b in case.bus_ids]
        ax.bar(x + (i - (len(scales) - 1) / 2) * width, lmps, width, label=f"ratings × {s:.2f}")
    ax.set_xticks(x, case.bus_ids)
    lmps = [row[f"lmp_bus{b}"] for row in sweep_rows if row["status"] == "optimal"
            for b in case.bus_ids]
    ax.set_ylim(min(lmps) - 0.05, max(lmps) + 0.05)
    ax.set(xlabel="Bus", ylabel="LMP ($/MWh)",
           title="Figure 3: SC-OPF locational marginal prices by bus")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    _save(fig, path)


def line_loading(case: Case, loadings: dict[str, np.ndarray], path: Path) -> None:
    """Figure 4: flow as a percentage of each line's rating (intact and worst outage)."""
    names = [case.line_name(k) for k in range(case.n_line)]
    width = 0.8 / len(loadings)
    x = np.arange(case.n_line)
    fig, ax = plt.subplots(figsize=(13, 5))
    for i, (label, loading) in enumerate(loadings.items()):
        ax.bar(x + (i - (len(loadings) - 1) / 2) * width, 100 * loading, width, label=label)
    ax.axhline(100, color="tab:red", ls="--", lw=1, label="Rating")
    ax.set_xticks(x, names, rotation=90)
    ax.set(xlabel="Line (from-to bus)", ylabel="Flow / rating (%)",
           title="Figure 4: SC-OPF line loading at base demand and ratings")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    _save(fig, path)


def network_demand(network_rows: list[dict], first_binding_mw: float,
                   max_load_mw: float, capacity_mw: float, path: Path) -> None:
    """Figure 5: what the N-1 secure network adds as demand grows (SC-OPF vs ED)."""
    rows = [r for r in network_rows if r["status"] == "optimal"]
    demand = [r["demand_mw"] for r in rows]
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(8, 7), sharex=True)
    top.plot(demand, [r["network_cost"] for r in rows], "o-", ms=3)
    top.set(ylabel="Extra cost ($/h)\nSC-OPF minus economic dispatch",
            title="Figure 5: Effect of growing demand with N-1 security")
    bottom.plot(demand, [r["lmp_spread"] for r in rows], "o-", ms=3, color="tab:orange")
    bottom.set(xlabel="Total demand (MW)", ylabel="LMP spread, max − min ($/MWh)")
    for ax in (top, bottom):
        ax.axvline(first_binding_mw, ls="--", color="gray",
                   label=f"First binding limit ({first_binding_mw:.1f} MW)")
        ax.axvspan(max_load_mw, capacity_mw, color="tab:red", alpha=0.15,
                   label=f"No N-1 secure dispatch ({max_load_mw:.1f}–{capacity_mw:.0f} MW)")
        ax.grid(alpha=0.3)
    top.legend(loc="upper left")
    _save(fig, path)
