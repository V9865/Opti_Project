from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class Case:
    """Power system data in MW, per-unit reactances and cost coefficients a, b, c."""
    "System level"
    base_mva: float
    bus_ids: np.ndarray      # (n_bus,) external bus numbers
    demand: np.ndarray       # (n_bus,) real power demand d_k in MW (Pd + Gs)
    "Generator information"
    ref_bus: int             # 0-based index of the reference (slack) bus
    gen_bus: np.ndarray      # (n_gen,) which bus each gen is connected to
    p_min: np.ndarray        # (n_gen,) MW
    p_max: np.ndarray        # (n_gen,) MW
    a: np.ndarray            # (n_gen,) constant cost coefficient, $/h
    b: np.ndarray            # (n_gen,) linear cost coefficient, $/MWh
    c: np.ndarray            # (n_gen,) quadratic cost coefficient, $/MW^2h
    "Line information"
    from_bus: np.ndarray     # (n_line,) 0-based
    to_bus: np.ndarray       # (n_line,) 0-based
    x: np.ndarray            # (n_line,) series reactance x * tap, per unit
    rating: np.ndarray       # (n_line,) MW, np.inf if unlimited

    @property
    def n_bus(self) -> int:
        return len(self.bus_ids)

    @property
    def n_gen(self) -> int:
        return len(self.gen_bus)

    @property
    def n_line(self) -> int:
        return len(self.from_bus)

    def line_name(self, k: int) -> str:
        """Human-readable name of line k using external bus numbers, e.g. '6-8'."""
        return f"{self.bus_ids[self.from_bus[k]]}-{self.bus_ids[self.to_bus[k]]}"


def _matrix(text: str, name: str) -> np.ndarray:
    """Return the numeric matrix assigned to mpc.<name> in a MATPOWER file."""
    match = re.search(rf"mpc\.{name}\s*=\s*\[(.*?)\];", text, re.S)
    if match is None:
        raise ValueError(f"mpc.{name} not found in case file")
    rows = []
    for line in match.group(1).splitlines():
        "removes comment and trailing semicolon"
        line = line.split("%")[0].strip().rstrip(";").strip()
        if line:
            rows.append([float(v) for v in line.split()])
    return np.array(rows)


def load_case(path: str | Path) -> Case:
    """Parse a MATPOWER case file such as data/case30.m."""
    text = Path(path).read_text()
    # extract base mva
    base_mva = float(re.search(r"mpc\.baseMVA\s*=\s*([\d.]+)", text).group(1))
    # extract the 4 matrices
    bus, gen, branch = _matrix(text, "bus"), _matrix(text, "gen"), _matrix(text, "branch")
    gencost = _matrix(text, "gencost")

    bus_ids = bus[:, 0].astype(int)
    #creates a dictionary
    index = {bid: i for i, bid in enumerate(bus_ids)}
    # finds the ref bus
    ref = np.flatnonzero(bus[:, 1] == 3)
    if len(ref) != 1:
        raise ValueError("expected exactly one reference bus (type 3)")

    # Generators in service, with quadratic polynomial costs [2 startup shutdown 3 c2 c1 c0]
    on = gen[:, 7] > 0
    if not np.all((gencost[on, 0] == 2) & (gencost[on, 3] == 3)):
        raise ValueError("only quadratic polynomial generator costs are supported")
    # DC model: shunt conductance Gs (MW at 1 p.u. voltage) acts as extra demand 
    demand = bus[:, 2] + bus[:, 4]

    # Branches in service; MATPOWER: rate 0 = unlimited, tap 0 = 1
    #goes through lines with 10 columns each meaning separate things
    br = branch[branch[:, 10] > 0]
    if np.any(br[:, 9] != 0):
        raise ValueError("phase-shifting transformers are not supported")
    tap = np.where(br[:, 8] == 0, 1.0, br[:, 8])
    rating = np.where(br[:, 5] == 0, np.inf, br[:, 5])

    return Case(
        base_mva=base_mva,
        bus_ids=bus_ids,
        demand=demand,
        ref_bus=int(ref[0]),
        # on refers to generators in service
        gen_bus=np.array([index[int(v)] for v in gen[on, 0]]),
        p_min=gen[on, 9],
        p_max=gen[on, 8],
        a=gencost[on, 6],
        b=gencost[on, 5],
        c=gencost[on, 4],
        from_bus=np.array([index[int(v)] for v in br[:, 0]]),
        to_bus=np.array([index[int(v)] for v in br[:, 1]]),
        #effective reactance
        x=br[:, 3] * tap,
        rating=rating,
    )
