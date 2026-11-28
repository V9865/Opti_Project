# Economic Dispatch and DC Optimal Power Flow with CVXPY

A self-contained reference implementation of economic dispatch (ED) and DC optimal
power flow (DC-OPF) on the IEEE 30-bus test system, solved with an established
convex-optimization solver instead of a hand-written one. One command builds the
models, runs every experiment, checks the answers, draws the figures and prints a
summary.

## The problem

A grid operator chooses how much each generator produces so that demand is met at
minimum cost, every generator stays within its limits and no transmission line
exceeds its rating.

- **Economic dispatch** ignores the network:
  minimise Σ(b_i P_i + c_i P_i²) subject to Σ P_i = D and P_min ≤ P ≤ P_max.
- **DC optimal power flow** adds the network with the linear DC power-flow model
  (lossless lines, flat voltages, small angle differences). The variables are the
  generator outputs P and the bus voltage angles θ:

  ```
  minimise    Σ (b_i P_i + c_i P_i²)
  subject to  C_g P − S_base B_bus θ = d          (power balance at each bus)
              θ_ref = 0                            (reference angle)
              |S_base diag(1/x) C θ| ≤ F_max       (line ratings)
              P_min ≤ P ≤ P_max                    (generator limits)
  ```

Both are **convex quadratic programs**: the costs are convex quadratics (c_i > 0) and
every constraint is linear, so the solver's answer is the global optimum and the
KKT conditions certify it. The multiplier of each bus's power-balance constraint is
the **locational marginal price (LMP)**: the cost of serving one more MW at that bus.

## Why CVXPY with Clarabel

- **CVXPY** lets the model be written the way it is written on paper, checks that it
  is convex, and returns the dual values (the prices) of every constraint.
- **Clarabel** is an interior-point solver for convex conic problems, including QPs.
  It is robust, detects infeasibility reliably, and gives accurate duals, which this
  problem needs because the prices are the main result. Tolerances are tightened to
  1e-10 (`opf/model.py`); each solve still takes under a millisecond.
- The models use **CVXPY parameters** for the load and line-rating scale factors, so
  each sweep re-solves one compiled problem instead of rebuilding it.
- **OSQP**, a different QP algorithm, re-solves the key cases as an independent check.

## Results

| | Value |
|---|---|
| Base-case cost (ED = DC-OPF, no congestion) | 565.21 $/h |
| Base-case price | 3.7892 $/MWh at every bus |
| First congested line | 6–8, at 76.44% of the line ratings |
| Ratings at 75% | cost 565.97 $/h, two lines binding, LMPs 3.65–7.18 $/MWh |
| Ratings at 72% | cost 589.58 $/h, four lines binding, LMPs 3.02–39.65 $/MWh |
| Infeasible | below 71.67% of the line ratings |

Validation: OSQP agrees with Clarabel to within 1e-5 in cost, dispatch and prices,
the KKT conditions hold to within 3e-9 at every checked solution, and the cost
increase from a small extra demand at a bus converges to that bus's LMP.

## Running it

Requires Python 3.10 or newer. From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

python run_all.py                  # all experiments, results/ and a printed summary (~2 s)
pytest                             # 21 tests
```

`run_all.py` writes to `results/`:

| File | Contents |
|---|---|
| `validation.csv` | Clarabel vs OSQP and KKT residuals for five cases |
| `congestion_sweep.csv` | Line ratings from 100% down to 70%: cost, prices at every bus, binding lines, dispatch |
| `demand_sweep.csv` | Economic dispatch for 50% to 175% of the base demand |
| `price_check.csv` | Cost increase per MW of extra demand at bus 8 vs its LMP |
| `fig1_price_vs_demand.png` | Price vs demand, with the demand at which each generator reaches its limit |
| `fig2_cost_and_spread_vs_rating.png` | Cost and price spread as ratings shrink |
| `fig3_lmp_by_bus.png` | Prices at every bus for 100%, 75% and 72% ratings |
| `fig4_line_loading.png` | Flow as a share of each line's rating |

## Structure

```
data/case30.m        IEEE 30-bus case (MATPOWER format)
opf/case.py          Reads the MATPOWER file
opf/model.py         EconomicDispatch and DCOPF models, solved with CVXPY + Clarabel
opf/experiments.py   Validation, sweeps, boundary search, price checks
opf/plots.py         The four figures
run_all.py           Runs everything and prints the summary
tests/test_opf.py    Tests
```

## Data source

`data/case30.m` is the IEEE 30-bus case from MATPOWER (R. D. Zimmerman,
C. E. Murillo-Sánchez and R. J. Thomas, "MATPOWER: Steady-State Operations, Planning,
and Analysis Tools for Power Systems Research and Education," IEEE Transactions on
Power Systems, 26(1), 2011), distributed under the BSD 3-Clause license.
