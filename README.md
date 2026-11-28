# Economic Dispatch and DC Optimal Power Flow using Quadratic Programming

**Team:** Albert and Einstein

| Member | Part |
|---|---|
| Rishabh Roy Choudhury | Problem, data and mathematical formulation |
| Varshith Tadiparthi | Solver, implementation and validation |
| B. Rithwik | Experiments, results and analysis |

**Short description.** We find the cheapest way to run the 6 generators of the IEEE
30-bus power system: first ignoring the network (economic dispatch, ED), then with every
transmission line limit (DC optimal power flow, DC-OPF). Both are convex quadratic
programs solved with CVXPY and Clarabel. Their Lagrange multipliers are electricity
prices, equal at every bus until lines congest, then splitting apart.

This repository is a self-contained implementation of ED and DC-OPF
with transmission line limits on the IEEE 30-bus test system,
solved with an established convex-optimization solver. One command builds the models,
runs every experiment, checks the answers, draws the figures and prints a summary.
The full write-up is in [REPORT.md](REPORT.md).

## Scope

This project solves **DC-OPF with transmission constraints**: generator limits and
the thermal rating of every line in the intact network. It is **not
security-constrained OPF (SC-OPF)**. It does not model contingencies such as N-1 line
or generator outages, so a dispatch found here may overload lines if any element
fails. See [Assumptions and limitations](#assumptions-and-limitations).

## The problem

A grid operator chooses how much each generator produces so that demand is met at
minimum cost, every generator stays within its limits and no transmission line
exceeds its rating.

- **Economic dispatch** ignores the network:
  minimise Σ(a_i + b_i P_i + c_i P_i²) subject to Σ P_i = D and P_min ≤ P ≤ P_max.
- **DC optimal power flow** adds the network with the linear DC power-flow model. The
  variables are the generator outputs P and the bus voltage angles θ:

  ```
  minimise    Σ (a_i + b_i P_i + c_i P_i²)
  subject to  C_g P − S_base B_bus θ = d          (power balance at each bus)
              θ_ref = 0                            (reference angle)
              |S_base diag(1/x) C θ| ≤ F_max       (line ratings, intact network)
              P_min ≤ P ≤ P_max                    (generator limits)
  ```

Both are **convex quadratic programs**: the costs are convex quadratics (c_i > 0) and
every constraint is linear, so the solver's answer is the global optimum and the KKT
conditions certify it. The multiplier of each bus's power-balance constraint is the
**locational marginal price (LMP)**: the cost of serving one more MW at that bus.

## Assumptions and limitations

The DC power-flow model is a linear approximation of the real (AC) network:

- **Lossless lines.** Line resistance is ignored, so total generation equals total
  demand exactly; real networks lose a few percent of the power as heat.
- **Real power only.** Reactive power is not modelled, so neither are generator
  reactive limits or the reactive part of line loading (line limits are applied to
  real power flow, MW, using the MVA ratings).
- **Flat voltage magnitudes.** Every bus is assumed to be at 1.0 p.u.; voltage limits
  are not modelled.
- **Small angle differences** across lines, so sin(θ_i − θ_j) ≈ θ_i − θ_j.
- **No contingencies (not SC-OPF).** Only the intact network is checked.
- **All generators are online** with fixed quadratic costs (no unit commitment).
- **Uniform load scaling.** In the demand experiments every bus load is scaled by the
  same factor.

Within these assumptions the results are exact optima; the approximation error of the
DC model itself is not measured here.

## Why CVXPY with Clarabel

- **CVXPY** lets the model be written the way it is written on paper, checks that it
  is convex, and returns the dual values (the prices) of every constraint.
- **Clarabel** is an interior-point solver for convex conic problems, including QPs.
  It is robust, detects infeasibility reliably, and gives accurate duals, which this
  problem needs because the prices are the main result. Tolerances are tightened to
  1e-10 (`opf/model.py`); each solve still takes under a millisecond.
- The models use **CVXPY parameters** for the bus demands and the line-rating scale
  factor, so each sweep and price check re-solves one compiled problem instead of
  rebuilding it.
- Every solve returns an explicit status (`optimal`, `infeasible` or `unknown`), so a
  solver failure can never be mistaken for the previous solve's result.
- **OSQP**, a different QP algorithm, re-solves key cases as an independent check.

## Results

| | Value |
|---|---|
| Base-case cost (ED = DC-OPF, no congestion) | 565.21 $/h |
| Base-case price | 3.7892 $/MWh at every bus |
| **Shrinking line ratings** (base demand) | |
| First congested line | 6–8, at 76.44% of the ratings |
| Ratings at 75% | cost 565.97 $/h, lines 6–8 and 25–27 binding, LMPs 3.65–7.18 $/MWh |
| Ratings at 72% | cost 589.58 $/h, four lines binding, LMPs 3.02–39.65 $/MWh |
| No feasible dispatch | below 71.67% of the ratings |
| **Growing demand** (full ratings) | |
| First congested line | 25–27, at 222.3 MW |
| At 255.4 MW | congestion adds 3.59 $/h, LMPs 4.03–12.75 $/MWh, three lines binding |
| Largest demand the network can carry | 259.5 MW, although generation could supply 335 MW |

Validation: OSQP agrees with Clarabel to within 1e-5 in cost, dispatch and prices; the
full KKT conditions, including the generator-limit multipliers, hold to within 1e-8 at
every checked solution; and the cost increase from a small extra demand at a bus
converges to that bus's LMP. A test also takes only the optimal dispatch, solves the DC
power flow directly with linear algebra, and confirms the model's line flows and limits.

## Libraries used

| Library | Used for |
|---|---|
| CVXPY (≥ 1.5) | Writing the models and getting the dual values (prices) |
| Clarabel | Main solver, installed with CVXPY |
| OSQP | Second solver for validation, installed with CVXPY |
| NumPy (≥ 1.24) | Arrays and matrices |
| Matplotlib (≥ 3.7) | Figures |
| pytest (≥ 7.0) | Tests |

Tested with Python 3.10 (oldest supported versions of each library) and Python 3.13
(current versions).

## Running it

Requires Python 3.10 or newer. From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

python run_all.py                  # all experiments, results/ and a printed summary (~3 s)
pytest                             # 30 tests
```

`run_all.py` writes to `results/`:

| File | Contents |
|---|---|
| `validation.csv` | Clarabel vs OSQP and KKT residuals for six cases |
| `congestion_sweep.csv` | DC-OPF, line ratings from 100% down to 70%: cost, every LMP, binding lines, dispatch |
| `ed_demand_sweep.csv` | Economic dispatch (no network), 50% to 175% of base demand: price, dispatch, limit multipliers |
| `network_demand_sweep.csv` | DC-OPF for the same demands: cost, congestion cost, every LMP, binding lines |
| `price_check.csv` | Cost increase per MW of extra demand at bus 8 vs its LMP |
| `fig1_price_vs_demand.png` | ED price vs demand, with the demand at which each generator reaches its limit |
| `fig2_cost_and_spread_vs_rating.png` | Cost and price spread as ratings shrink |
| `fig3_lmp_by_bus.png` | Prices at every bus for 100%, 75% and 72% ratings |
| `fig4_line_loading.png` | Flow as a share of each line's rating |
| `fig5_network_demand.png` | Congestion cost and price spread as demand grows on the network |

## Structure

```
data/case30.m        IEEE 30-bus case (MATPOWER format)
opf/case.py          Reads the MATPOWER file
opf/model.py         EconomicDispatch and DCOPF models (CVXPY + Clarabel), KKT checks
opf/experiments.py   Validation, sweeps, boundary searches, price checks
opf/plots.py         The five figures
run_all.py           Runs everything and prints the summary
tests/test_opf.py    Tests
REPORT.md            Write-up: problem, formulation, method, results, limitations
```

## Data source

`data/case30.m` is the IEEE 30-bus case from MATPOWER (R. D. Zimmerman,
C. E. Murillo-Sánchez and R. J. Thomas, "MATPOWER: Steady-State Operations, Planning,
and Analysis Tools for Power Systems Research and Education," IEEE Transactions on
Power Systems, 26(1), 2011), distributed under the BSD 3-Clause license. The network
and line ratings come from Alsac and Stott (IEEE Trans. PAS, 1974) and the generator
costs and limits from Ferrero, Shahidehpour and Ramesh (IEEE Trans. Power Systems,
1997), as noted in the file's header.
