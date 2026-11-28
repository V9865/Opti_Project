# Economic Dispatch and N-1 Security-Constrained DC Optimal Power Flow with CVXPY

A self-contained reference implementation of economic dispatch (ED) and preventive
N-1 security-constrained DC optimal power flow (SC-OPF) on the IEEE 30-bus test system,
solved with an established convex-optimization solver. One command builds the models,
runs every experiment, checks the answers, draws the figures and prints a summary.
The full write-up is in [REPORT.md](REPORT.md).

## Scope

The network model is **preventive N-1 SC-OPF** with DC power flow: one generator
dispatch must keep every line within its rating in the intact network **and** after
the outage of any single line.

- **38 of the 41 line outages are secured.** The other three cut a bus off from the
  rest of the network (9–11 isolates bus 11, 12–13 isolates bus 13 and its generator
  G6, 25–26 isolates bus 26 and its 3.5 MW load). No dispatch can prevent the effect
  of those outages, so they are reported, not secured.
- **Generator outages are not secured.** That would need reserve and post-outage
  redispatch, which this model does not include.
- Post-outage limits use the normal ratings, because this case gives identical normal
  and emergency ratings.

`SCOPF(case, contingencies=[])` gives plain DC-OPF (intact network only); the code uses
it once, to report the cost of N-1 security.

## The problem

A grid operator chooses how much each generator produces so that demand is met at
minimum cost, every generator stays within its limits and no transmission line exceeds
its rating, before or after any single line outage.

- **Economic dispatch** ignores the network:
  minimise Σ(b_i P_i + c_i P_i²) subject to Σ P_i = D and P_min ≤ P ≤ P_max.
- **SC-OPF** adds the network, once for the intact case and once for each secured
  outage c. The generator outputs P are shared (the dispatch is fixed before an
  outage); each case has its own bus angles θ_c, because flows re-route:

  ```
  minimise    Σ (b_i P_i + c_i P_i²)
  subject to  for c = intact, outage 1, ..., outage 38:
                C_g P − S_base B_c θ_c = d          (power balance at each bus)
                θ_c,ref = 0                          (reference angle)
                |S_base diag(1/x_c) C_c θ_c| ≤ F_max (line ratings in that case)
              P_min ≤ P ≤ P_max                      (generator limits)
  ```

Both are **convex quadratic programs** (convex quadratic costs, linear constraints), so
the solver's answer is the global optimum and the KKT conditions certify it. Because
each bus's demand d_k appears in all 39 cases, its **locational marginal price** (the
cost of one more MW at that bus) is the **sum of its balance multipliers over all
cases**, not just the intact-network one.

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
- **Line outages only, preventive only.** No generator contingencies, no corrective
  (post-outage) redispatch, no emergency ratings above normal ratings.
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
  1e-10 (`opf/model.py`); the 39-case SC-OPF still solves in about 15 ms.
- The models use **CVXPY parameters** for the demand and line-rating scale factors, so
  each sweep re-solves one compiled problem instead of rebuilding it.
- **OSQP**, a different QP algorithm, re-solves key cases as an independent check.

## Results

| | Value |
|---|---|
| Base-case cost (189.2 MW) | 565.35 $/h with N-1 security (565.21 for the intact network only) |
| Base-case prices | 3.7337 to 3.8219 $/MWh |
| Binding security limit | line 25–27 would reach its rating if line 27–28 were lost |
| **Shrinking line ratings** (base demand) | |
| First binding limit | below 120.60% of the ratings |
| No N-1 secure dispatch | below 93.75% of the ratings |
| **Growing demand** (full ratings) | |
| First binding limit | 178.2 MW |
| Largest N-1 secure demand | 201.8 MW, although generation could supply 335 MW |

Both feasibility limits come from **bus 8**: it has the largest load (30 MW), no
generator, and only two supply lines (6–8 and 8–28), each rated 32 MW. After losing
either, the other must carry all of bus 8's load whatever the dispatch, so the ratings
must be at least 30/32 = 93.75% of nominal and demand can grow by at most 32/30.

Validation: OSQP agrees with Clarabel to within 1e-7 on every case; the KKT conditions,
including all generator- and line-limit multipliers, hold to within 1e-8; the cost
increase from a small extra demand converges to the LMP; and a test re-solves the power
flow for every secured outage directly and confirms no line exceeds its rating.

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

python run_all.py                  # all experiments, results/ and a printed summary (~7 s)
pytest                             # 26 tests
```

`run_all.py` writes to `results/`:

| File | Contents |
|---|---|
| `validation.csv` | Clarabel vs OSQP and KKT residuals for five cases |
| `rating_sweep.csv` | SC-OPF, line ratings from 130% down to 90%: cost, every LMP, binding limits, dispatch |
| `ed_demand_sweep.csv` | Economic dispatch (no network), 50% to 175% of base demand: price, dispatch, limit multipliers |
| `network_demand_sweep.csv` | SC-OPF for the same demands: cost, extra cost over ED, every LMP, binding limits |
| `price_check.csv` | Cost increase per MW of extra demand at bus 8 vs its LMP |
| `fig1_price_vs_demand.png` | ED price vs demand, with the demand at which each generator reaches its limit |
| `fig2_cost_and_spread_vs_rating.png` | SC-OPF cost and price spread as ratings shrink |
| `fig3_lmp_by_bus.png` | SC-OPF prices at every bus for 125%, 100% and 94% ratings |
| `fig4_line_loading.png` | Each line's flow as a share of its rating: intact network and worst case after any outage |
| `fig5_network_demand.png` | Extra cost over ED and price spread as demand grows |

In the CSV files a binding post-outage limit is written `28-27 out>25-27`: if line
28–27 is lost, line 25–27 is at its rating.

## Structure

```
data/case30.m        IEEE 30-bus case (MATPOWER format)
opf/case.py          Reads the MATPOWER file
opf/model.py         EconomicDispatch and SCOPF models (CVXPY + Clarabel), KKT checks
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
