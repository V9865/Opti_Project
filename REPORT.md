# Economic Dispatch and DC Optimal Power Flow on the IEEE 30-Bus System

**Team Albert and Einstein:** Rishabh Roy Choudhury, Varshith Tadiparthi, B. Rithwik

Every number below is produced by `python run_all.py`; the figures are in `results/`.

## 1. Problem statement and motivation

A power-system operator must decide, every few minutes, how much each generator
produces. Demand must be met exactly, no generator may leave its operating range, and
no transmission line may carry more than its thermal rating. Among all dispatches that
satisfy these rules the operator wants the cheapest.

Two versions of the problem are studied:

- **Economic dispatch (ED)** balances total generation against total demand and ignores
  the network. It shows how the system price depends on demand and on generator limits.
- **DC optimal power flow (DC-OPF) with transmission constraints** adds the network: power
  must flow along real lines whose flows are set by physics and limited by ratings.

The interesting output is not only the dispatch but the **prices**. The Lagrange
multiplier of each bus's power-balance constraint is the locational marginal price
(LMP): the cost of serving one more MW at that bus. Without congestion every bus has
the same price; when a line reaches its rating, prices separate. This is how nodal
electricity markets set prices.

The study uses the IEEE 30-bus case from MATPOWER: 30 buses, 6 generators with
quadratic costs, 41 lines, 189.2 MW of demand and a 100 MVA base.

**Scope.** This is DC-OPF with transmission constraints on the intact network. It is not
security-constrained OPF: N-1 contingencies are not modelled (Section 5).

## 2. Mathematical formulation

**Data.** Generator i has cost a_i + b_i P_i + c_i P_i² ($/h) with c_i > 0 and limits
P_min,i ≤ P_i ≤ P_max,i. The constant a_i is 0 for every generator in this case, so it
is left out of the equations below (the code includes it). Bus k has demand d_k. Line l from bus f to bus t has reactance
x_l (p.u.) and rating F_max,l (MW). C is the 41 × 30 line-bus incidence matrix (+1 at the
from-bus, −1 at the to-bus), C_g the 30 × 6 generator-bus matrix and
B_bus = Cᵀ diag(1/x) C.

**Economic dispatch.** Variables: P ∈ ℝ⁶.

```
minimise    Σ_i (b_i P_i + c_i P_i²)
subject to  Σ_i P_i = D                       multiplier λ (system price)
            P_i ≥ P_min,i                     multiplier μ_lo,i ≥ 0
            P_i ≤ P_max,i                     multiplier μ_hi,i ≥ 0
```

**DC-OPF.** Variables: P ∈ ℝ⁶ and bus voltage angles θ ∈ ℝ³⁰ (36 variables).

```
minimise    Σ_i (b_i P_i + c_i P_i²)
subject to  C_g P − S_base B_bus θ = d                 30 rows, multipliers λ_k = LMPs
            θ_ref = 0                                  1 row
            S_base diag(1/x) C θ ≤ F_max               41 rows
           −S_base diag(1/x) C θ ≤ F_max               41 rows
            P_min ≤ P ≤ P_max                          12 rows
```

Line flows are f = S_base diag(1/x) C θ (MW). B_bus has rank 29 (n − 1): shifting every
angle by the same amount changes no flow, so one reference angle is fixed.

**Convexity.** The objective's Hessian is diag(2c) on P and zero on θ, which is positive
semidefinite because every c_i > 0. All constraints are linear. Both problems are
therefore convex QPs: any local optimum is global, and the KKT conditions are necessary
and sufficient.

**KKT conditions for economic dispatch.** Stationarity for generator i:

```
b_i + 2 c_i P_i − λ − μ_lo,i + μ_hi,i = 0
```

with complementary slackness μ_lo,i (P_min,i − P_i) = 0 and μ_hi,i (P_i − P_max,i) = 0.
So:

- a generator strictly inside its limits has μ_lo = μ_hi = 0 and runs at marginal cost
  b_i + 2 c_i P_i = λ;
- a generator at P_max has marginal cost λ − μ_hi,i ≤ λ (it would like to produce more);
- a generator at P_min has marginal cost λ + μ_lo,i ≥ λ.

"Every marginal cost equals λ" holds only when no generator is at a limit. The general
check must include the limit multipliers, which is what the code does (Section 4.1).

**KKT conditions for DC-OPF.** Stationarity in P gives b_i + 2 c_i P_i = λ_k(i) − μ_hi,i
+ μ_lo,i, where k(i) is the generator's bus: each generator is paid the price at its
own bus. Stationarity in θ links the bus prices through the line multipliers: when no
line is binding all λ_k are equal; a binding line lets them differ. By the sensitivity
property of convex programs, λ_k = ∂(optimal cost)/∂d_k.

## 3. Methodology and solver details

**Modelling.** The models are written in CVXPY (`opf/model.py`) close to the equations
above. The bus demand vector and the line-rating scale factor are CVXPY parameters, so
each sweep, and each step of the price check, re-solves one compiled problem with new
parameter values instead of rebuilding it.

**Solver.** Clarabel, an interior-point solver for convex conic programs that include
QPs. It was chosen because:

1. the prices are the main result, and interior-point methods return accurate primal
   and dual solutions together;
2. it detects infeasibility reliably, which the boundary searches depend on;
3. it handles the quadratic objective directly.

Tolerances are tightened from Clarabel's default 1e-8 to 1e-10, which brings KKT
residuals to about 1e-8 or better at under a millisecond per solve. CVXPY reports
the balance multiplier as ∂cost/∂(lhs − rhs); the LMP is ∂cost/∂d, so the code flips the
sign. Each solve returns its status explicitly: "optimal", "infeasible", or "unknown"
if the solver stops without deciding (possible only right at a feasibility boundary).
Reading the status from the problem object afterwards would be unsafe, because after a
solver failure it can still hold the previous solve's status and values. The boundary
searches count "unknown" as infeasible.

**Binding lines** are identified from the flows (|f_l| ≥ F_max,l within 1e-6), not
from the multipliers, because interior-point multipliers of inactive constraints are
small but not exactly zero.

**Validation** (`opf/experiments.py`, `results/validation.csv`):

- *A second solver.* OSQP, an operator-splitting QP method with a different algorithm,
  re-solves six cases; cost, dispatch and prices are compared.
- *The KKT conditions*, using the solver's own multipliers for every constraint:
  stationarity, primal feasibility, dual feasibility and complementary slackness. For
  ED this includes the generator-limit multipliers, and it is checked both at the base
  case (no limits binding) and at 300 MW (three generators at P_max).
- *Prices as marginal costs.* Extra demand is added at bus 8 in steps from 1 MW down to
  0.001 MW; the cost increase per MW should converge to the bus's LMP.
- *An independent power-flow check.* A test takes only the optimal dispatch, solves the
  DC power flow B θ = injection directly with linear algebra, and confirms that the
  resulting line flows equal the model's and respect every rating.

**Experiments.**

| Experiment | What varies | Model |
|---|---|---|
| Rating sweep | Every line rating scaled from 100% to 70% (step 0.5%) at base demand | DC-OPF |
| ED demand sweep | Total demand from 50% to 175% of base | ED (no network) |
| Network demand sweep | Every bus load scaled from 50% to 175% at full ratings | DC-OPF, compared with ED |
| Boundaries | Bisection for the first congestion and the feasibility limit, in both ratings and load | DC-OPF |
| Generator limits | The demand at which each generator reaches P_max, from the KKT conditions | ED, analytic |

## 4. Results, analysis and discussion

### 4.1 Base case and validation

With 189.2 MW of demand no line or generator limit binds. ED and DC-OPF give the same
cost, **565.21 $/h**, and every bus has the same price, **3.7892 $/MWh**. The dispatch is
G1 44.73, G2 58.26, G3 22.31, G4 32.33, G5 15.78 and G6 15.78 MW, and all six marginal
costs equal 3.7892, as the KKT conditions require for generators inside their limits.

At 300 MW the price is 4.7736 and generators 2, 4 and 5 are at P_max. Their marginal
costs are lower than the price, and the difference is exactly their limit multiplier:

| Generator | Marginal cost | = λ − μ_hi |
|---|---|---|
| G2 | 4.5500 | 4.7736 − 0.2236 |
| G4 | 4.1674 | 4.7736 − 0.6062 |
| G5 | 4.5000 | 4.7736 − 0.2736 |

Validation results:

| Problem | Case | Cost ($/h) | Cost diff. vs OSQP | Max dispatch diff. (MW) | Max LMP diff. | KKT residual |
|---|---|---|---|---|---|---|
| ED | base | 565.21 | 1e-13 | 9e-09 | 4e-12 | 7e-09 |
| ED | 300 MW | 1028.34 | 1e-08 | 4e-08 | 1e-09 | 8e-09 |
| DC-OPF | base | 565.21 | 1e-12 | 4e-10 | 9e-12 | 8e-11 |
| DC-OPF | ratings 75% | 565.97 | 2e-06 | 5e-06 | 5e-06 | 2e-09 |
| DC-OPF | ratings 72% | 589.58 | 7e-06 | 4e-06 | 6e-06 | 3e-09 |
| DC-OPF | load 120% | 713.05 | 9e-10 | 2e-08 | 7e-10 | 8e-10 |

Two independent algorithms agree to within 1e-5, and the KKT conditions hold to within
1e-8 everywhere.

**Prices are marginal costs.** At full ratings, adding 1, 0.1, 0.01 and 0.001 MW at
bus 8 raises the cost per MW by 3.7923, 3.7895, 3.7892 and 3.7892; the LMP is 3.7892.
The small excess for 1 MW is the quadratic-cost curvature. At 75% ratings, bus 8's LMP
is 7.1828, and the cost increase per MW is 15.7878, 7.8184, 7.2213 and 7.1866 for the
same steps. A full extra megawatt at bus 8 also pushes lines 15–23 and 21–22 to their
limits, so the cost rises faster than the LMP. The LMP is a *marginal* price, valid only
while the set of binding constraints stays the same.

### 4.2 Economic dispatch as demand grows (Figure 1)

![Figure 1](results/fig1_price_vs_demand.png)

The price rises with demand, and the curve has a kink each time a generator reaches its
limit: G4 at 250.29 MW, G5 at 284.07 MW, G2 at 288.15 MW, G6 at 312.00 MW and G1 at
318.60 MW (G3 only at the 335 MW total capacity). The price stays continuous, but each
kink makes it steeper, because fewer generators share each extra MW. This experiment
deliberately ignores the network; Section 4.4 adds it.

### 4.3 Shrinking line ratings (Figures 2, 3 and 4)

![Figure 2](results/fig2_cost_and_spread_vs_rating.png)

At base demand the busiest line, 6–8, carries 76.4% of its rating, so congestion first
appears when ratings are scaled to **76.44%**. From there cost and price spread rise
quickly:

| Ratings | Cost ($/h) | LMP range ($/MWh) | Binding lines |
|---|---|---|---|
| 100% | 565.21 | 3.79 everywhere | none |
| 75% | 565.97 | 3.65 to 7.18 | 6–8, 25–27 |
| 72% | 589.58 | 3.02 to 39.65 | 6–8, 21–22, 15–23, 25–27 |

Below **71.67%** of the ratings, no dispatch can meet demand.

![Figure 3](results/fig3_lmp_by_bus.png)

Figure 3 shows where prices rise. Bus 8 has the largest load in the system (30 MW) and
no generator; at base conditions it receives 24.5 MW through line 6–8 and 5.5 MW through
line 8–28. When 6–8 congests, the next MW at bus 8 has to come by longer, more expensive
routes, so bus 8 gets the highest price (39.65 $/MWh at 72%). Buses on the cheap side of congested lines can even see prices fall below
the uncongested level (3.02 at 72%), because the cheap generation there cannot be
exported.

![Figure 4](results/fig4_line_loading.png)

Figure 4 shows each line's flow as a share of its rating. At 100% the busiest are 6–8
(76.4%), 25–27 (72.7%), 21–22 (63.9%) and 15–23 (61.2%). At 75% lines 6–8 and 25–27 sit
exactly at their limits, and 15–23 is close behind at 99.0%.

### 4.4 Growing demand on the network (Figure 5)

![Figure 5](results/fig5_network_demand.png)

The ED sweep in Section 4.2 cannot show congestion. Repeating it with the full network,
scaling every bus load together at full ratings:

- No line binds until **222.3 MW**; up to there DC-OPF and ED cost exactly the same.
- Line 25–27 binds first. The congestion cost (DC-OPF minus ED) starts small: +0.03 $/h
  at 227.0 MW and +1.04 $/h at 250.7 MW, with LMPs from 4.03 to 4.49.
- At 255.4 MW lines 6–8 and 15–23 also bind; congestion adds 3.59 $/h and the LMPs range
  from 4.03 to 12.75 $/MWh.
- The network cannot carry more than **259.5 MW**, although the generators could supply
  335 MW. Beyond that, ED still gives an answer, but it is a dispatch the network cannot
  deliver.

This is the main practical lesson: transmission, not generation, limits this system,
and ED alone would overstate how much demand it can serve by about 75 MW.

## 5. Assumptions and limitations

- **DC power-flow approximation.** Lines are lossless (resistance ignored), so total
  generation equals total demand exactly; real systems lose a few percent. Reactive
  power is not modelled, so generator reactive limits and the reactive part of line
  loading are missing, and line limits are applied to real power (MW). Voltage
  magnitudes are fixed at 1.0 p.u., so voltage limits are not modelled. Angle
  differences are assumed small (sin Δθ ≈ Δθ). AC-OPF, which models all of these, is
  non-convex.
- **Not security-constrained.** Only the intact network is checked. Under an N-1
  contingency (the loss of any one line or generator) the dispatches found here could
  overload other lines. SC-OPF would add a copy of the flow constraints for each
  contingency.
- **Fixed generator set and costs.** All generators are online with fixed quadratic
  costs (no unit commitment, start-up costs or ramp limits).
- **Uniform load scaling.** Every bus load is scaled by the same factor; other load
  patterns would congest different lines.
- **Data.** Generator costs come from a published test case, not a real market, so the
  prices are illustrative.

Within these assumptions the reported values are exact optima, certified by the KKT
conditions and a second solver. The error of the DC approximation itself is not
measured.

## 6. References

- J. Nocedal and S. J. Wright, *Numerical Optimization*, 2nd ed., Springer, 2006.
- S. Boyd and L. Vandenberghe, *Convex Optimization*, Cambridge University Press, 2004.
- A. J. Wood, B. F. Wollenberg and G. B. Sheblé, *Power Generation, Operation, and
  Control*, 3rd ed., Wiley, 2014.
- R. D. Zimmerman, C. E. Murillo-Sánchez and R. J. Thomas, "MATPOWER: Steady-State
  Operations, Planning, and Analysis Tools for Power Systems Research and Education,"
  *IEEE Transactions on Power Systems*, 26(1), 12–19, 2011.
- O. Alsac and B. Stott, "Optimal Load Flow with Steady State Security," *IEEE
  Transactions on Power Apparatus and Systems*, PAS-93(3), 745–751, 1974.
- R. W. Ferrero, S. M. Shahidehpour and V. C. Ramesh, "Transaction analysis in
  deregulated power systems using game theory," *IEEE Transactions on Power Systems*,
  12(3), 1340–1347, 1997.
- P. J. Goulart and Y. Chen, "Clarabel: An interior-point solver for conic programs
  with quadratic objectives," *Mathematical Programming Computation*, 2026,
  doi:10.1007/s12532-026-00320-7 (preprint arXiv:2405.12762).
- B. Stellato et al., "OSQP: An operator splitting solver for quadratic programs,"
  *Mathematical Programming Computation*, 12(4), 637–672, 2020.
