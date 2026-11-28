# Economic Dispatch and N-1 Security-Constrained DC Optimal Power Flow on the IEEE 30-Bus System

A reference write-up. Every number below is produced by `python run_all.py`; the
figures are in `results/`.

## 1. Problem statement and motivation

A power-system operator must decide, every few minutes, how much each generator
produces. Demand must be met exactly, no generator may leave its operating range, and
no transmission line may carry more than its thermal rating. Lines do fail, so an
operator also requires the system to stay within its ratings if any single line is
suddenly lost: the **N-1 security criterion**. Among all dispatches that meet these
rules the operator wants the cheapest.

Two problems are studied:

- **Economic dispatch (ED)** balances total generation against total demand and ignores
  the network. It shows how the system price depends on demand and on generator limits.
- **Preventive N-1 security-constrained DC optimal power flow (SC-OPF)** adds the
  network: flows are set by physics and limited by ratings, in the intact network and
  after every single-line outage, with one dispatch chosen in advance.

The interesting output is not only the dispatch but the **prices**. The Lagrange
multipliers of the bus power-balance constraints give the locational marginal price
(LMP): the cost of serving one more MW at that bus. Without binding limits every bus has
the same price; binding limits, including security limits, make prices separate.

The study uses the IEEE 30-bus case from MATPOWER: 30 buses, 6 generators with quadratic
costs, 41 lines, 189.2 MW of demand and a 100 MVA base.

## 2. Mathematical formulation

**Data.** Generator i has cost b_i P_i + c_i P_i² ($/h) with c_i > 0 and limits
P_min,i ≤ P_i ≤ P_max,i. Bus k has demand d_k. Line l has reactance x_l (p.u.) and rating
F_max,l (MW). C_g is the 30 × 6 generator-bus matrix. For a set of lines in service,
C is the line-bus incidence matrix (+1 at the from-bus, −1 at the to-bus) and
B = Cᵀ diag(1/x) C.

**Economic dispatch.** Variables: P ∈ ℝ⁶.

```
minimise    Σ_i (b_i P_i + c_i P_i²)
subject to  Σ_i P_i = D                       multiplier λ (system price)
            P_i ≥ P_min,i                     multiplier μ_lo,i ≥ 0
            P_i ≤ P_max,i                     multiplier μ_hi,i ≥ 0
```

**Contingency set.** Removing a line that is a bus's only connection isolates that bus.
Three of the 41 lines do this: 9–11 (isolates bus 11, which has no load or generator),
12–13 (isolates bus 13 and its generator G6) and 25–26 (isolates bus 26 and its 3.5 MW
load). No dispatch can prevent those consequences, so they are excluded. The remaining
**38 outages** form the contingency set 𝒞. Together with the intact network (case 0)
there are 39 cases.

**SC-OPF.** Variables: P ∈ ℝ⁶ (shared) and bus angles θ_c ∈ ℝ³⁰ for each case c ∈ {0} ∪ 𝒞
(6 + 39 × 30 = 1,176 variables).

```
minimise    Σ_i (b_i P_i + c_i P_i²)
subject to  for every case c:
                C_g P − S_base B_c θ_c = d                 30 rows, multipliers y_c
                θ_c,ref = 0                                1 row
                |S_base diag(1/x_c) C_c θ_c| ≤ F_max       2 rows per line in service
            P_min ≤ P ≤ P_max                              12 rows
```

The dispatch P is shared because it is fixed before an outage (preventive security);
each case has its own angles because flows re-route when a line is lost. The
post-outage limits use the normal ratings, because the case file gives identical
normal and emergency ratings. With 𝒞 empty the model is ordinary DC-OPF.

B_c has rank 29 (n − 1) in every case: shifting every angle by the same amount changes
no flow, so one reference angle is fixed per case.

**Convexity.** The objective's Hessian is diag(2c) on P and zero on every θ_c, which is
positive semidefinite because every c_i > 0. All constraints are linear. Both problems
are therefore convex QPs: any local optimum is global, and the KKT conditions are
necessary and sufficient.

**KKT conditions for economic dispatch.** Stationarity for generator i:

```
b_i + 2 c_i P_i − λ − μ_lo,i + μ_hi,i = 0
```

with complementary slackness μ_lo,i (P_min,i − P_i) = 0 and μ_hi,i (P_i − P_max,i) = 0.
So:

- a generator strictly inside its limits runs at marginal cost b_i + 2 c_i P_i = λ;
- a generator at P_max has marginal cost λ − μ_hi,i ≤ λ (it would like to produce more);
- a generator at P_min has marginal cost λ + μ_lo,i ≥ λ.

"Every marginal cost equals λ" holds only when no generator is at a limit; the general
check must include the limit multipliers, which is what the code does.

**Prices in SC-OPF.** Writing λ_c,k for the price contribution of bus k's balance row in
case c, stationarity in P gives, for a generator at bus k(i):

```
b_i + 2 c_i P_i = Σ_c λ_c,k(i) − μ_hi,i + μ_lo,i
```

Each demand d_k appears in the balance row of **every** case, so by the sensitivity
property of convex programs the price at bus k is

```
LMP_k = ∂(optimal cost)/∂d_k = Σ_c λ_c,k
```

the sum over all 39 cases. Using only the intact-network multipliers would give wrong
prices whenever a security limit binds.

## 3. Methodology and solver details

**Modelling.** The models are written in CVXPY (`opf/model.py`) close to the equations
above. The demand vector and the line-rating scale factor are CVXPY parameters, so each
sweep re-solves one compiled problem with new values instead of rebuilding it. The
contingency set is found automatically by checking, for each line, whether removing it
disconnects any bus from the reference bus.

**Solver.** Clarabel, an interior-point solver for convex conic programs that include
QPs. It was chosen because:

1. the prices are the main result, and interior-point methods return accurate primal
   and dual solutions together;
2. it detects infeasibility reliably, which the boundary searches depend on;
3. it handles the quadratic objective directly and scales comfortably to the
   1,176-variable SC-OPF (about 15 ms per solve).

Tolerances are tightened from Clarabel's default 1e-8 to 1e-10. CVXPY reports each
balance multiplier as ∂cost/∂(lhs − rhs); the LMP is ∂cost/∂d, so the code flips the
sign and sums over the cases. Within about 1e-4 of a feasibility boundary the feasible
region shrinks to almost a single point and interior-point methods can stall; such a
solve is reported as "unknown", and the boundary searches treat it as infeasible.

**Binding limits** are identified from the flows (|f| ≥ F_max within 1e-6), not from
the multipliers, because interior-point multipliers of inactive constraints are small
but not exactly zero.

**Validation** (`opf/experiments.py`, `results/validation.csv`, `tests/test_opf.py`):

- *A second solver.* OSQP, an operator-splitting QP method, re-solves five cases; cost,
  dispatch and prices are compared.
- *The KKT conditions*, using the solver's multipliers for every constraint in every
  case. For ED this includes the generator-limit multipliers, checked at the base case
  (no limits binding) and at 300 MW (three generators at P_max).
- *Prices as marginal costs.* Extra demand is added at bus 8 in steps from 1 MW down to
  0.001 MW; the cost increase per MW should converge to the summed LMP.
- *Security, independently.* A test fixes the SC-OPF dispatch, solves the DC power flow
  for each of the 38 outages directly with linear algebra, and checks every line flow
  against its rating.

**Experiments.**

| Experiment | What varies | Model |
|---|---|---|
| Rating sweep | Every line rating scaled from 130% to 90% (step 0.5%) at base demand | SC-OPF |
| ED demand sweep | Total demand from 50% to 175% of base | ED (no network) |
| Network demand sweep | Every bus load scaled from 50% to 175% at full ratings | SC-OPF, compared with ED |
| Boundaries | Bisection for the first binding limit and the feasibility limit, in ratings and in load | SC-OPF |
| Generator limits | The demand at which each generator reaches P_max, from the KKT conditions | ED, analytic |

## 4. Results, analysis and discussion

### 4.1 Base case and validation

| | Economic dispatch | Intact-network DC-OPF | N-1 SC-OPF |
|---|---|---|---|
| Cost ($/h) | 565.21 | 565.21 | 565.35 |
| Prices ($/MWh) | 3.7892 | 3.7892 at every bus | 3.7337 to 3.8219 |

At base demand no line is congested in the intact network, so without security the
answer is the economic dispatch. N-1 security changes it: if line 28–27 were lost, line
25–27 would reach its rating. To prevent that, the dispatch moves 3.33 MW away from G4
(bus 27), from 32.33 to 29.00 MW, and the other generators pick it up: G1 45.55, G2
59.20, G3 22.58, G5 16.44 and G6 16.44 MW. Security costs 0.15 $/h here, and prices
split into two groups (Figure 3): buses 27, 29 and 30 on G4's side of line 25–27 have
3.7337 $/MWh, and every other bus 3.8219 $/MWh. Extra power at bus 27 is cheap because
G4 has spare capacity that the security limit stops it from exporting.

At 300 MW, economic dispatch has generators 2, 4 and 5 at P_max, with marginal costs
below the price of 4.7736 by exactly their limit multipliers:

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
| SC-OPF | base | 565.35 | 4e-12 | 4e-11 | 5e-12 | 3e-12 |
| SC-OPF | ratings 95% | 565.43 | 5e-12 | 4e-11 | 7e-12 | 4e-12 |
| SC-OPF | load 105% | 601.84 | 4e-12 | 2e-10 | 1e-11 | 5e-12 |

**Prices are marginal costs.** At full ratings bus 8's SC-OPF price is 3.8219; adding 1,
0.1, 0.01 and 0.001 MW there raises the cost per MW by 3.8269, 3.8224, 3.8220 and
3.8219, converging to the price. This confirms that summing the multipliers over all
cases gives the right LMP. At 95% ratings the price is 3.8298 and small steps converge
to it, but a full extra 1 MW makes the problem infeasible: bus 8 would need 31 MW
through a single line rated 0.95 × 32 = 30.4 MW after losing the other (Section 4.4).

### 4.2 Economic dispatch as demand grows (Figure 1)

![Figure 1](results/fig1_price_vs_demand.png)

The price rises with demand, and the curve has a kink each time a generator reaches its
limit: G4 at 250.29 MW, G5 at 284.07 MW, G2 at 288.15 MW, G6 at 312.00 MW and G1 at
318.60 MW (G3 only at the 335 MW total capacity). The price stays continuous, but each
kink makes it steeper, because fewer generators share each extra MW. This experiment
deliberately ignores the network; Section 4.4 adds it.

### 4.3 Shrinking line ratings (Figures 2, 3 and 4)

![Figure 2](results/fig2_cost_and_spread_vs_rating.png)

With ratings above 120.60% of nominal no limit binds and SC-OPF matches economic
dispatch. Below that, the post-outage limit on line 25–27 (for the loss of 28–27)
binds, and cost and price spread rise smoothly: at 100% the cost is 565.35 $/h with
prices 3.7337 to 3.8219, and at 94% it is 565.45 $/h with prices 3.7177 to 3.8314.
The cost of security stays small throughout, but **below 93.75% of the ratings no
N-1 secure dispatch exists at all**. That boundary is set by bus 8 (Section 4.4), not by
the rising cost.

![Figure 3](results/fig3_lmp_by_bus.png)

Figure 3 shows the two price groups. At 125% ratings every bus has the same price. At
100% and 94% buses 27, 29 and 30 (behind line 25–27 with generator G4) are cheaper and
the rest dearer, and the gap widens as ratings shrink.

![Figure 4](results/fig4_line_loading.png)

Figure 4 compares each line's loading in the intact network with its worst loading after
any single outage, at base demand and ratings. In the intact network the busiest lines
are 6–8 (77.7%), 25–27 (64.2%), 21–22 (63.2%) and 15–23 (60.7%), all well below their
ratings. After outages, 25–27 reaches exactly 100% (the binding security limit), and
6–8, 8–28 and 15–18 reach 93–94%. Security, not normal operation, is what limits this
dispatch.

### 4.4 Growing demand and the bus 8 bottleneck (Figure 5)

![Figure 5](results/fig5_network_demand.png)

The ED sweep in Section 4.2 cannot show network or security limits. Repeating it with
SC-OPF, scaling every bus load together at full ratings:

- No limit binds up to **178.2 MW**; up to there SC-OPF costs the same as ED.
- Above that the post-outage limit on 25–27 binds. At 198.7 MW, security adds
  0.51 $/h and the prices range from 3.74 to 3.91 $/MWh.
- **No N-1 secure dispatch exists above 201.8 MW**, although the generators could supply
  335 MW, and the intact network alone could carry 259.5 MW.

Both feasibility limits, in ratings and in demand, come from one place. **Bus 8** has the
largest load in the system (30 MW at base demand), no generator, and only two supply
lines: 6–8 and 8–28, each rated 32 MW. If either line is lost, the other must carry all of
bus 8's load, and no choice of dispatch can change that. So N-1 security requires:

- ratings of at least 30/32 = **93.75%** of nominal, at base demand; and
- bus 8's load at most 32 MW, i.e. total demand at most 189.2 × 32/30 = **201.8 MW** when
  all loads scale together.

Both values match the solver's bisection exactly, and Figure 4 shows lines 6–8 and 8–28
at 30/32 = 93.8% after the outage of the other. This is the main practical lesson of the
study: the system's secure capacity is set by one radial load pocket, not by generation
or by the cost of redispatch. Reinforcing bus 8 (a third line, or local generation)
would raise the secure limit far more than any change in dispatch.

## 5. Assumptions and limitations

- **DC power-flow approximation.** Lines are lossless (resistance ignored), so total
  generation equals total demand exactly; real systems lose a few percent. Reactive
  power is not modelled, so generator reactive limits and the reactive part of line
  loading are missing, and line limits are applied to real power (MW). Voltage
  magnitudes are fixed at 1.0 p.u., so voltage limits are not modelled. Angle
  differences are assumed small (sin Δθ ≈ Δθ). AC-OPF, which models all of these, is
  non-convex.
- **Security model.** Only single-line outages are secured, and only preventively: the
  dispatch cannot be adjusted after an outage, and post-outage limits equal normal
  ratings because the data give no separate emergency ratings. Three outages that
  isolate a bus are reported, not secured. Generator outages are not secured; doing so
  would require reserve and post-outage redispatch, and here losing line 12–13 is
  effectively the loss of generator G6.
- **Fixed generator set and costs.** All generators are online with fixed quadratic
  costs (no unit commitment, start-up costs or ramp limits).
- **Uniform load scaling.** Every bus load is scaled by the same factor; other load
  patterns would stress different lines.
- **Data.** Generator costs come from a published test case, not a real market, so the
  prices are illustrative.

Within these assumptions the reported values are exact optima, certified by the KKT
conditions, a second solver and an independent post-outage power-flow check. The error
of the DC approximation itself is not measured.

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
