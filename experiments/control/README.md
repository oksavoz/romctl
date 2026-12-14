# M0: closed-loop harness on known-answer plants

Stage M0 of the MHD plan (`obsidian/notes/MHD Plan.md`, local vault): a closed-loop interface in
the pipeline, the triad MHD model made a forced, dissipative, actuated plant, SINDYc identification,
and LQR / SINDy-MPC on the true plants with controllers built from the true model, the identified
model and DMDc. Everything is plant-independent; a PDE plant plugs into the same interface
(below). The power-balance constrained fit (plan item B) is at the end, marked exploratory.

These scripts are hardcoded experiments, not wired into `scripts/run.py`. They build their data
through the Hydra config and `DatasetFactory` (so the data is exactly what the pipeline would fit)
and fit SINDYc with `romctl.sindy.fit_model`.

## Running (from the repo root)

```bash
uv run pytest                                             # 31 tests, ~10 s
uv run python experiments/control/identify.py             # ~1 min
uv run python experiments/control/control.py              # ~25 min; --no-sweep: ~5 min
uv run python experiments/control/control.py --horizon-study   # ~3 min, Duffing MPC diagnostic
uv run python experiments/control/power_balance.py        # exploratory, ~12 min
uv run python experiments/control/report.py               # results/summary.md from the JSON
```

Each script writes `results/<name>.json` and figures; `results/summary.md` holds every table.
Timings are single-threaded on the laptop under load from other jobs.

## What was built

| Piece | Where | What |
|---|---|---|
| Closed-loop interface | `romctl/systems/base.py`, `romctl/control/closed_loop.py` | `DynamicalSystem.step(state, u, t, dt)` advances one control interval with `u` held; `simulate_closed_loop(system, x0, controller, t)` calls `controller(t_k, x_k)` at each grid time and holds the output until `t_{k+1}` (zero-order hold). Returns an ordinary `Trajectory` (`u[k]` = input applied from `t_k`, `u_fn` replays it exactly), so closed-loop data can be fitted like open-loop data. |
| ODE plants | `ODESystem` in `romctl/systems/base.py` | Base class for `x' = rhs(t, x, u)`: `step`, and `integrate`, which integrates a `PiecewiseConstantInput` one constant piece at a time (the solver never steps across a switch). Duffing and the triad use it; their default outputs are bit-identical to before. |
| Excitation inputs | `romctl/systems/inputs.py` | Random ZOH steps and multisine; `data.excitation` draws one per trajectory (`DynamicalSystem.sample_input`) from the same seed stream as the initial state. |
| Triad plant | `romctl/systems/triadic_mhd.py`, `conf/data/triad.yaml` | Dissipation, constant forcing `c`, additive actuator `B u` (`input_modes` or a general `input_matrix`), Galerkin form `a' = c + L a + Q(a,a) + B u` (`true_model`), `power_balance`, `laminar_equilibrium`. Exported. |
| Polynomial models | `romctl/polynomial.py` | `PolynomialModel` (`x' = Xi θ(x, u)`, pysindy's library layout) for true models (`from_terms`, `from_galerkin`) and fitted ones (`from_sindy`); analytic batched Jacobians; `coefficients_on` to compare coefficients. |
| Control | `romctl/control/` | `RK4Discretization` (ZOH, exact Jacobians of the RK4 map, batched over a horizon), `AffineModel`, `fit_dmdc`, `operating_point`, `dlqr`, `LQRController` (saturated), `MPCController` (receding horizon, input bounds, adjoint gradient, L-BFGS-B, LQR terminal weight, solve-time statistics). |
| Tests | `tests/` | 31 tests, ~10 s: zero controller = open loop, ZOH semantics, replay, piecewise integration, triad Galerkin form / energy conservation / power balance (pointwise and along a trajectory), laminar instability, SINDYc recovering exact support and coefficients (Duffing, triad), Jacobians and MPC gradient vs finite differences, RK4 order, DMDc, LQR on both plants, bounded MPC. |

**A PDE plant** implements `step` with its own solver: a pseudo-spectral solver takes
`dt / dt_sim` internal steps with the actuator term frozen at `u`; an external code (MUG) runs one
chunk per control interval, or restarts from the previous chunk's dump with `u` written into its
source or boundary settings. The state it returns is what the loop records and the controller sees
(e.g. a `(C, ny, nx)` field); a controller acting in POD coordinates encodes it itself. Nothing in
`simulate_closed_loop` or the controllers assumes an ODE.

## The plants and tasks

**Forced Duffing** `x'' + 0.2 x' - x + x^3 = u` (double well, `gamma = 1`, so `u` is the force).
Target: the saddle `x = v = 0`, an unstable equilibrium. Its instability "saturates" at the bottom
of a well, `(±1, 0)`.

**Triad MHD** (`conf/data/triad.yaml`): `nu = mu = 0.1`, a constant forcing `0.5` on `B2` and the
actuator on `B1`. The forcing holds a laminar equilibrium `a* = (0, 0, 0, 0, B2* = 1, 0)`, which is
unstable to the `(V3, B1)` pair (growth rate 1.92, since `B2*^2 > 3 nu mu`). Uncontrolled, the
instability saturates at an "island" state with `V3, B1 != 0` and `B2` relaxed to the marginal
`sqrt(3 nu mu) = 0.17`, distance 0.94 from `a*`. This is the tearing analogue the plan describes:
`B2` plays the equilibrium current, and the actuator is current drive on the unstable magnetic
mode. With a drive on `V2` instead the instability saturates with `B ≡ 0`, i.e. the magnetic field
plays no part; that is why the forcing is on `B2`.

**Identification data.** 8 trajectories of 20 time units, `dt = 0.01`, random initial states
(Duffing `[-2, 2]^2`, triad `[-1, 1]^6`), random ZOH steps on the actuator (`|u| <= 1`, held 1.0 /
0.5 time units). 4 held-out test trajectories (20 / 10 time units) with new initial states and new
step sequences, and 4 with multisine inputs (5 random frequencies in `[0.05, 1]`, `|u| <= 1`), an
input kind not seen in training. Library: polynomial in `(x, u)` with a constant (degree 3 for
Duffing, 2 for the triad), STLSQ threshold 0.05 (the repo defaults), second-order finite
differences.

**Control.** Control interval 0.1, `Q = I`, `R = 0.1`, the same weights and bounds for every
controller. Prediction models: true or SINDYc model with 2 RK4 substeps per interval, or DMDc on
the 0.1 grid. LQR is designed on each model's linearization at the target (feedforward from the
model's operating point) and clipped to the bound. MPC uses the same model with the bound as a
constraint, the LQR Riccati matrix as terminal weight, horizon 40 intervals (Duffing, about one
oscillation period in a well) or 20 (triad, about 4 e-folding times). DMDc comes in two variants:
fitted to the same data as SINDYc, and fitted to "local" data (20 runs of 1 time unit from 0.02
perturbations of the target, steps of amplitude 0.05 held one interval), which is how a linear
model for LQR would be identified in practice. Settled means `|x - x_ref| < 0.01` from then on.

- *small*: start from a random perturbation of the target (0.1 Duffing, 0.05 triad), bound 0.5 / 1.
- *large*: start where the uncontrolled instability saturates (the controller is switched on late;
  found by a free run from a 1e-3 perturbation of the target): a well bottom, `(1, 0)`, for Duffing
  with bound 0.25, below the static force `max(x - x^3) = 0.385` needed to push over the barrier, so
  the controller must pump energy; the island state for the triad with bound 0.3.
- *sweep*: the large task over a range of bounds.

## Results

`report.py` renders every table from the result JSON into `results/summary.md`; the main ones are
repeated here.

### Identification (`identify.py`)

![](results/identify_triad.png)

| | Duffing | Triad |
|---|---|---|
| training data | 8 trajectories × 20 time units | same |
| coefficient rel. error `‖Ξ − Ξ_true‖ / ‖Ξ_true‖` | 3.4e-3 | 1.5e-3 |
| support (spurious / missed, of true terms) | 0 / 0 of 5 | 0 / 0 of 20 |
| held-out, step inputs: NRMSE SINDYc / DMDc | 0.044 / 0.68 | 0.014 / 0.68 |
| held-out, multisine inputs: NRMSE SINDYc / DMDc | 0.009 / 0.81 | 0.015 / 0.65 |
| valid prediction time (error < 0.1), SINDYc / DMDc | 18.6 / 0.35 of 20 | 10 / 0.1 of 10 |

NRMSE: forecast error normalized by the RMS state norm, median over the 4 held-out trajectories;
the forecast is the identified ODE integrated from the true initial state with the held-out input.

- SINDYc recovers both systems exactly in support, including forcing, dissipation and input gain
  (e.g. triad `B1` damping −0.195 vs −0.2, input gain 0.989 vs 1). The remaining ~1e-3 error is most
  likely the derivative error (second-order finite differences at `dt = 0.01`): it does not shrink
  with more trajectories (sweep figure).
  Forecasts hold on an input kind (multisine) not seen in training.
- DMDc on the same data is no forecast model for either system (VPT 0.1–0.35 time units): no
  surprise, it is the linear baseline.
- **Noise**: exact support up to 1% noise for Duffing, and up to 0.1% for the triad (1 spurious
  term at 1%); coefficient error 4.4e-3 / 6.4e-3 at 1%.
- **Data diversity matters more than data length for the triad.** One trajectory fails at every
  length (97 spurious terms at 20 time units, 145 at 1), while trajectory count fixes it: 1 → 97
  spurious, 2 → 56, 4 → 2, 8 and 16 → exact. Duffing is exact from a single trajectory of 5 time
  units. The reason: the forced, dissipative triad collapses onto the (V3, B1, B2) subspace within a
  few time units (V1, V2, B3 have RMS 0.01–0.02 after t = 5, versus 0.2–0.6 for the others), so all
  library columns containing V1, V2 or B3 are nearly collinear. The condition number of the
  column-normalized library is 571 for one trajectory versus 9.6 for eight. This carries over to
  MHD: forced and controlled runs can confine the state to a low-dimensional set, so identification
  data needs varied initial states, not only longer runs or richer inputs.

![](results/identify_sweeps.png)

### Control (`control.py`)

Settling time (first time after which `|x − x_ref| < 0.01` for good); "—" = not settled by t_end.
Cost `J = Σ_k (e_k^T Q e_k + (u_k − u_ref)^T R (u_k − u_ref)) Δt` along the closed loop on the true
plant, `e = x − x_ref`, `Δt = 0.1`.

**Small perturbation** (bound 0.5 Duffing, 1 triad):

| model the controller is built from | Duffing LQR | Duffing MPC | Triad LQR | Triad MPC |
|---|---|---|---|---|
| true model | 2.5 (J 0.0074) | 2.5 (0.0074) | 3.8 (0.0084) | 3.8 (0.0084) |
| SINDYc | 2.5 (0.0074) | 2.5 (0.0074) | 3.8 (0.0084) | 3.8 (0.0084) |
| DMDc, same data | — | — | — | — |
| DMDc, local data | 2.5 (0.0074) | 2.5 (0.0074) | 4.5 (0.019) | — |

**Large task** (Duffing: from the well bottom, bound 0.25; triad: from the island, bound 0.3):

| model the controller is built from | Duffing LQR | Duffing MPC | Triad LQR | Triad MPC |
|---|---|---|---|---|
| true model | — (stalls, J 28.3) | 14.9 (J 7.06) | 9.6 (1.31) | 9.6 (1.31) |
| SINDYc | — (stalls, J 28.3) | 14.6 (J 7.05) | 9.6 (1.31) | 9.6 (1.31) |
| DMDc, same data | — | — | — | — |
| DMDc, local data | — | — | — (diverges, err 1.8) | — |

![](results/control_duffing.png)
![](results/control_duffing_phase.png)
![](results/control_triad.png)

**Large task, settling time vs bound** (MPC horizon 40 Duffing, 20 triad; ✗ = not settled):

| Duffing bound | 0.15 | 0.2 | 0.25 | 0.3 | 0.4 | 0.5 |
|---|---|---|---|---|---|---|
| LQR true / SINDYc | ✗ | ✗ | ✗ | ✗ | 6.8 | 6.1 |
| MPC true | ✗ | 18.8 | 14.9 | ✗ | 6.9 | 6.2 |
| MPC SINDYc | ✗ | 17.3 | 14.6 | ✗ | 6.9 | 6.2 |
| LQR / MPC DMDc local | ✗ | ✗ | ✗ | ✗ | 6.8 | 6.1 |
| LQR / MPC DMDc same data | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ |

| Triad bound | 0.05 | 0.1 | 0.15 | 0.2 | 0.3 | 0.5 | 1 |
|---|---|---|---|---|---|---|---|
| LQR and MPC, true and SINDYc (all four identical) | ✗ | ✗ | ✗ | 17.2 | 9.6 | 9.2 | 9.0 |
| any DMDc | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ |

**Duffing MPC (true model) vs horizon** (`--horizon-study`):

| horizon | bound 0.2 | 0.25 | 0.3 |
|---|---|---|---|
| 20 (2 time units) | ✗ | ✗ | ✗ |
| 40 | 18.8 | 14.9 | ✗ |
| 60 | 16.7 | 12.6 | 13.3 |

![](results/control_bound_sweep.png)

Findings:

1. **Known-answer check passes.** Controllers built from the SINDYc model behave like those built
   from the true model in every case, on both plants and in both regimes: same settling times and
   costs within 0.01%, except the Duffing swing-up by MPC, where the plans differ slightly (bound
   0.25: settles at 14.6 vs 14.9, cost 7.05 vs 7.06; bound 0.2: 17.3 vs 18.8, cost 9.05 vs 9.14).
   The harness is correct end to end, and with clean data the identified model is as good as the
   truth for control.
2. **Duffing is the case where nonlinearity matters.** With the bound below the static barrier
   force (0.385) the controller has to pump energy by swinging. Saturated LQR, from any model,
   pushes against the bound and stalls at the forced equilibrium `x = 0.835` (J 28.3). Nonlinear
   MPC from the true or SINDYc model swings up and settles (bound 0.2–0.25). MPC with either DMDc
   model cannot: a linear model does not know about the barrier. Above the barrier force (0.4,
   0.5) LQR works too, and local DMDc gives the true LQR gain to three digits.
3. **MPC is a local, non-convex solve.** At bound 0.3, MPC with horizon 40 stalls although it
   succeeds at 0.25 and 0.2: it pushes against the bound and holds, like LQR. Horizon 60 succeeds
   at all three bounds and horizon 20 at none. Whether horizon 40 at 0.3 is a local minimum of the
   solve or a true horizon-40 optimum that prefers holding, these runs do not tell; either way the
   horizon has to cover a swing, and success is not monotone in the bound. Multiple shooting,
   several initial guesses, or an energy-based terminal cost are the obvious remedies; none is
   implemented.
4. **The triad island-recovery task does not separate LQR from MPC.** At every bound, LQR and MPC
   from the true or SINDYc model give the same trajectories (to plotting precision), and both fail
   below 0.2. Prototyped variants (horizon 50 at bound 0.1, steering to the mirror island state)
   also gave LQR = MPC. The reason is visible in the figure: the controller saturates for ~2 time
   units, which removes the island, and from then on the error decays at the `B2` dissipation rate
   `5 mu = 0.5` (from 0.94 to 0.01 takes `ln(94) / 0.5 = 9.1`; settling times 9.0–9.6). The input
   does not reach `B2` at linear order. Doing better would need a nonlinear strategy (driving `B2`
   through the quadratic couplings), and MPC found none. So the plan's warning holds: this triad
   task is "stabilize a linear instability", too weak to show what a nonlinear model buys. A better
   triad task is open (below).
5. **DMDc.** Fitted to the identification data (global), DMDc fails everything, including the
   small perturbations: its linearization at the target is wrong (for the triad, the true
   linearization closed with its LQR gain has spectral radius 1.054, i.e. unstable). Fitted to local
   data, it is near exact for Duffing and works for triad LQR on small perturbations (J 0.019 vs
   0.0084). But its triad gain has large entries on `V2` (−2.4) and `B2` (11.4) where the true gain
   has none: its `A` differs from the true one by up to 0.07, enough to couple these modes to the
   unstable pair in the model. MPC built on it fails even the small task (the input chatters and
   the state drifts to the island: final error 0.90, the island is at 0.94), and on the large task
   local-DMDc LQR ends further from the target than no control (1.8 vs 0.94). The spectral-radius
   column in `summary.md` does not catch this, because the slowest closed-loop mode of the triad
   is the unactuated `B2` decay, `exp(-0.5 · 0.1) = 0.951` for every gain.
6. **MPC cost.** Mean solve times with the true or SINDYc model 10–75 ms per step (horizon 20–40,
   one input), depending on machine load, against a control interval of 0.1 and e-folding times of
   0.52 (triad) and 1.1 (Duffing saddle). Wall clock on a shared laptop, single-threaded; nothing
   was optimized for real time.

## Power-balance constrained SINDYc (exploratory)

`power_balance.py`, plan item B, on the forced, dissipative, actuated triad. With forcing,
dissipation and an input, energy is not conserved, but the physics fixes how it changes:

    dE/dt = a · a' = a · (c + input terms)  +  a^T L_s a  +  a · Q(a, a)
                     injected (free)           <= 0          = 0

The fit is constrained so that (i) the quadratic part in the state is energy-preserving,
`a · Q(a, a) = 0` for every `a` (one linear equality per cubic monomial, 56 rows), and (ii) the
symmetric linear part `L_s = (L + L^T) / 2` is negative semidefinite (a semidefinite constraint).
The constant term and every term with an input are left free: they are the injection. It is STLSQ
with the constraints in every least-squares solve (cvxpy, Clarabel); zeroing a coefficient keeps
the problem feasible because the constraints are homogeneous. The same code without constraints
(plain least squares) is the reference, so the comparison isolates the constraints; pysindy's
STLSQ (the pipeline's, with a ridge term 0.05) is shown for reference. The two agree closely with
8 trajectories and differ with 2, where the library is ill-conditioned and the ridge term matters.

**Exact checks against the true triad.** The true coefficients satisfy the equality constraints
exactly (residual 0.0), `max |a · Q(a, a)|` over 2000 random unit vectors is 4e-16, and
`max eig L_s = −0.2` (the damping of `V1` and `B1`, the least damped modes).

Triad data as in the identification study (8 trajectories, or the first 2), with Gaussian
noise of the given fraction of each state's standard deviation (3 noise seeds). Median over
seeds, except `max eig L_s` (largest over seeds) and `bounded` (smallest over seeds: fraction of
10 rollouts of the model over 100 time units, random step inputs, that stay below 1e3). NRMSE on
the 4 held-out step-input trajectories; `P_in` is the injected power `a · (c + input terms)`
along them, compared with the true `a · (c + B u)`.

| train traj. | noise | method | seeds | coef. rel. error | spurious | max abs(a·Q(a,a)) | max eig L_s | NRMSE | P_in rel. error | bounded |
|---|---|---|---|---|---|---|---|---|---|---|
| 8 | 0 | stlsq | 1 | 1.5e-03 | 0 | 2.3e-03 | -0.20 | 0.0138 | 1.0e-02 | 1.0 |
| 8 | 0 | constrained | 1 | 1.3e-03 | 0 | 1.1e-15 | -0.20 | 0.0134 | 1.0e-02 | 1.0 |
| 8 | 0 | pysindy | 1 | 1.5e-03 | 0 | 2.3e-03 | -0.20 | 0.0138 | 1.0e-02 | 1.0 |
| 8 | 0.01 | stlsq | 3 | 9.5e-03 | 3 | 3.6e-02 | -0.19 | 0.0642 | 9.5e-03 | 1.0 |
| 8 | 0.01 | constrained | 3 | 2.4e-03 | 0 | 2.2e-14 | -0.20 | 0.0132 | 9.5e-03 | 1.0 |
| 8 | 0.01 | pysindy | 3 | 9.5e-03 | 3 | 3.6e-02 | -0.19 | 0.0642 | 9.5e-03 | 1.0 |
| 8 | 0.03 | stlsq | 3 | 5.1e-02 | 27 | 2.2e-01 | -0.14 | 0.158 | 4.2e-02 | 1.0 |
| 8 | 0.03 | constrained | 3 | 1.6e-02 | 12 | 8.9e-16 | -0.19 | 0.0774 | 1.0e-02 | 1.0 |
| 8 | 0.03 | pysindy | 3 | 5.1e-02 | 27 | 2.2e-01 | -0.14 | 0.157 | 4.2e-02 | 1.0 |
| 2 | 0 | stlsq | 1 | 4.2e-02 | 13 | 1.8e-01 | -0.19 | 0.163 | 2.8e-02 | 1.0 |
| 2 | 0 | constrained | 1 | 1.2e-03 | 0 | 6.7e-16 | -0.19 | 0.0163 | 9.8e-03 | 1.0 |
| 2 | 0 | pysindy | 1 | 9.6e-03 | 56 | 4.6e-02 | -0.19 | 0.0326 | 1.1e-02 | 1.0 |
| 2 | 0.01 | stlsq | 3 | 1.6e-01 | 36 | 8.7e-01 | -0.11 | 0.621 | 2.5e-02 | 1.0 |
| 2 | 0.01 | constrained | 3 | 8.9e-03 | 5 | 7.2e-16 | -0.19 | 0.0334 | 1.1e-02 | 1.0 |
| 2 | 0.01 | pysindy | 3 | 1.1e-01 | 64 | 6.5e-01 | -0.10 | 0.382 | 1.3e-02 | 1.0 |
| 2 | 0.03 | stlsq | 3 | 4.6e-01 | 87 | 2.4e+00 | +0.10 | 0.959 | 7.1e-02 | 0.8 |
| 2 | 0.03 | constrained | 3 | 9.9e-02 | 59 | 8.9e-16 | -0.16 | 0.208 | 4.8e-02 | 1.0 |
| 2 | 0.03 | pysindy | 3 | 4.1e-01 | 91 | 2.0e+00 | +0.13 | 1.31 | 6.2e-02 | 0.7 |

- **The constraints hold to round-off in every fit** (`|a · Q(a, a)| <= 2e-14`), while the
  unconstrained fits violate energy conservation of the quadratic part by 2e-3 (clean data) up to
  3 (2 trajectories, 3% noise), and with 2 noisy trajectories they have an anti-dissipative linear
  part (`max eig L_s` up to +0.13).
- **They make the fit markedly more data-efficient and noise-robust.** With 2 clean trajectories
  the constrained fit recovers the exact support (error 1.2e-3, as good as 8 trajectories), where
  plain STLSQ has 13 spurious terms and pysindy 56. With 8 trajectories and 1% noise: 0 spurious
  terms vs 3, coefficient error 2.4e-3 vs 9.5e-3, forecast NRMSE 0.013 vs 0.064. With 2
  trajectories and 1% noise: 5 vs 36 / 64 spurious, NRMSE 0.033 vs 0.62 / 0.38. Presumably the
  equality constraints tie the coefficients of the weakly excited modes (`V1, V2, B3`, behind the
  collinear library columns of the identification study) to those of the well-excited ones.
- **Boundedness only separates the methods at the worst data** (2 trajectories, 3% noise): in the
  worst seed 2 and 3 of 10 long rollouts leave the bound for plain STLSQ and pysindy, none for the
  constrained fit. In all other cases every model stays bounded; the triad's dissipation is strong
  enough that unconstrained models rarely blow up.
- **Injected power** is identified to ~1% in the good-data cases by every method (about the size of
  the input-gain error, 0.989 vs 1); with noise the constrained fit is better or equal in median
  (1.0e-2 vs 4.2e-2 at 8 trajectories, 3% noise), but not in every seed.
- **Cost.** The constrained fit (cvxpy with a semidefinite constraint, every STLSQ iteration) takes
  6 s (2 trajectories) to 18 s (8) on this laptop, against 3.5–8 s for the same code unconstrained
  and 0.2 s for pysindy (8 trajectories). Acceptable for a 6-mode model; for larger ROMs the
  semidefinite constraint would need a cheaper formulation, or could be dropped: it was never
  binding here (every constrained fit has `max eig L_s <= −0.16`), so the energy-preserving
  equalities did all the work.
- Limits: one system, in its own energy-orthonormal coordinates, with a library that contains the
  true model; threshold not tuned. Exploratory, as the brief asks.

## Decisions and why

- **`step(state, u, t, dt)` on the plant, controller as a plain callable.** The plant owns its
  integrator and the controller owns its model; `simulate_closed_loop` only alternates them. This
  is the shape a chunked or restarted external code needs (one call per control interval), and it
  keeps the open-loop `generate` path untouched: Duffing's and the triad's outputs, and a full
  pipeline run, are bit-identical to `main`.
- **Zero-order hold everywhere.** The applied input is piecewise constant, `Trajectory.u[k]` is the
  value held from `t_k`, and the recorded `u_fn` replays it exactly. Excitation steps switch on the
  control grid, so DMDc on the subsampled data sees the true held input.
- **Piecewise integration of ZOH inputs** (`ODESystem.integrate`). An adaptive solver stepping
  across a switch is inaccurate or slow; splitting at the known switch times is exact and cheap.
- **Forcing on `B2`, actuator on `B1`.** Chosen from the linear stability of the laminar state
  (module docstring of `triadic_mhd.py`): a `B2` drive gives an instability that involves the
  magnetic field and saturates into an island, with a physical actuator analogue (current drive).
  `triad.yaml` is this testbed; `TriadicMHD()` without arguments is still the paper's ideal case.
- **One `PolynomialModel` for true and identified models**, so every controller is built by the
  same code from either and the known-answer comparison isolates the model. pysindy's `predict` is
  ~6 ms per call (sklearn validation), so the pipeline's forecasts and any MPC built on it would
  be slow; `PolynomialModel.rhs` is ~6 µs.
- **MPC: L-BFGS-B with the exact adjoint gradient** of the discretized cost instead of SQP with
  finite differences; LQR terminal weight; warm start. A gradient costs ~5 ms for a 40-step horizon.
  Solves take 10–40 ms per step on this laptop, well inside the 0.1 control interval, but this is
  simulation-time only (no attempt at real time).
- **LQR saturated to the same bound as MPC**, so the comparison is fair to the plant. LQR's
  feedforward comes from each model's own operating point at the target.
- **DMDc in two variants**: same data as SINDYc (the plan's same-data rule) and local data (how a
  linear design model would be identified in practice). The first alone would be a straw man.
- **Library with a constant term for both systems**, so the absence of forcing (Duffing) and its
  value (triad) are identified, not assumed. Repo defaults for the optimizer (STLSQ 0.05) and
  derivatives (second-order differences); no tuning to these systems.

## Caveats

- Clean, densely sampled data throughout the control study (noise only in the identification
  sweep). The identified models are therefore very close to the truth, and the SINDYc and
  true-model controllers are nearly indistinguishable; that is the known-answer check, not a
  robustness result.
- Full-state feedback; no estimation from probes.
- MPC solves a non-convex problem with a local method from a warm start; see the Duffing bound
  sweep at 0.3 and the horizon study for what that does.
- Settling time is coarse (one control interval) and uses a fixed absolute tolerance of 0.01.

## Open questions and next steps

- **A triad task where the nonlinear model matters.** Island recovery is LQR-easy. Candidates:
  the actuator on a mode that reaches the unstable pair only through the quadratic coupling (e.g.
  on `V2` or `B3`); tracking a moving or off-equilibrium target; a state constraint (bounded `|V3|`)
  that MPC can respect and LQR cannot. Each is a small change in `TASKS` / `triad.yaml`.
- **MPC robustness to its own non-convexity** (Duffing, bound 0.3, horizon 40): multiple shooting,
  a few restarts, or an energy-shaping terminal cost. Worth fixing before comparing models with MPC
  on harder plants, since a solver failure looks like a model failure.
- **Noise and partial observation in the loop.** Everything here is full-state and clean in closed
  loop. The identification sweep says SINDYc tolerates 1% noise; how that propagates to control,
  and a state estimator from a few probes, are untested.
- **Local DMDc and MPC.** Why local DMDc MPC fails on the small triad task while its LQR works
  (spurious couplings to weakly excited modes are the hypothesis, not tested). Rank truncation
  or a regularized fit would be the first try; it matters because DMDc + LQR is the first baseline
  on the PDE.
- **Pipeline speed.** `scripts/run.py data=triad ...` takes ~90 s, almost all in pysindy's
  `predict` during the forecast (~6 ms per call). `PolynomialModel.from_sindy` gives the same
  right-hand side in ~6 µs; using it in `simulate_model` for polynomial libraries would be a
  one-function change, left alone here to keep the open-loop path unchanged.
- **Power-balance constraints beyond the triad.** The energy-preserving constraint holds in the
  triad's own (orthonormal, energy-norm) coordinates. For POD coordinates of MHD fields it needs
  POD in the energy inner product (velocity and magnetic field together), and the injection
  terms then include boundary and source work. Whether the constrained model also gives better
  controllers under noise is untested; the control study used clean data only.
- **M1.** A PDE plant implements `step` (see above); POD encoding goes in the controller or a thin
  wrapper. The data-diversity result says identification runs on MUG need varied initial states
  (not just longer runs).
