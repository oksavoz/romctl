# Reduced-MHD tearing: a first look at the plant

Exploratory check of the "reduced-MHD tearing" candidate plant of the MHD plan
(`obsidian/notes/MHD Plan.md`, local vault): build it, see whether it behaves like
tearing, whether its current-drive actuator poses a control problem, and whether
the actuated dynamics are low-rank enough for SINDYc in POD coordinates. Open loop
only (apart from one proportional-feedback authority check), no tuning, no
constraints. It decides nothing by itself; it is evidence for choosing the anchor.

## Running (from the repo root)

```bash
uv run pytest tests/test_reduced_mhd.py              # 8 tests, ~5 s
uv run python experiments/tearing/physics.py         # ~1 h on 10 cores (resolution checks dominate)
uv run python experiments/tearing/actuator.py        # ~45 min on 10 cores; needs physics.py
uv run python experiments/tearing/ensemble.py        # ~40 min on 10 cores; needs physics.py
```

Every run is cached in `experiments/tearing/cache/` (gitignored, ~100 MB), so a
rerun only recomputes what is missing. Results: `results/*.json` and figures.
Timings are on the laptop with two scripts sharing 12 cores.

## The plant (`romctl/systems/reduced_mhd.py`, `conf/data/tearing.yaml`)

2D reduced MHD on a doubly periodic box `[0, 2pi) x [0, Ly)`,

    omega_t + [phi, omega] = [psi, J] + nu lap(omega)
    psi_t   + [phi, psi]   = eta (J - J_eq - u g(x, y))

with equilibrium `psi_eq = cos x`, held against resistive decay by the source `J_eq`.
The state is the perturbation `(phi, psi1 = psi - psi_eq)` on a `(2, ny, nx)` grid,
so the equilibrium is the zero state. The solver is pseudo-spectral ETDRK4, with the
same machinery as the KS solver. It implements `DynamicalSystem.step`, so it runs in
`simulate_closed_loop` unchanged. A test checks closed loop against open-loop replay
to 1e-13.

- **Two sheets.** `cos x` has current sheets at `x = 0` and `x = pi`. Outer
  tearing theory gives `f'' + (1 - k^2) f = 0`. The unstable mode has the same sign
  at both sheets, with `Delta' = 2 alpha tan(alpha pi / 2)`, `alpha = sqrt(1 - k^2)`.
  The O-point of one island therefore sits at the y of the other's X-point.
- **Reference:** `k1 = 2pi / Ly = 0.9`, so `Delta' = 0.71` and only `m = 1` can
  tear. `eta = nu = 3e-3` (S = 333, Pm = 1). Solver 64 x 128, observed 32 x 64,
  `dt_sim = 0.05`, samples every 5.
- **Actuator:** one input `u`, the peak amplitude of two Gaussian current-drive
  deposits (width 0.3) at the island O-points `(0, 0)` and `(pi, Ly/2)`, signed so
  that `u > 0` shrinks an island with O-point at `y = 0`. In units of the
  equilibrium current density, it is the analogue of ECCD.
- **Sign, and why it is not the tokamak one.** Co-current drive at the O-point
  *grows* the island here. In a field-reversed sheet the O-point is a
  concentration of the sheet current, a current filament, so co-current drive feeds it.
  The stabilizing sign is counter-current at the O-point. In a tokamak the island
  lives in the helical flux of a sheared field and the sign is the other way round.
  The first version had the tokamak sign; a test caught it.
- **Symmetry.** The `y -> -y` reflection is enforced (`symmetric=True`): psi even,
  phi odd. It pins the O- and X-points at `y = 0, Ly/2` and removes the translation
  symmetry along the sheet, which made periodic-KS POD modes degenerate. Physically
  this is a deposit locked to the island phase.
- **Diagnostics:** `mode_amplitude` gives `a1`, the signed `cos(k1 y)` amplitude of
  psi1 on the sheet: positive for the phase the deposit targets, about half the
  reconnected flux in the linear regime. `island` gives the reconnected flux
  `psi(O) - psi(X)` and the island width from the separatrix crossings, with
  spectral interpolation along the O-point row. The width matches the exact
  separatrix of a pure `cos(k y)` island to 0.3%. `energy` and `energy_coordinates`
  give `(-lap)^(1/2)` applied to `(phi, psi1)`, whose plain L2 norm is the MHD
  energy; POD of these fields is POD in the energy inner product.

Tests (`tests/test_reduced_mhd.py`, 8):
- the equilibrium is a fixed point
- ideal total energy is conserved to 1e-8 relative (perturbation energy alone is
  not, because it exchanges with the cross term `int psi1 cos x`)
- the symmetry is preserved
- `k = 0.8` is unstable and `k = 1.25` stable
- the island width matches the separatrix
- `u > 0` shrinks a seed island and `u < 0` grows it
- closed loop equals open-loop replay

## 1. Is it tearing? (`physics.py`)

![](results/physics_linear.png)

**Linear growth rate** from an `m = 1` seed of 1e-8, fitted while the amplitude is
below 1e-5. The FKR column is the constant-psi, inviscid rate
`0.548 Delta'^0.8 eta^0.6 k^0.4`.

| k | Delta' | Pm | eta = 1e-2 | 3e-3 | 1e-3 | 3e-4 | local slope (last two) |
|---|---|---|---|---|---|---|---|
| 0.8 | 1.65 | 0.01 | 0.0346 (0.73 FKR) | 0.0188 (0.82) | 0.0102 (0.86) | 0.0049 (0.85) | 0.61 |
| 0.8 | 1.65 | 1 | 0.0194 (0.41) | 0.0108 (0.47) | 0.0057 (0.48) | 0.0026 (0.46) | 0.64 |
| 0.9 | 0.71 | 0.01 | 0.0152 (0.60) | 0.0091 (0.74) | 0.0049 (0.77) | 0.0024 (0.79) | 0.58 |
| 0.9 | 0.71 | 1 | 0.0043 (0.17) | 0.0035 (0.29) | 0.0022 (0.34) | 0.0011 (0.37) | 0.54 |

At `eta = 3e-3`, Pm = 1: γ = 0.044, 0.036, 0.019, 0.011, 0.0035, 0.0002, −0.009 for
k = 0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 1.1.

- At low Pm the rate tends to the FKR value as η decreases (0.73 → 0.86 of it), and
  the local slope is 0.58–0.61 against FKR's 3/5. The η^{3/5} scaling and the
  coefficient both check out.
- At Pm = 1 the rate is a roughly η-independent fraction of FKR for k = 0.8
  (0.41–0.48). For k = 0.9 the fraction is smaller and still rising (0.17 → 0.37):
  viscosity matters more when Δ' is small.
- The k-dependence is right: unstable for k < 1, marginal near k = 0.95–1, and
  stable at 1.1. At small k (Δ' large) the rate falls further below FKR (0.31 of it
  at k = 0.3), as expected once the constant-psi assumption fails.
- **Resolution.** The growth rate is converged to 4 digits on 64 x 32. The
  nonlinear runs at double resolution and half the step (128 x 256, `dt_sim =
  0.025`) agree with the reference to 1e-9 in island width and flux, so the
  reference grid is more than enough at S = 333.

![](results/physics_nonlinear.png)
![](results/physics_snapshots.png)

**Nonlinear evolution** from a 1e-4 seed, in two regimes:

- **k = 0.9 (reference): classic.** Exponential growth to W ≈ 0.3 (t ≈ 1100),
  then algebraic growth peaking at dW/dt = 1.0e-3 near W ≈ 0.8, against the
  Rutherford estimate 1.22 η Δ' = 2.6e-3. A lower value is expected at Pm = 1,
  since viscosity reduces the Rutherford rate as well. Saturation follows at
  W = 2.06 (t = 6000, still creeping by 1% per 1000), against the small-Δ' estimate
  2.44 Δ' = 1.74 (Escande–Ottaviani / Militello–Porcelli; quoted from memory, to be
  checked). Slow: the whole evolution takes ~6000 time units, about 2 minutes of
  CPU per 1000.
- **k = 0.8: complete reconnection.** With Δ' = 1.65 the island does not saturate
  inside the box (2.44 Δ' = 4 > pi). After algebraic growth there is a fast phase,
  dW/dt up to 0.12 near t ≈ 1000, with an overshoot in the reconnected flux
  (1.6 → 1.17). The flux then reorganizes into large islands that fill the box.
  This is the X-point collapse regime Loureiro et al. (2005) describe for this
  equilibrium. It is interesting, but it is a topology change rather than an island
  to shrink, so it is not the reference.

## 2. Is there a control problem? (`actuator.py`)

![](results/actuator.png)

All runs start from the saturated reference island (W = 2.06, a1_sat = 0.209).

**Constant drive** (deposit width 0.3 unless stated), after 3000 time units:

| u | W at end | a1 / a1_sat at end | what happens |
|---|---|---|---|
| −0.2 | 2.69 | 1.52 | co-current at O-points: island grows |
| 0.05 | 1.93 | 0.89 | slow shrink, still moving |
| 0.1 | 1.74 | 0.75 | slow shrink, still moving |
| 0.2 | 1.17 | 0.36 | shrinks steadily |
| 0.5 | — | −3.2 | shrinks to W = 0.36 (t = 945), **flips** phase at t = 965, then the same drive feeds the flipped island until it fills the box |
| 1.0 | — | −2.6 | the same, flip at t = 435 |
| 0.5, width 0.15 | 1.54 | 0.60 | narrower deposit, ~4× less total current: slower |
| 0.5, width 0.6 | — | −2.7 | wider: flips at t = 400 |

- **The actuator needs u of order 0.2–1** (driven current comparable to the
  equilibrium current density) to act within a few thousand time units. The first
  pass, at u ≤ 0.1, was too weak to tell anything. The response is resistive:
  `psi` changes at rate `eta u g_1`, with `g_1 ≈ 0.2` the deposit's `m = 1`
  projection.
- **Overdriving flips the island.** Constant drive that removes the island keeps
  pushing and creates an island of the opposite phase. Its O-points are now where
  the deposits act as co-current drive, so it grows past the original size.
  Removing an island with open-loop drive needs timing, or feedback. This matches
  the "flip instability" reported for persistent helical current drive in reduced
  MHD (*Stabilizing effect of helical current drive on tearing modes*, PoP 25,
  012510, 2018).

**Local response along the free island growth.** At states with W = 0.04 … 1.7,
the response of a1 after 50 time units to a held input step du, relative to no
input:

| W | 0.04 | 0.10 | 0.30 | 0.60 | 1.00 | 1.40 | 1.70 |
|---|---|---|---|---|---|---|---|
| gain, du = 0.005 | −0.0325 | −0.0325 | −0.0323 | −0.0318 | −0.0313 | −0.0298 | −0.0281 |
| gain, du = 0.5 | −0.0322 | −0.0321 | −0.0319 | −0.0308 | −0.0306 | −0.0298 | −0.0283 |
| local growth rate of a1 | 0.0032 | 0.0035 | 0.0035 | 0.0030 | 0.0017 | 0.0008 | 0.0003 |

- **The input enters almost linearly and additively.** The gain changes by 14% from
  zero to a near-saturated island, and by at most 3% between a step of 0.005 and
  one of 0.5.
- **The drift is strongly nonlinear.** The local growth rate falls tenfold from
  the linear phase to near saturation (Rutherford, then saturation). Put together,
  a1 behaves like a 1D pitchfork, `a1' ≈ f(a1) + b u`: unstable at 0, stable at
  ±a1_sat, with a nearly constant `b ≈ −6.4e-4` per unit u per time unit.
- From these numbers, the largest drift `f` is about 1e-4 per time unit (near
  W ≈ 1), so the static drive needed to push a saturated island back is
  u ≈ 0.16. That fits the table: 0.1 stalls, 0.2 goes through. This is the
  analogue of Duffing's barrier force in M0, but for a first-order (overdamped)
  plant there is no swing-up: below the threshold no controller can remove the
  island, above it a saturated proportional law can. That is an inference from
  the probes, not tested directly.

**Proportional feedback** `u = clip(K a1 / a1_sat, ±bound)`, starting from the
saturated island:

| K | bound | W at t = 2000 | notes |
|---|---|---|---|
| 1 | 0.3 | 0.79 | a forced equilibrium (offset) |
| 3 | 0.3 | 0.40 | saturated at the bound until t ≈ 1850 |
| 1 | 1.0 | 0.69 | offset |
| 3 | 1.0 | 0.01 | W < 0.1 by t = 1150; u decays to 1e-4: island removed and held |

![](results/actuator_step.png)

**Fast transients.** A step in u excites Alfvénic ringing in the kinetic energy
(period ≈ 13, damped within ~60), which is energetically negligible (about 5e-5).
a1 responds as a smooth resistive ramp, so samples every 5 resolve the island
dynamics. They do not resolve the ringing, which the POD below hardly sees.

## 3. Is it low-rank enough for SINDYc? (`ensemble.py`)

12 open-loop runs of 3000 time units: 8 for training, 4 held out.
- **Initial states** alternate between small random symmetric perturbations (psi1
  RMS log-uniform in [1e-4, 1e-2]) and the saturated island, scaled by U(0.2, 1),
  in either phase, plus a 1e-3 perturbation.
- **Input:** random steps with |u| ≤ 0.5, held 100.
- **POD** on the energy coordinates (energy inner product), not centred, since
  the equilibrium is the zero state.
- **SINDYc** on per-mode standardized coefficients with time in units of 100:
  quadratic in (a, u) without a constant, STLSQ (ridge 1e-3) at three thresholds.
  The baseline is a linear model in the same coordinates, fitted by plain least
  squares.
- Each held-out run is forecast from its first projected state with its own input.

![](results/ensemble_pod.png)

**POD:**

| r | 1 | 2 | 3 | 4 | 6 | 8 | 12 |
|---|---|---|---|---|---|---|---|
| training energy captured | 0.9673 | 0.99845 | 0.99943 | 0.99977 | 0.99992 | 0.99996 | 0.99999 |
| held-out energy not captured | 6e-2 | 2.3e-3 | 9e-4 | 3.7e-4 | 1.1e-4 | 5.0e-5 | 1.9e-5 |
| largest angle between halves' subspaces | | 1.7° | | 10.6° | 26° | 87° | 87° |

- **Very low-rank.** Two modes hold 99.8% of the energy, three hold 99.9%, six
  hold 99.99%, and the held-out runs are captured almost as well as the training
  runs.
- **Only the leading modes are reproducible.** POD of two disjoint halves of the
  training set gives the same 2-mode subspace (1.7°) and a similar 4-mode one
  (11°). From 6 modes on the subspaces differ, at 26° and then 87° at r = 8, so
  modes beyond about 5 are specific to the data set. With 8 runs, use r ≤ 4–5.

![](results/ensemble_forecast.png)

**SINDYc on the held-out runs.** NRMSE is the median over the runs that stay
bounded, so read it together with the bounded count. VPT is the median over all
four runs, with a 20% error threshold.

| r | model | terms | bounded | NRMSE (coeff.) | NRMSE (a1) | VPT |
|---|---|---|---|---|---|---|
| 2 | linear | 6 | 4/4 | 0.75 | 0.74 | 465 |
| 2 | quadratic, th 0.01 | 14 | 4/4 | 0.41 | 0.40 | 1782 |
| 3 | linear | 12 | 4/4 | 0.76 | 0.75 | 465 |
| 3 | quadratic, th 0.01 | 31 | 4/4 | 0.41 | 0.40 | 1582 |
| 4 | linear | 20 | 4/4 | 0.96 | 0.97 | 495 |
| 4 | quadratic, th 0.01 | 68 | 2/4 | 0.047 | 0.045 | 1502 |
| 4 | quadratic, th 0.03 | 53 | 2/4 | 0.084 | 0.082 | 1270 |
| 6 | quadratic, th 0.01 | 191 | 1/4 | 0.050 | 0.050 | 5 |
| 6 | quadratic, th 0.1 | 137 | 3/4 | 1.14 | 1.15 | 420 |
| 8, 12 | quadratic, all thresholds | 287–1133 | 0/4 | — | — | 5 |
| 8, 12 | linear | 72, 156 | 4/4 | 0.67, 0.88 | 0.67, 0.88 | 458, 418 |

(The full table, with every threshold, is in `results/ensemble.json`.)

- **A nonlinear model is needed, and the reason is visible.** The linear model in
  POD coordinates has one equilibrium, so it cannot represent the two saturated
  islands at ±a1_sat that the data visits. Its forecasts drift off, sometimes with
  the wrong sign (figure). The quadratic model at r = 4 tracks the island flux
  through the input steps to about 5% where it stays bounded.
- **Unconstrained quadratic models go unstable as r grows.** At r = 4, two of
  four forecasts blow up. From r = 6 nearly all of them do, and the fits are
  nearly dense (191 of 210 possible terms at r = 6). This is the failure Kaptanoglu et al.
  report for unconstrained POD-SINDy of MHD, and the one their energy-preserving
  constraint removes. Sparsity is the wrong prior here anyway: a Galerkin model in
  POD coordinates is dense. The thresholds were not tuned beyond three values.
- r = 2–3 are bounded but poor (NRMSE 0.4), so the useful window with this data
  is r ≈ 4, right where the modes stop being reproducible.

## What this says about the anchor

For each claim the plan rests on:

1. **"It is tearing":** yes. Linear rate, scaling and k-dependence agree with
   theory; Rutherford-like growth and a saturated island at k = 0.9; X-point
   collapse at k = 0.8. Cheap (minutes per run) and fully controllable, with
   `step` working in the existing closed loop.
2. **"Nonlinearity is unavoidable":** yes for *modelling*, not shown for
   *control*. The drift is a pitchfork with two saturated islands, the linear
   model in the same coordinates fails to forecast it, and the quadratic model
   succeeds. But the input enters nearly linearly with a nearly constant gain, the
   island dynamics are effectively first-order, and saturated proportional feedback
   on a1 removes the island once the bound exceeds the static threshold (~0.16).
   So island removal with amplitude-only drive may turn out like the triad in M0:
   LQR-easy. That is not tested here (no LQR or MPC was run). Where a nonlinear
   model should matter:
   - **Avoiding the flip with bounded drive:** minimum time or energy without
     overshooting into the opposite island. An MPC with the nonlinear model can
     plan this; a linearization at zero overestimates the drift near saturation
     tenfold.
   - **Deposition position as the input**, which the plan lists as the natural
     second step. It enters nonlinearly, and misalignment is what makes ECCD hard
     in practice.
   - **Output feedback** from edge probes, where the estimator needs the model.
3. **"Low-rank":** yes. Four energy-POD modes capture 99.98% on held-out runs, and
   the leading modes are reproducible across data sets, unlike periodic KS. The
   limiting factor is model stability, not rank.
4. **Constraints (plan item B) are the obvious next step.** The quadratic
   nonlinearity of reduced MHD is energy-preserving in the energy-POD coordinates
   used here. The power-balance constrained SINDYc from M0 (`power_balance.py`)
   applies directly and targets exactly the failure seen at r ≥ 4.

## Caveats

- One resistivity (S = 333) for the ensemble and actuator studies. Real tearing
  problems have S of 1e6 and more; the timescale separation will be much larger.
- The ensemble is small (8 training runs) and the SINDy thresholds are barely
  swept. The bounded/unbounded split at r = 4 rests on 4 test runs.
- The symmetry restriction makes the island phase known (0 or Ly/2). A real
  controller has to track it.
- The "static threshold" and "first-order" statements are inferences from the
  local probes, not tested with a controller.
- Not checked: whether data-driven ROM plus control of tearing modes is a crowded
  topic. Two web searches found the current-drive physics literature (reduced
  MHD, NIMROD, JOREK, DIII-D/TEXTOR feedback, ML-based DIII-D avoidance) but no
  SINDy or POD-ROM control work. That is not a literature review.

## Next steps (suggested)

1. **Energy-preserving constrained SINDYc** (M0's `power_balance.py`) on this
   ensemble, against rank: does it fix boundedness at r = 4–8?
2. **LQR vs SINDy-MPC on island removal** with the bound near the static
   threshold and a no-flip constraint. This tells whether amplitude-only drive is
   LQR-easy, as in the triad.
3. If it is, make **deposition position** an input, and run the same comparison.
