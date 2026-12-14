# Dynabench comparison: POD + SINDy vs grid networks on 2D Kuramoto–Sivashinsky

Hardcoded scripts, not wired into Hydra or `romctl/pipeline.py`. Two systems: periodic KS
(`romctl.systems.KuramotoSivashinsky2D`, the Dynabench analogue) and KS with the instability confined
to an ellipse (`HeterogeneousKS2D`, see the last findings section). They reuse `romctl.pod`. Plan and background: `obsidian/notes/Dynabench Comparison.md`
(local vault). This file records what was actually implemented and where it departs from that plan.

## Running (on the training machine, from the repo root)

```bash
uv run python experiments/dynabench/check_solver.py --L 22         # solver sanity checks
uv run python experiments/dynabench/generate.py --L 22              # ~45 min on 4 cores -> cache/
uv run python experiments/dynabench/evaluate.py --L 22              # persistence + predict-zero
uv run python experiments/dynabench/train_ml.py --model cnn --H 8   # or resnet, --H 1, --n-train N
uv run python experiments/dynabench/galerkin.py --n-train 1000      # POD-Galerkin diagnostic
uv run python experiments/dynabench/run_sindy.py --n-train 100      # [--discrete] [--ranks ...]
uv run python experiments/dynabench/pod_sampling.py --L 22          # POD modes vs training sample
uv run python experiments/dynabench/compare.py --L 22               # table + MSE-vs-step figure
bash experiments/dynabench/queue_l22.sh 2>&1 | tee logs/queue_l22.log   # first full pass

# Symmetry-broken KS: every script takes --data <cache name>; this system uses frame spacing 4
uv run python experiments/dynabench/generate.py --system hks --L 22 --ax 10 --ay 5 --t-end 500 \
    --n-train 1000 --n-val 50 --n-test 100      # ~85 min on 6 cores, 3.8 GB -> cache/hks_L22_10x5.npz
uv run python experiments/dynabench/run_sindy.py --data hks_L22_10x5 --frame-dt 4 --n-train 100 \
    --ranks 4 9 16                               # likewise evaluate, galerkin, pod_sampling, compare
```

Every model is a forecast function scored by `evaluate.py` on the same test windows. Each run writes
`results/<name>.json` (summary, configuration, timing, provenance) and `results/<name>.npz`
(per-window, per-step MSE). `cache/`, `checkpoints/` and `logs/` are not in git.
`--smoke` on `train_ml.py` and `--tag smoke` elsewhere mark throwaway runs; `compare.py` skips them.

## Files

| File | What it does |
|---|---|
| `check_solver.py` | Linear growth, time-step convergence, mean removal, chaos/settling, leading Lyapunov exponent (2D, and 1D at L = 22) |
| `survey_attractors.py` | Settling statistics over 32 trajectories per L |
| `generate.py` | `--system ks` (periodic) or `hks` (instability confined to an ellipse); joblib-parallel trajectories, train / val / test from separate seed streams, float32 `.npz` |
| `data.py` | Load by cache name, normalize, frames, fixed test windows |
| `evaluate.py` | Closed-loop rollout MSE, summaries (median / IQR / mean, divergence, VPT), baselines, results I/O |
| `train_ml.py` | CNN / ResNet (`dynabench.model`), one-step MSE training, early stopping |
| `run_sindy.py` | POD (`romctl.pod`) + quadratic SINDy (continuous or discrete), Gram-matrix STLSQ, threshold picked on validation |
| `galerkin.py` | Intrusive POD-Galerkin model at the same ranks: the best a quadratic model in r POD modes can do |
| `pod_sampling.py` | POD of two disjoint sets of training trajectories: do they give the same modes, or only the same subspace? |
| `compare.py` | Summary table and MSE-vs-step figure |

## Protocol as implemented

- **System.** `u_t = -∇²u - ∇⁴u - ½|∇u|²` on `[0, L)²`, mean removed. 64² ETDRK4 solve, observed on 32²
  by spectral truncation, sampled every 0.5, kept over t ∈ [100, 300].
- **Data.** 1000 train, 50 val, 100 test trajectories (seed streams 0, 2, 1). Smaller training sets are
  prefixes.
- **Units.** u / std(full training split). Predicting 0 gives MSE ≈ 1, two decorrelated fields ≈ 2.
- **Frames and windows.** Frame spacing Δt = 1. A test window is 8 history frames + 16 targets, starting
  every 8 frames: 23 windows per trajectory, 2300 in all. H = 1 models use the last history frame of the
  same windows.
- **Networks.** Dynabench protocol: H frames stacked as channels → next frame, one-step MSE with teacher
  forcing, closed-loop R = 16 at test time. The paper and repo give no training hyperparameters, so these
  were chosen: dynabench's default sizes (1 hidden layer / 1 residual block, 64 channels, 3×3, circular
  padding), Adam 1e-3, batch 64, LR halved on plateau, early stopping on validation one-step MSE, checked
  every 1000 steps. All are recorded in the results.
- **SINDy.** POD (`romctl.pod.compute_pod`) from all training samples, coordinates scaled to unit
  variance, quadratic library with bias, STLSQ (threshold picked by the validation mean VPT, see 9). Continuous time fits finite-difference
  derivatives at dt = 0.5; discrete time fits the frame-to-frame map. Rollouts use RK4 in latent space,
  with divergence marked at |a| > 100.

## Findings so far (2026-12-12)

1. **Solver bug, fixed** (`868d2be`). An anti-Hermitian component in the kx = 0 and Nyquist columns of
   the rfft2 state grew invisibly at the unstable linear rate and blew the solve up at t ≈ 350
   regardless of dt_sim or grid. It had been contaminating the field at ~1e-4 by t = 300.
2. **L = 16 is not a usable chaotic case.** 18 of 32 trajectories settle to steady or travelling states,
   and one Lyapunov estimate was ≤ 0. **L = 22 is** chaotic: λ₁ ≈ 0.17 (Lyapunov time ≈ 5.7), so 16 frames
   ≈ 2.8 Lyapunov times. Persistence saturates at MSE ≈ 1.9 by step 8, like Dynabench's KS (1.90).
3. **L = 22 needs many POD modes:** ranks 33 / 67 / 110 for 90 / 99 / 99.9% energy (the note's
   12 / 29 / 47 were for L = 16).
4. **POD-Galerkin at these ranks is unstable.** It blows up within a few time units even with an implicit
   solver, and its derivative R² is −0.5 / 0.48 / 0.63 at ranks 33 / 67 / 110 (pilot, n_train = 20). At
   rank 33 every retained mode is linearly unstable and no dissipative scales are kept, so the truncation
   has nothing to cap growth (the u-form nonlinearity is not energy-preserving). A quadratic library
   containing the Galerkin model is therefore no guarantee of a usable model here.
5. **dynabench 0.4.4 `ResNet` bug:** its residual blocks sit in a plain list, so they are never trained,
   moved to the GPU or saved. Fixed by a subclass in `train_ml.py`.
6. **Plain one-step training gives unstable rollouts.** The protocol-faithful CNN (n_train = 1000,
   H = 8) reaches one-step MSE 7e-4, yet its rollout error grows ~10× per step (median MSE 1e12 at
   step 16, every window diverged, VPT 3 vs persistence 2); H = 1 is worse (1e44). The error spectrum
   shows the growth in the spatial-mean mode and in a band around |k| ≈ 10, i.e. directions the
   training data never constrain. Rollouts get *worse* as one-step training improves (step-16
   median 7 after the first 1000 steps, 1e12 at the end), so early stopping on one-step MSE does not help.
7. **Input noise fixes it.** Training on inputs perturbed by N(0, σ²) (targets clean), with the
   output's spatial mean projected out (exact: the data are mean-free), 30k-step sweep at n = 1000, H = 8:

   | variant | val step-16 median | test step-1 / step-16 median | test diverged | test VPT |
   |---|---|---|---|---|
   | CNN plain | 2.7e9 | 9.1e-4 / 2.8e9 | 2300 | 4 |
   | CNN zero-mean only | 6.4e12 | 4.0e-4 / 7.1e12 | 2300 | 3 |
   | CNN σ = 0.03 | 2.49 | 1.4e-3 / 2.69 | 17 | 6 |
   | CNN zero-mean, σ = 0.01 | 464 | 5.3e-4 / 454 | 2300 | 6 |
   | CNN zero-mean, σ = 0.03 | 1.78 | 8.5e-4 / 1.77 | 0 | 8 |
   | CNN zero-mean, σ = 0.1 | 1.78 | 2.2e-3 / 1.79 | 0 | 6 |
   | ResNet zero-mean, σ = 0.01 | 4.46 | 1.8e-4 / 4.56 | 73 | 10 |
   | ResNet zero-mean, σ = 0.03 | 1.19 | 3.7e-4 / 1.23 | 0 | 11 |
   | ResNet zero-mean, σ = 0.1 | 1.57 | 1.0e-3 / 1.53 | 0 | 9 |

   σ = 0.03 with zero-mean was picked on the validation column; the networks are reported both ways:
   protocol-faithful (`queue_l22.sh`) and stabilized (`--zero-mean --noise 0.03`, tag `stab`,
   `queue_l22_stab.sh`). Step 16 is ≈ 2.8 Lyapunov times, so even a stable model sits near the
   decorrelated value 2 there; VPT and the step-wise curve are the informative numbers.
8. **First full results** (`results/summary_L22.md`, `figures/mse_vs_step_L22.png`; test set,
   medians over 2300 windows; VPT = frames before MSE > 0.5):

   | model | n_train | step-1 MSE | VPT | diverged |
   |---|---|---|---|---|
   | ResNet H=8, σ = 0.03, zero-mean | 1000 | 2.6e-4 | 12 | 0 |
   | ResNet H=1, σ = 0.03, zero-mean | 1000 | 7.3e-4 | 10 | 0 |
   | CNN H=8, σ = 0.03, zero-mean | 1000 | 6.9e-4 | 8 | 0 |
   | SINDy (cont.), POD r = 110, threshold 0 | 1000 | 2.0e-3 | 7 | 7 |
   | SINDy (cont.), POD r = 110, threshold 0 | 100 | 3.2e-3 | 6 | 4 |
   | ResNet H=8, plain | 1000 | 4.5e-4 | 5 | 2300 |
   | CNN H=8, plain | 1000 | 7.3e-4 | 3 | 2300 |
   | POD-Galerkin r = 110 | 1000 | 8.1e-3 | 3 | 2278 |
   | persistence | – | 0.115 | 2 | 0 |

   CNN H=1 diverges even with σ = 0.03 (σ was tuned on CNN/ResNet H=8 only).
9. **Sparsity does not help the POD + SINDy arm here.** At every rank, validation VPT falls
   monotonically with the STLSQ threshold; the selected models are dense (r = 110: all 683,760 terms
   of the quadratic library, ridge α = 0.05). Rank matters most: r = 34 and 68 reach VPT 2 and 4 at best,
   since the POD floor alone is 0.098 / 0.0096 per frame. Discrete-time SINDy is
   worse than continuous at every rank (it diverges at r ≥ 68). The threshold was first chosen by
   the validation step-16 median, which picked models with no terms (= persistence); it is now the
   validation mean VPT. Why the models are dense: see the next section.
10. **Environment.** Python pinned to 3.12 (Hydra 1.3.2 fails on 3.14). pysindy 2.1 moved discrete time to
   `ps.DiscreteSINDy`. pysindy's STLSQ was too slow at these library sizes, hence the Gram-matrix
   implementation (agrees to 1e-9; `run_sindy.py --selftest`). POD now goes through
   `romctl.pod.compute_pod` (SVD) instead of a covariance eigendecomposition: rerunning r = 34,
   n_train = 100 reproduced the committed scan and test MSE (to 6e-8, float32), and `galerkin.py`
   reproduced its n_train = 1000 R² values. The SVD of all 401k snapshots at n_train = 1000 peaks at
   16 GB.

## Why the POD + SINDy models are dense (2026-12-13)

Finding 9 is a property of the POD coordinates, not of STLSQ. `pod_sampling.py`
(`results/pod_sampling_L22.json`) builds POD from two disjoint sets of k training trajectories
and compares the bases:

| k per set | mode overlap \|⟨u_i, v_i⟩\|, median, r = 34 / 68 / 110 | subspace angle, median, r = 34 / 68 / 110 | λ_{i+1} / λ_i, median, r = 110 |
|---|---|---|---|
| 20 | 0.12 / 0.20 / 0.21 | 4.1° / 1.8° / 0.9° | 0.962 |
| 100 | 0.23 / 0.24 / 0.24 | 1.8° / 0.7° / 0.4° | 0.981 |
| 500 | 0.38 / 0.29 / 0.31 | 0.8° / 0.3° / 0.2° | 0.991 |

The two bases span the same subspace, but their individual modes are largely unrelated, and more
data does not fix that. The KS data are statistically invariant under translations and reflections
of the periodic square, so POD tends to Fourier modes, and the modes of one wavevector orbit
({(±m, ±n), (±n, ±m)}, 4 or 8 real modes) have equal energy: the energy ratios above approach 1 as
k grows. Inside such a group, which orthonormal basis POD returns is set by sampling noise. Any model
fitted in POD coordinates, the exact Galerkin model included, carries that arbitrary rotation,
which spreads each interaction over every coordinate of the groups involved, so thresholding removes
dynamics rather than noise. This holds for any statistically homogeneous field on a periodic domain
(every Dynabench system), not only KS. (The maximum subspace angle is large, 58–77°, at r = 34 and
110 because those ranks cut through a group; r = 68 falls in a gap: max 2.9° at k = 500.)

A study of the same fits in an energy-ranked Fourier basis, which removes the rotation, found
sparse models there (~1–3% of the library) with the same or better validation skill. It was removed
from the branch; see commits `a6eb02a`..`1f5d23b`.

## A system where POD + SINDy should work: KS confined to an ellipse (2026-12-13)

The section above says the trouble is the symmetry of the periodic domain, not KS. To test that
directly, `HeterogeneousKS2D` (`romctl/systems/kuramoto_sivashinsky.py`) keeps everything else
fixed (L = 22, 64² solve observed on 32², ETDRK4, mean removed, dt = 0.5) and makes the
anti-diffusion coefficient vary in space:

    u_t = -div(a(x) grad u) - lap² u - ½ |grad u|²,   a = 1 inside a 20 × 10 ellipse, -1 outside

(tanh wall of width 1, ellipse centred). Inside it is standard KS; outside every mode decays. This
breaks translation and the square's D4 symmetry; what is left (reflections about the ellipse axes)
is abelian, so it forces no degenerate POD modes. The mean is still exactly decoupled. Checks: with
a ≡ 1 the solver reproduces `KuramotoSivashinsky2D` bit for bit; ETDRK4 error falls ~12× per halving
of dt_sim.

**Choice of ellipse** (12 trajectories each, t ∈ [100, 400], scratch survey not kept):

| semi-axes | behaviour | λ₁ | POD ranks 90 / 99 / 99.9% |
|---|---|---|---|
| 8 × 5 | settles to a steady state | – | – |
| 9 × 6 | periodic | ≈ 0 | 4 / 10 / 19 |
| 10 × 5 | **chaotic** | 0.035 | **4 / 9 / 16** |
| 10 × 6 | periodic | ≈ 0 | – |
| 10 × 7 | chaotic | 0.05–0.1 | 11 / 29 / 52 |
| 10 × 8 | chaotic, near-circular: near-degenerate modes again | – | 14 / 34 / 59 |

10 × 5 is the low-dimensional chaotic case. Its Lyapunov time (~28) is 5× KS's, so at Δt = 1 the
16-frame test horizon would be 0.6 Lyapunov times and every model would look good. **This system
uses frame spacing Δt = 4** (16 frames ≈ 2.3 Lyapunov times, vs 2.8 for KS at Δt = 1), and t ∈
[100, 500] so each test trajectory still gives 10 windows (1000 in all). Data: 1000 / 50 / 100
trajectories, same seed streams as KS.

**Normalization.** The u-form nonlinearity leaves a large static pattern (std 4.9 vs 2.2 for the
fluctuations), so `data.py` subtracts the per-pixel mean of the full training split before scaling
(periodic KS is unchanged). VPT below is in time units (for KS at Δt = 1, time units = frames).

**Results** (`results/*hks_L22_10x5*`, test set, n_train = 100 unless noted):

| | r = 4 | r = 9 | r = 16 |
|---|---|---|---|
| energy | 91.8% | 99.1% | 99.87% |
| POD mode overlap, two disjoint sets of 100 (KS: 0.24) | 1.00 | 1.00 | 1.00 |
| POD mode overlap, two disjoint sets of 20 (KS: 0.12–0.21) | 0.99 | 0.99 | 0.97 |
| Galerkin R² / rollout | 0.38 / all diverge | 0.79 / all diverge | 0.69 / 78% diverge |
| SINDy (continuous) VPT median, n = 100 | 12 | 36 | 40 |
| SINDy VPT median, n = 20 | 12 | 36 | 40 |
| SINDy step-1 MSE median | 0.10 | 0.0085 | 0.0013 |
| SINDy diverged windows (of 1000), n = 100 / 20 | 63 / 82 | 4 / 9 | 85 / 0 |
| selected threshold → active terms (library size), n = 100 | 0.003 → 43 (60) | 0 → 495 (495) | 0.003 → 1316 (2448) |

Baselines: persistence VPT 0 (step-1 MSE 0.77 at Δt = 4), predict-mean VPT 0. Discrete-time SINDy
diverges at r ≥ 9.

What this shows:

1. **The basis problem is gone.** POD modes are reproducible to overlap 0.97–1.00 from 20
   trajectories, against 0.12–0.24 for periodic KS at any sample size. That confirms the diagnosis
   in the previous section.
2. **POD + SINDy works in the useful sense.** Nine modes and 495 coefficients forecast ~1.3
   Lyapunov times, it needs only 20 trajectories (n = 20 matches n = 100), and it fits in under a
   second. Galerkin at the same ranks is unstable (R² ≤ 0.79), so the regression is learning the
   closure for the truncated modes, not just recovering Galerkin coefficients.
3. **It is still not sparse.** Validation skill again falls once the threshold removes more than
   ~half the library (r = 9: 0.01 → 215 terms, VPT 30 vs 35; 0.03 → 114 terms, 257 of 500
   diverged). With reproducible modes this is no longer sampling noise: a quadratic Galerkin model in
   POD coordinates is generically dense, ⟨φᵢ, N(φⱼ, φₖ)⟩ is rarely exactly zero, and the closure term
   is dense too. With r ≈ 10 a dense model is small anyway. The claim to make for POD + SINDy is "low
   dimension, small and data-efficient model", not "sparse".
4. Some rollouts still diverge (up to 8.5% of windows), so the mean step-16 MSE is infinite in
   most runs; medians are the meaningful summary.

## Plan for the networks on the confined system (not run: golem's GPU is busy)

1. **Data on golem.** Copy `cache/hks_L22_10x5.npz` (3.8 GB) rather than regenerate (~1 h on 4
   cores; the seed streams make either identical). Check free disk first: golem had ~8 GB.
2. **Same runs as KS**, at `--data hks_L22_10x5 --frame-dt 4`: CNN and ResNet, H = 8 and 1,
   n_train = 1000, plain one-step training and the stabilized variant that KS needed (input noise
   σ = 0.03, zero-mean output). The zero-mean projection is still valid: the solver removes the
   spatial mean and the subtracted mean field has zero spatial mean.
3. **Give the networks the geometry.** A CNN with circular padding is translation-equivariant, but
   the dynamics now depend on position through a(x). After the static pattern is subtracted, the
   network can only infer where the ellipse is from where the field happens to be active. POD gets
   the geometry for free through its modes. Add a `--static-channel a` option to `train_ml.py` that
   appends a(x) (from the cache metadata) as a constant input channel, and run both: protocol-faithful
   (no channel) and geometry-aware. The geometry-aware run is the fair comparison.
4. **Data efficiency.** Also train at n_train = 20 and 100, matching the SINDy runs. SINDy at n = 20
   is as good as at n = 100; whether the networks are is the interesting question here.
5. **Fewer training pairs.** At Δt = 4 a trajectory gives 101 frames instead of 201. If the networks
   are data-starved, sample windows at every one of the 8 sub-frame offsets of the 0.5-spaced
   samples (8× more pairs, same physics); record which was used.
6. **SINDy at n_train = 1000** for completeness, on golem (the POD of 800k snapshots needs ~13 GB).
7. `compare.py --data hks_L22_10x5 --frame-dt 4` for the table and figure, next to the KS table.

## Departures from the vault note

- L = 22 only (see 2), not L = 16 + 22.
- The validation set is its own seed stream rather than 10% of the training trajectories, so the training
  set at every n_train is an exact prefix and every data budget shares the same validation data.
- Normalization uses the std of the full training split, so MSE units are the same at every n_train.
- No Lyapunov-based choice of frame spacing for periodic KS: at L = 22, Δt = 1 already gives a
  meaningful horizon. The confined system does use one (Δt = 4).
- Networks are also trained with input noise and a zero-mean output (see 7); Dynabench uses neither.
- NeuralPDE is not included (by request); the FNO is not included yet.
