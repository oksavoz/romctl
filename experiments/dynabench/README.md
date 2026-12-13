# Dynabench comparison: POD + SINDy vs grid networks on 2D Kuramoto–Sivashinsky

Hardcoded scripts, KS only, not wired into Hydra or `romctl/pipeline.py`. They reuse
`romctl.systems.KuramotoSivashinsky2D`. Plan and background: `obsidian/notes/Dynabench Comparison.md`
(local vault). This file records what was actually implemented and where it departs from that plan.

## Running (on the training machine, from the repo root)

```bash
uv run python experiments/dynabench/check_solver.py --L 22         # solver sanity checks
uv run python experiments/dynabench/generate.py --L 22              # ~45 min on 4 cores -> cache/
uv run python experiments/dynabench/evaluate.py --L 22              # persistence + predict-zero
uv run python experiments/dynabench/train_ml.py --model cnn --H 8   # or resnet, --H 1, --n-train N
uv run python experiments/dynabench/galerkin.py --n-train 1000      # POD-Galerkin diagnostic
uv run python experiments/dynabench/run_sindy.py --n-train 100      # [--discrete] [--ranks ...]
uv run python experiments/dynabench/compare.py --L 22               # table + MSE-vs-step figure
bash experiments/dynabench/queue_l22.sh 2>&1 | tee logs/queue_l22.log   # first full pass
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
| `generate.py` | joblib-parallel trajectories, train / val / test from separate seed streams, float32 `.npz` |
| `data.py` | Load, normalize, frames, fixed test windows |
| `evaluate.py` | Closed-loop rollout MSE, summaries (median / IQR / mean, divergence, VPT), baselines, results I/O |
| `train_ml.py` | CNN / ResNet (`dynabench.model`), one-step MSE training, early stopping |
| `run_sindy.py` | POD + quadratic SINDy (continuous or discrete), Gram-matrix STLSQ, threshold picked on validation |
| `galerkin.py` | Intrusive POD-Galerkin model at the same ranks: the best a quadratic model in r POD modes can do |
| `compare.py` | Summary table and MSE-vs-step figure |
| `bases.py` | Energy-ranked real Fourier basis (the POD basis translation invariance predicts); selection-rule support (`triad_mask`); exact quadratic coefficients by polarization |
| `sparsity.py` | Diagnostic: is the Galerkin / least-squares model sparse in POD vs Fourier coordinates? |
| `sindy_opt.py` | Gram-matrix SR3 (L0/L1), relative-threshold STLSQ, bagging (E-SINDy), masked and energy-preserving fits, `BlockGram` for high ranks; `python sindy_opt.py` checks SR3 against pysindy |
| `run_sparse.py` | Optimizer x basis x rank scans scored on validation VPT; `--test` scores the selected fits |
| `run_trapping.py` | pysindy TrappingSR3 at low rank, energy-preserving constrained fits, long rollouts |
| `sparse_report.py` | Pareto figure, coefficient-vs-Galerkin figure, `results/sparse_summary_L22.md` |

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
- **SINDy.** POD from all training samples, coordinates scaled to unit variance, quadratic library with
  bias, STLSQ (threshold picked by the validation step-16 median). Continuous time fits finite-difference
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
   validation mean VPT.
10. **Environment.** Python pinned to 3.12 (Hydra 1.3.2 fails on 3.14). pysindy 2.1 moved discrete time to
   `ps.DiscreteSINDy`. pysindy's STLSQ was too slow at these library sizes, hence the Gram-matrix
   implementation (agrees to 1e-9; `run_sindy.py --selftest`).

## Sparsity study (2026-12-13)

Follow-up to finding 9: why is the best POD + SINDy model dense, and does any optimizer fix it?
All runs at n_train = 100, continuous time, validation mean VPT for selection.

1. **POD modes are Fourier modes rotated within symmetry shells.** For statistically homogeneous
   data on a periodic square, POD = Fourier in the infinite-data limit, with each D4 orbit of
   wavevectors ({(±m, ±n), (±n, ±m)}, 4 or 8 real modes) degenerate. The computed POD modes put a
   median 97% of their power in one orbit but only 51% in one ±k pair: `eigh` returns an arbitrary
   rotation inside each orbit. That rotation turns the triad-sparse quadratic term dense.
2. **In a Fourier basis the model is sparse; in POD it is not** (`sparsity.py`,
   `results/sparsity_L22_n100.json`). Translation + inversion symmetry allows a_i a_j in da_l/dt
   only if k_l = ±k_i ± k_j and the parities match (`bases.triad_mask`). The least-squares-optimal
   quadratic model on symmetric data obeys the same rule, closure included.

   | rank | exact Galerkin nonzeros, POD | same, Fourier | symmetry support | dense LS fit: mass inside support (Fourier) |
   |---|---|---|---|---|
   | 36 | 25,308 of 25,308 | 648 | 736 (2.9%) | 93% |
   | 68 | 164,219 of 164,220 | 2,498 | 2,682 (1.6%) | 98.6% |
   | 108 | 647,422 of 647,460 | 6,392 | 6,744 (1.0%) | 99.4% |

   Fourier and POD at the same rank keep the same energy (0.920 / 0.990 / 0.9987) and give the
   same dense fit (R² and val VPT within noise).
3. **Restricting the library to the symmetry support beats the dense fit** (val, n = 100):
   r = 36: VPT 2.81 vs 2.62, diverged 2 vs 17; r = 68: 3.86 vs 3.56; r = 108: **7.16 vs 6.34**,
   step-1 2.1e-3 vs 3.2e-3, with 6,744 instead of 647,460 terms. The r = 108 sparse model at
   n = 100 matches the dense POD model at n = 1000 (val 7.25).
4. **In the Fourier basis every optimizer finds this sparse model on its own** (`run_sparse.py`,
   `figures/sparse_pareto_L22.png`). STLSQ (absolute or relative threshold), SR3-L0, SR3-L1 and
   E-SINDy (SR3-L0 bagged over 10 trajectory groups, 20 bags) all reach a plateau whose support
   is the symmetry support: e.g. r = 108 STLSQ 0.01: 6,007 terms (77 outside the support), val VPT
   7.20, 0 diverged; SR3-L0 0.03: 5,821 terms (1 outside), 7.18; E-SINDy 0.03: 5,780 (0 outside),
   7.13. Below the support size, skill drops fast (r = 108: 2,500 terms → VPT 4). In POD
   coordinates the same thresholds gave strictly worse models (finding 9). **The optimizer was
   not the problem; the coordinates were.**
5. **Sparsity also helps stability at r = 68**, the rank where every model diverges often.
   Test set (2300 windows): dense 1563 diverged (VPT mean 3.64); symmetry support 1432 (3.92);
   SR3-L1 0.03 (1,784 terms, all inside the support) **44** diverged, VPT mean 4.28, step-16
   median 2.65. At r = 36 all sparse fits have test VPT mean 2.70–2.78 and 0–4 diverged vs dense
   2.63 / 20. No r = 108 test evaluation exists (run stopped, see "Not done").
6. **The fitted sparse model is interpretable against the true equation**
   (`figures/sparse_coefs_L22.png`, r = 68): the fitted quadratic coefficients sit on the exact
   Galerkin ones (relative error 15%), while the fitted linear (diagonal) coefficients are
   shifted toward damping (relative error 44%). The closure of the truncated modes shows up as
   extra linear damping, not as new terms.
7. **TrappingSR3's premise fails for 2D KS.** It needs an energy-preserving quadratic term in
   coordinates where |b|² is the energy. The u-form nonlinearity is not (d/dt ½∫u² contains
   −½∫u|∇u|²); the totally symmetric part of the exact Galerkin Q is 71–82% of its norm at
   ranks 8–68. (Global boundedness of 2D KS is itself an open problem.) Imposing the
   energy-preserving constraints that TrappingSR3's global method uses (`sindy_opt.energy_preserving_fit`,
   sparse KKT; matches pysindy TrappingSR3(global) to 1e-15 in R² at r = 8) on the r = 36
   symmetry support: R² 0.53 → 0.32, val VPT 2.81 → 2.15. pysindy's TrappingSR3 itself only runs
   at low rank (its P tensors are r⁴ × n_features; at r = 16, three 30-iteration fits did not finish in ~2 h while sharing the CPU); at r = 8 no model has
   any skill (R² ≈ 0.03) and the final PW still had a positive eigenvalue (no trapping region).
8. **Long rollouts (200 frames from the 50 val initial states, r = 36):** dense 19/50 diverge,
   symmetry support 5/50, energy-preserving 1/50; the bounded ones do not reproduce the
   attractor's energy (symmetry support: mean |b|² 32 vs true 936, decays; energy-preserving:
   8,556, too large).

Not done (stopped at the user's request): POD-basis scans with SR3 / relative STLSQ / E-SINDy
(`queue_sparse_b.sh`), r = 108 masked fits and all r = 108 test evaluations (the r = 108 scan
rows were recovered from the log into `results/sparse_fourier_r108_L22_dt1_n100.json`, marked
`partial`), TrappingSR3 at r = 16 and energy-preserving fits at r ≥ 68, the higher-rank
(r = 148/196/252, `--block`) and n_train = 1000 runs (`queue_sparse2.sh`). The Pareto figure has
no POD curves for that reason.

## Departures from the vault note

- L = 22 only (see 2), not L = 16 + 22.
- The validation set is its own seed stream rather than 10% of the training trajectories, so the training
  set at every n_train is an exact prefix and every data budget shares the same validation data.
- Normalization uses the std of the full training split, so MSE units are the same at every n_train.
- No Lyapunov-based choice of frame spacing: at L = 22, Δt = 1 already gives a meaningful horizon.
- Networks are also trained with input noise and a zero-mean output (see 7); Dynabench uses neither.
- NeuralPDE is not included (by request); the FNO is not included yet.
