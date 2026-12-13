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
   of the quadratic library, ridge α = 0.05). Rank matters most: r = 34 and 68 cannot beat
   persistence/VPT 4 because the POD floor alone is 0.098 / 0.0096 per frame. Discrete-time SINDy is
   worse than continuous at every rank (it diverges at r ≥ 68). The threshold was first chosen by
   the validation step-16 median, which picked models with no terms (= persistence); it is now the
   validation mean VPT.
10. **Environment.** Python pinned to 3.12 (Hydra 1.3.2 fails on 3.14). pysindy 2.1 moved discrete time to
   `ps.DiscreteSINDy`. pysindy's STLSQ was too slow at these library sizes, hence the Gram-matrix
   implementation (agrees to 1e-9; `run_sindy.py --selftest`).

## Departures from the vault note

- L = 22 only (see 2), not L = 16 + 22.
- The validation set is its own seed stream rather than 10% of the training trajectories, so the training
  set at every n_train is an exact prefix and every data budget shares the same validation data.
- Normalization uses the std of the full training split, so MSE units are the same at every n_train.
- No Lyapunov-based choice of frame spacing: at L = 22, Δt = 1 already gives a meaningful horizon.
- Networks are also trained with input noise and a zero-mean output (see 7); Dynabench uses neither.
- NeuralPDE is not included (by request); the FNO is not included yet.
