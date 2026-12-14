"""
Train a grid network (CNN or ResNet from dynabench.model) on cached KS frames with the
Dynabench protocol, then score it with evaluate.py.

    uv run python experiments/dynabench/train_ml.py --model cnn --L 16 --H 8
    uv run python experiments/dynabench/train_ml.py --model resnet --H 1 --n-train 100
    uv run python experiments/dynabench/train_ml.py --model cnn --smoke   # 2 min end-to-end

Protocol (Dynabench §4.2)
-------------------------
- Input: the H most recent true frames stacked along channels (oldest first); output: the
  next frame, predicted directly (not as an increment).
- Training: one-step MSE with teacher forcing (eq. 9). Each sample is a random window of
  H + 1 consecutive frames from a random training trajectory.
- Evaluation: closed-loop rollout of R = 16 frames (eq. 10), on the fixed test windows.

Not specified by the paper or the dynabench repo, so chosen here and recorded in the results:
architecture sizes (defaults are dynabench's own: 1 hidden layer / 1 residual block, 64
channels, 3x3, circular padding), Adam, learning rate, batch size, LR schedule, stopping.

Training runs in fixed-size *intervals* of gradient steps rather than epochs, so the stopping
rule means the same thing at every n_train: after each interval, the one-step MSE on the
validation trajectories is computed; the LR halves after `lr_patience` intervals without
improvement, and training stops after `patience`, keeping the best weights.

The whole training split lives on the GPU as one tensor; batches are gathered by indexing.

Closed-loop stability (departures from plain Dynabench, both off by default)
-----------------------------------------------------------------------------
With plain one-step training, the L=22 CNN reaches one-step MSE ~1e-3 yet its rollouts
grow ~10x per step (MSE ~1e12 at step 16): errors in the spatial-mean mode and in a band
around |k| ~ 10 are amplified, because the training data never constrain the map off the
attractor. Two standard remedies:
- `--noise s`: add N(0, s^2) to the input frames during training (targets stay clean), so
  the network learns to pull perturbed states back (Sanchez-Gonzalez et al. 2020).
- `--zero-mean`: subtract the spatial mean of each predicted frame. The cached data are
  mean-free by construction (see generate.py), so this is exact, not an approximation.

dynabench 0.4.4 bug: `ResNet` keeps its residual blocks in a plain Python list, so they are
not registered as submodules (not in .parameters(), not moved by .to(), not in state_dict).
`ResNet` below re-wraps them in an nn.ModuleList.
"""

from __future__ import annotations

import argparse
import copy
import json
import pathlib
import subprocess
import time

import numpy as np
import torch
import torch.nn as nn
from dynabench.model import CNN
from dynabench.model import ResNet as _DynabenchResNet

try:
    from . import data as D
    from . import evaluate as E
except ImportError:  # run as a script
    import data as D
    import evaluate as E

HERE = pathlib.Path(__file__).resolve().parent
CHECKPOINTS = HERE / "checkpoints"


class ResNet(_DynabenchResNet):
    """dynabench's ResNet with its residual blocks registered (see module docstring)."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.resblocks = nn.ModuleList(self.resblocks)


class ZeroMean(nn.Module):
    """Wrap a model so that each predicted frame has zero spatial mean."""

    def __init__(self, inner: nn.Module):
        super().__init__()
        self.inner = inner

    def forward(self, x):
        y = self.inner(x)
        return y - y.mean(dim=(-2, -1), keepdim=True)


def build_model(
    name: str, H: int, layers: int, channels: int, kernel: int, zero_mean: bool = False
) -> nn.Module:
    if name == "cnn":
        m = CNN(H, 1, hidden_layers=layers, hidden_channels=channels, kernel_size=kernel)
    elif name == "resnet":
        m = ResNet(H, 1, resblock_layers=layers, resblock_channels=channels, kernel_size=kernel)
    else:
        raise ValueError(f"unknown model {name!r}")
    return ZeroMean(m) if zero_mean else m


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


@torch.no_grad()
def rollout(model: nn.Module, history: torch.Tensor, R: int) -> torch.Tensor:
    """(B, H, ny, nx) -> (B, R, ny, nx): feed each prediction back into the lookback."""
    x, out = history, []
    for _ in range(R):
        y = model(x)  # (B, 1, ny, nx)
        out.append(y)
        x = torch.cat([x[:, 1:], y], dim=1)
    return torch.cat(out, dim=1)


def sample_batch(frames: torch.Tensor, H: int, batch: int, gen: torch.Generator):
    """Random (H + 1)-frame windows: inputs (B, H, ny, nx), targets (B, 1, ny, nx)."""
    n, T = frames.shape[:2]
    i = torch.randint(n, (batch,), device=frames.device, generator=gen)
    s = torch.randint(T - H, (batch,), device=frames.device, generator=gen)
    idx = s[:, None] + torch.arange(H + 1, device=frames.device)[None, :]
    w = frames[i[:, None], idx]
    return w[:, :H], w[:, H:]


@torch.no_grad()
def one_step_mse(model: nn.Module, frames: torch.Tensor, H: int, batch: int = 1024) -> float:
    """Mean one-step MSE over every (H + 1)-window of `frames` (teacher forcing)."""
    n, T = frames.shape[:2]
    total, count = 0.0, 0
    starts = torch.arange(T - H, device=frames.device)
    for i in range(n):
        idx = starts[:, None] + torch.arange(H + 1, device=frames.device)[None, :]
        w = frames[i][idx]  # (T - H, H + 1, ny, nx)
        for b in range(0, w.shape[0], batch):
            x, y = w[b : b + batch, :H], w[b : b + batch, H:]
            total += torch.sum((model(x) - y) ** 2).item() / y[0].numel()
            count += x.shape[0]
    return total / count


@torch.no_grad()
def rollout_mse_val(model: nn.Module, val: np.ndarray, H: int, device, n_windows: int = 256):
    """MSE at step 1 and step R on a fixed subset of validation windows (monitoring only)."""
    windows = D.window_starts(val.shape[0], val.shape[1], stride=8)
    windows = windows[np.linspace(0, len(windows) - 1, min(n_windows, len(windows))).astype(int)]
    w = torch.from_numpy(D.gather(val, windows)).to(device)
    pred = rollout(model, w[:, D.H_MAX - H : D.H_MAX], D.R)
    mse = torch.mean((pred - w[:, D.H_MAX :]) ** 2, dim=(2, 3))
    med = torch.nan_to_num(mse, nan=float("inf")).median(dim=0).values
    return float(med[0]), float(med[-1])


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


def gpu_free_gb() -> float | None:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"], text=True
        )
        return float(out.split()[0]) / 1024
    except Exception:
        return None


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--model", choices=["cnn", "resnet"], required=True)
    p.add_argument("--L", type=float, default=16.0)
    p.add_argument("--H", type=int, default=8, help="lookback (Dynabench: 8)")
    p.add_argument("--n-train", type=int, default=None, help="prefix of the cache (default all)")
    p.add_argument("--frame-dt", type=float, default=1.0)
    p.add_argument("--layers", type=int, default=1, help="CNN hidden layers / ResNet blocks")
    p.add_argument("--channels", type=int, default=64)
    p.add_argument("--kernel", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--interval", type=int, default=1000, help="gradient steps per validation")
    p.add_argument("--max-intervals", type=int, default=300)
    p.add_argument("--patience", type=int, default=20, help="intervals without improvement")
    p.add_argument("--lr-patience", type=int, default=6)
    p.add_argument("--min-lr", type=float, default=1e-6)
    p.add_argument("--noise", type=float, default=0.0, help="input noise std (normalized)")
    p.add_argument("--zero-mean", action="store_true", help="project out the output's mean")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-tf32", action="store_true", help="strict fp32 convolutions")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--data", default=None, help="cache name (default: ks_L<L>)")
    p.add_argument("--tag", default="", help="suffix for the result name")
    p.add_argument("--smoke", action="store_true", help="tiny end-to-end run")
    args = p.parse_args()

    if args.smoke:
        args.n_train, args.interval, args.max_intervals = 10, 100, 5
        args.tag = args.tag or "smoke"

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device)
    if args.no_tf32:
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
    if device.type == "cuda":
        free = gpu_free_gb()
        if free is not None and free < 4:
            print(f"WARNING: only {free:.1f} GB free on the GPU (llama-server running?)")

    data = D.load(args.L, n_train=args.n_train, frame_dt=args.frame_dt, name=args.data)
    train = torch.from_numpy(data.train).to(device)
    val = torch.from_numpy(data.val).to(device)
    print(f"data: {data.info()}")

    model = build_model(
        args.model, args.H, args.layers, args.channels, args.kernel, args.zero_mean
    ).to(device)
    n_params = count_params(model)
    print(f"{args.model}: {n_params} parameters on {device}")

    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, factor=0.5, patience=args.lr_patience, min_lr=args.min_lr
    )
    gen = torch.Generator(device=device).manual_seed(args.seed)

    name = f"{args.model}_{data.tag}_dt{args.frame_dt:g}_H{args.H}_n{data.n_train}_s{args.seed}" + (
        f"_{args.tag}" if args.tag else ""
    )
    history, best, best_state, bad = [], np.inf, None, 0
    train_seconds = 0.0
    for it in range(args.max_intervals):
        model.train()
        sync(device)
        t0 = time.perf_counter()
        running = 0.0
        for _ in range(args.interval):
            x, y = sample_batch(train, args.H, args.batch_size, gen)
            if args.noise > 0:
                x = x + args.noise * torch.randn(x.shape, device=device, generator=gen)
            loss = torch.mean((model(x) - y) ** 2)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            running += loss.detach()
        sync(device)
        dt = time.perf_counter() - t0
        train_seconds += dt

        model.eval()
        v1 = one_step_mse(model, val, args.H)
        r1, rR = rollout_mse_val(model, data.val, args.H, device)
        sched.step(v1)
        lr = opt.param_groups[0]["lr"]
        history.append(
            {
                "interval": it,
                "train_loss": float(running) / args.interval,
                "val_one_step": v1,
                "val_rollout_step1_median": r1,
                "val_rollout_stepR_median": rR,
                "lr": lr,
                "seconds": dt,
            }
        )
        print(
            f"[{it:3d}] train {history[-1]['train_loss']:.3e}  val 1-step {v1:.3e}  "
            f"val rollout step{D.R} median {rR:.3g}  lr {lr:.1e}  {dt:.1f}s",
            flush=True,
        )
        if v1 < best:
            best, best_state, bad = v1, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= args.patience:
                print(f"early stop after {it + 1} intervals")
                break
        if not np.isfinite(v1):
            print("validation loss is not finite; stopping")
            break

    if best_state is None:
        raise RuntimeError("validation loss was never finite; nothing to evaluate")
    model.load_state_dict(best_state)
    model.eval()
    CHECKPOINTS.mkdir(exist_ok=True)
    torch.save(
        {"state_dict": best_state, "args": vars(args), "n_params": n_params},
        CHECKPOINTS / f"{name}.pt",
    )

    def forecast(hist: np.ndarray) -> np.ndarray:
        x = torch.from_numpy(np.ascontiguousarray(hist)).to(device)
        y = rollout(model, x, D.R)
        sync(device)
        return y.cpu().numpy()

    hp = {k: v for k, v in vars(args).items() if k not in ("tag", "smoke", "device")}
    record = {
        "model": args.model,
        "n_train": data.n_train,
        "n_params": n_params,
        "hyperparameters": hp,
        "device": str(device),
        "tf32_cudnn": torch.backends.cudnn.allow_tf32,
        "fit_seconds": train_seconds,
        "fit_seconds_excl_first_interval": train_seconds - history[0]["seconds"],
        "intervals_run": len(history),
        "best_val_one_step": best,
        "train_history": history,
    }
    E.evaluate(name, forecast, data, H=args.H, record=record)
    print(json.dumps({k: record[k] for k in ("fit_seconds", "n_params", "best_val_one_step")}))


if __name__ == "__main__":
    main()
