"""
Which domain sizes L give sustained chaos? Generates (via generate.py) 32 trajectories per L
over t in [0, 400], then reports per L: how many trajectories have settled (late rate of
change < 5% of std per time unit), persistence MSE vs lag, and POD ranks for 90/99/99.9%
energy over t in [100, 300].

    for L in 16 22 32; do uv run python experiments/dynabench/generate.py --L $L --t-start 0 \
        --t-end 400 --n-train 32 --n-val 0 --n-test 0 \
        --out experiments/dynabench/cache/survey_L$L.npz; done
    uv run python experiments/dynabench/survey_attractors.py

Result (2026-12-12): L=16 settles in 18/32 trajectories (several intermittently), so it is
not a usable chaotic test case; L=22 and L=32 settle in 0/32.
"""


import pathlib

import numpy as np

CACHE = pathlib.Path(__file__).resolve().parent / "cache"

for L in (16, 22, 32):
    z = np.load(CACHE / f"survey_L{L}.npz")
    U = z["train"].astype(np.float64)  # (32, T, 32, 32), t = 0..400 at 0.5
    t = z["t"]
    std = U[:, t >= 100].std()
    # rate of change per trajectory in windows of 50 time units
    rel = []
    for a in (100, 200, 300, 350):
        sel = (t >= a) & (t < a + 50)
        du = np.sqrt(np.mean(np.diff(U[:, sel], axis=1) ** 2, axis=(2, 3))).mean(1) / 0.5
        rel.append(du / std)
    rel = np.array(rel).T  # (traj, 4)
    settled = rel[:, -1] < 0.05
    # persistence on chaotic-only vs all, t in [100, 300]
    sel = (t >= 100) & (t <= 300)
    Us = U[:, sel] / U[:, sel].std()
    pers = {
        lag * 0.5: float(np.mean((Us[:, lag:] - Us[:, :-lag]) ** 2)) for lag in (1, 2, 4, 8, 16, 32)
    }
    # POD energy ranks on t in [100, 300]
    X = U[:, sel].reshape(-1, U.shape[-1] ** 2)
    X = X - X.mean(0)
    ev = np.sort(np.linalg.eigvalsh(X.T @ X))[::-1]
    cum = np.cumsum(ev) / ev.sum()
    ranks = [int(np.searchsorted(cum, f) + 1) for f in (0.9, 0.99, 0.999)]
    print(
        f"L={L}: std(u)={std:.2f}, settled (late rel rate < 0.05): {settled.sum()}/{len(settled)}"
    )
    print(
        "   rel rate of change at t=100/200/300/350, settled ones:",
        np.round(rel[settled], 3).tolist(),
    )
    print(
        "   min/median late rel rate among others:",
        np.round(np.min(rel[~settled, -1]), 3) if (~settled).any() else None,
        np.round(np.median(rel[:, -1]), 3),
    )
    print("   persistence MSE vs lag (t.u.):", {k: round(v, 3) for k, v in pers.items()})
    print("   POD ranks 90/99/99.9%:", ranks)
