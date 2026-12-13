"""
Sparse regression on sufficient statistics (run_sindy.Gram), for libraries too large for
pysindy's optimizers (up to ~6000 features x 110 targets).

  stlsq_rel     STLSQ with the threshold relative to each target's std (per-equation
                normalization: a uniform threshold on unit-variance coordinates prunes the
                slow, large-scale modes, whose derivatives are small, far harder)
  sr3           SR3 relax-and-split (Zheng et al. 2019; pysindy.SR3): one Cholesky factor of
                G/n + I/nu serves every target and iteration; prox = hard (L0) or soft (L1)
                threshold; optional unbiased refit on the final support
  masked        least squares on a fixed support (the translation/inversion selection rules)
  ensemble      E-SINDy-style bagging (Fasel et al. 2022) over trajectory groups: the Gram
                matrix of a bootstrap sample is a sum of per-group Gram matrices; terms kept
                in >= `inclusion` of the bags are refit on all data
All return Xi with shape (n_targets, n_features), like pysindy's coef_.
"""

from __future__ import annotations

import numpy as np
import scipy.linalg

try:
    from .run_sindy import Gram, Library, _solve, stlsq
except ImportError:
    from run_sindy import Gram, Library, _solve, stlsq


class GroupedGram:
    """Per-group Gram matrices (e.g. groups of trajectories) and their sum."""

    def __init__(self, lib: Library, xs: list[np.ndarray], ys: list[np.ndarray], n_groups: int):
        idx = np.array_split(np.arange(len(xs)), n_groups)
        self.groups = []
        for g in idx:
            x = np.concatenate([xs[i] for i in g])
            y = np.concatenate([ys[i] for i in g])
            self.groups.append(Gram(lib, x, y))
        self.total = self.combine(np.ones(len(self.groups), int))

    def combine(self, weights: np.ndarray) -> Gram:
        g = object.__new__(Gram)
        g.G = sum(w * q.G for w, q in zip(weights, self.groups) if w)
        g.B = sum(w * q.B for w, q in zip(weights, self.groups) if w)
        g.yy = sum(w * q.yy for w, q in zip(weights, self.groups) if w)
        g.ysum = sum(w * q.ysum for w, q in zip(weights, self.groups) if w)
        g.n = sum(w * q.n for w, q in zip(weights, self.groups) if w)
        return g


def target_std(gram: Gram) -> np.ndarray:
    return np.sqrt(np.maximum(gram.yy / gram.n - (gram.ysum / gram.n) ** 2, 1e-300))


def scaled(gram: Gram, s: np.ndarray) -> Gram:
    """The same regression with target j divided by s[j]."""
    g = object.__new__(Gram)
    g.G, g.n = gram.G, gram.n
    g.B, g.yy, g.ysum = gram.B / s, gram.yy / s**2, gram.ysum / s
    return g


def stlsq_rel(gram: Gram, threshold: float, alpha: float = 0.05) -> np.ndarray:
    s = target_std(gram)
    return stlsq(scaled(gram, s), threshold, alpha) * s[:, None]


def refit(gram: Gram, support: np.ndarray) -> np.ndarray:
    """Least squares per target on a fixed boolean support (r, p)."""
    r, p = support.shape
    Xi = np.zeros((r, p))
    ridge = 1e-10 * np.trace(gram.G) / p
    for j in range(r):
        S = np.flatnonzero(support[j])
        if S.size:
            Xi[j, S] = _solve(gram.G[np.ix_(S, S)], gram.B[S, j], ridge)
    return Xi


def sr3(
    gram: Gram,
    threshold: float,
    nu: float = 1.0,
    reg: str = "l0",
    relative: bool = True,
    max_iter: int = 300,
    tol: float = 1e-6,
    unbias: bool = True,
    _chol=None,
) -> np.ndarray:
    """
    min_{xi, w} 1/(2n) ||Y - Theta xi||^2 + R(w) + 1/(2 nu) ||xi - w||^2, R = L0 or L1,
    solved by alternating xi = (G/n + I/nu)^-1 (B/n + w/nu) and w = prox(xi). `threshold`
    is the prox threshold on w (L0: keep |xi| >= threshold; L1: shrink by threshold), in
    units of each target's std when `relative`. Returns w (or its unbiased refit).
    """
    s = target_std(gram) if relative else np.ones(gram.B.shape[1])
    G, B = gram.G / gram.n, gram.B / gram.n / s
    p = G.shape[0]
    chol = _chol or scipy.linalg.cho_factor(G + np.eye(p) / nu, check_finite=False)
    w = _solve(G, B, 1e-10 * np.trace(G) / p)  # least-squares start, as pysindy
    for _ in range(max_iter):
        xi = scipy.linalg.cho_solve(chol, B + w / nu, check_finite=False)
        if reg == "l0":
            w_new = np.where(np.abs(xi) >= threshold, xi, 0.0)
        else:
            w_new = np.sign(xi) * np.maximum(np.abs(xi) - threshold, 0.0)
        done = np.abs(w_new - w).max() <= tol * max(np.abs(w_new).max(), 1e-12)
        w = w_new
        if done:
            break
    Xi = w.T * s[:, None]
    return refit(gram, Xi != 0) if unbias else Xi


def ensemble(
    gg: GroupedGram,
    fit,
    n_bags: int = 20,
    inclusion: float = 0.6,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Bagging over groups: `fit(gram) -> Xi` on n_bags bootstrap resamples of the groups.
    Returns (Xi refit on terms with inclusion probability >= `inclusion`, probabilities).
    """
    rng = np.random.default_rng(seed)
    k = len(gg.groups)
    counts = 0
    for _ in range(n_bags):
        w = np.bincount(rng.integers(0, k, k), minlength=k)
        counts = counts + (fit(gg.combine(w)) != 0)
    prob = counts / n_bags
    return refit(gg.total, prob >= inclusion), prob


def stlsq_masked(gram: Gram, mask: np.ndarray, threshold: float, max_iter: int = 20):
    """STLSQ started from a given support (r, p) instead of the full library; relative
    threshold as in stlsq_rel; least-squares refits (the support is already small)."""
    s = target_std(gram)
    Xi = np.zeros(mask.shape)
    ridge = 1e-10 * np.trace(gram.G) / mask.shape[1]
    for j in range(mask.shape[0]):
        S = mask[j].copy()
        for _ in range(max_iter):
            idx = np.flatnonzero(S)
            if not idx.size:
                break
            w = _solve(gram.G[np.ix_(idx, idx)], gram.B[idx, j], ridge)
            keep = np.abs(w) >= threshold * s[j]
            if keep.all():
                Xi[j, idx] = w
                break
            S[idx[~keep]] = False
    return Xi


def energy_preserving_fit(gram: Gram, mask: np.ndarray, lib: Library, ridge_rel: float = 1e-10):
    """
    Least squares on the support `mask` subject to an energy-preserving quadratic part,
    sum_l b_l Q_l(b, b) = 0 for all b (TrappingSR3's equality constraints, Kaptanoglu et
    al. 2021 eq. 5): for every monomial b_x b_y b_z, the coefficients that produce it in
    b . Q(b, b) sum to zero. Meaningful only when the coordinates are orthonormal (|b|^2 is
    the energy). One sparse KKT solve; H is block-diagonal (one block per equation).
    """
    import scipy.sparse as sp
    import scipy.sparse.linalg as spla

    r, p = mask.shape
    G, B = gram.G, gram.B
    ridge = ridge_rel * np.trace(G) / p
    blocks, rhs, var = [], [], []  # var: (equation, column) per unknown
    for j in range(r):
        S = np.flatnonzero(mask[j])
        blocks.append(G[np.ix_(S, S)] + ridge * np.eye(S.size))
        rhs.append(B[S, j])
        var += [(j, c) for c in S]
    H = sp.block_diag(blocks, format="csr")
    rows = {}
    for v, (j, c) in enumerate(var):
        q = c - 1 - r
        if q < 0:
            continue  # constant and linear terms are unconstrained
        key = tuple(sorted((j, int(lib.I[q]), int(lib.J[q]))))
        rows.setdefault(key, []).append(v)
    C = sp.csr_matrix(
        (
            np.ones(sum(len(v) for v in rows.values())),
            (
                np.repeat(np.arange(len(rows)), [len(v) for v in rows.values()]),
                np.concatenate(list(rows.values())),
            ),
        ),
        shape=(len(rows), len(var)),
    )
    K = sp.bmat([[H, C.T], [C, None]], format="csc")
    sol = spla.spsolve(K, np.concatenate([np.concatenate(rhs), np.zeros(len(rows))]))
    Xi = np.zeros((r, p))
    for v, (j, c) in enumerate(var):
        Xi[j, c] = sol[v]
    return Xi


class BlockGram:
    """
    Per-equation sufficient statistics on a fixed support only: G_j = Theta_Sj' Theta_Sj and
    B_j = Theta_Sj' y_j, with S_j = mask[j]. Costs sum_j |S_j|^2 per sample instead of
    n_features^2, so a sparse support (the selection rules) reaches ranks where the full
    Gram matrix would not fit.
    """

    def __init__(self, lib: Library, mask: np.ndarray, xs, ys, chunk: int = 20000):
        r = lib.r
        left = np.concatenate([[0], np.arange(1, r + 1), lib.I + 1])
        right = np.concatenate([[0], np.zeros(r, int), lib.J + 1])
        self.mask, self.S = mask, [np.flatnonzero(m) for m in mask]
        self.G = [np.zeros((S.size, S.size)) for S in self.S]
        self.B = [np.zeros(S.size) for S in self.S]
        x, y = np.concatenate(xs), np.concatenate(ys)
        for k in range(0, x.shape[0], chunk):
            ext = np.concatenate([np.ones((min(chunk, x.shape[0] - k), 1)), x[k : k + chunk]], 1)
            for j, S in enumerate(self.S):
                th = ext[:, left[S]] * ext[:, right[S]]
                self.G[j] += th.T @ th
                self.B[j] += th.T @ y[k : k + chunk, j]
        self.yy, self.ysum, self.n = (y**2).sum(0), y.sum(0), x.shape[0]

    def fit(self, threshold: float = 0.0, max_iter: int = 20) -> np.ndarray:
        """Least squares on each support, then STLSQ (threshold relative to target std)."""
        s = np.sqrt(np.maximum(self.yy / self.n - (self.ysum / self.n) ** 2, 1e-300))
        Xi = np.zeros(self.mask.shape)
        for j, S in enumerate(self.S):
            keep = np.ones(S.size, bool)
            G, B = self.G[j], self.B[j]
            ridge = 1e-10 * max(np.trace(G), 1e-300) / max(S.size, 1)
            for _ in range(max_iter):
                idx = np.flatnonzero(keep)
                if not idx.size:
                    break
                w = _solve(G[np.ix_(idx, idx)], B[idx], ridge)
                ok = np.abs(w) >= threshold * s[j]
                if ok.all():
                    Xi[j, S[idx]] = w
                    break
                keep[idx[~ok]] = False
        return Xi

    def r2(self, Xi: np.ndarray) -> float:
        sse = 0.0
        for j, S in enumerate(self.S):
            w = Xi[j, S]
            sse += self.yy[j] - 2 * w @ self.B[j] + w @ self.G[j] @ w
        sst = (self.yy - self.ysum**2 / self.n).sum()
        return float(1 - sse / sst)


def selftest():
    """sr3 (relative=False, unbias=False) against pysindy.SR3 with the mapped parameters."""
    import warnings

    import pysindy as ps

    rng = np.random.default_rng(1)
    r, lib = 4, Library(4)
    n = 3000
    x = rng.standard_normal((n, r))
    Xi_true = rng.standard_normal((r, lib.n_features)) * (rng.random((r, lib.n_features)) < 0.3)
    y = lib.theta(x) @ Xi_true.T + 0.05 * rng.standard_normal((n, r))
    gram = Gram(lib, x, y)
    for thr in (0.05, 0.2, 0.5):
        nu = 1.0
        ours = sr3(gram, thr, nu=nu, relative=False, unbias=False, max_iter=2000, tol=1e-12)
        nu_ps = nu / n
        opt = ps.SR3(
            reg_weight_lam=thr**2 / (2 * nu_ps), relax_coeff_nu=nu_ps, max_iter=2000, tol=1e-12
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            opt.fit(lib.theta(x), y)
        ref = opt.coef_
        print(
            f"SR3 L0 thr {thr}: max |ours - pysindy| = {np.abs(ours - ref).max():.2e}, "
            f"support equal: {np.array_equal(ours != 0, ref != 0)}, "
            f"active {np.count_nonzero(ours)} (true {np.count_nonzero(Xi_true)})"
        )


if __name__ == "__main__":
    selftest()
