"""
A real Fourier basis ranked by energy: the POD basis that translation invariance predicts.

On a periodic domain with statistically homogeneous data, the POD eigenproblem is
diagonalized by Fourier modes, so in the infinite-data limit POD *is* a Fourier basis. On
the square domain every |k| shell is (nearly) degenerate: the D4 orbit of a wavevector (m, n),
{(+-m, +-n), (+-n, +-m)}, has 4 or 8 real modes (cos and sin per +-k pair) of equal energy.
`eigh` returns an arbitrary orthonormal basis of each such eigenspace, split further by
finite-sample noise, so data-driven POD modes are random rotations of Fourier modes within
(and partly across) shells. That rotation is harmless for projection, but it smears the
triad structure of the quadratic term over every term in the rotated shells.

FourierBasis has the attributes PODBasis exposes (modes, energy, mean, n_snapshots, shape),
so run_sindy.POD truncates it unchanged. Modes are sorted by D4-orbit energy, so ranks at
`orbit_ranks()` keep whole orbits (no symmetry broken by the truncation).

Selection rules. With k_i the wavevector of real mode i and p_i its parity under x -> -x
(+1 for cos, -1 for sin), a translation- and inversion-equivariant quadratic model can
only contain
    a_i      in da_l/dt   if k_i = +-k_l                and p_i = p_l
    a_i a_j  in da_l/dt   if k_l in {+-(k_i + k_j), +-(k_i - k_j)} and p_l = p_i p_j
and no constant term (k = 0 is removed). `triad_mask` gives this support in Library order.
The exact Galerkin model obeys it; so does the least-squares-optimal quadratic model on
data from a translation- and inversion-invariant distribution, closure included.
"""

from __future__ import annotations

import numpy as np


class FourierBasis:
    def __init__(self, snapshots: np.ndarray):
        """snapshots: (M, n, n) mean-free periodic fields."""
        self.shape = snapshots.shape[1:]
        n = self.shape[0]
        assert self.shape == (n, n), "square grids only"
        M = snapshots.shape[0]
        f = np.fft.fftfreq(n, d=1.0 / n).astype(int)
        # one representative per +-k pair: m > 0, or m == 0 and n_ > 0 (fftfreq gives -n/2)
        ks = [
            (int(m), int(q))
            for m in f
            for q in f
            if (m > 0 or (m == 0 and q > 0)) and abs(m) < n // 2 and abs(q) < n // 2
        ]
        y, x = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
        cols, kvec, parity = [], [], []
        for m, q in ks:  # m along y (axis 0), q along x (axis 1)
            phase = 2 * np.pi * (m * y + q * x) / n
            cols += [np.cos(phase).ravel(), np.sin(phase).ravel()]
            kvec += [(m, q), (m, q)]
            parity += [1, -1]
        U = np.array(cols).T * np.sqrt(2.0 / n**2)  # orthonormal columns
        # Nyquist rows/columns (|index| = n/2) are left out: the observed fields carry
        # essentially no energy there and they have no sin partner.

        X = snapshots.reshape(M, -1)
        energy = np.zeros(U.shape[1])
        for b in range(0, M, 20000):
            energy += ((X[b : b + 20000].astype(np.float64) @ U) ** 2).sum(0)

        kvec, parity = np.array(kvec), np.array(parity)
        orbit = np.array([tuple(sorted((abs(m), abs(q)))) for m, q in kvec])
        okey = orbit[:, 0] * 1000 + orbit[:, 1]
        orbit_energy = {k: energy[okey == k].mean() for k in np.unique(okey)}
        oe = np.array([orbit_energy[k] for k in okey])
        order = np.lexsort((-energy, okey, -oe))  # by orbit energy, orbits contiguous

        self.modes, self.energy = U[:, order], energy[order]
        self.kvec, self.parity, self.orbit_key = kvec[order], parity[order], okey[order]
        self.mean = np.zeros(n * n)
        self.n_snapshots = M
        self.total_energy = float((X.astype(np.float64) ** 2).sum()) if M <= 50000 else None

    def orbit_ranks(self) -> np.ndarray:
        """Ranks at which a whole number of D4 orbits is kept."""
        change = np.flatnonzero(np.diff(self.orbit_key) != 0) + 1
        return np.append(change, len(self.orbit_key))

    def rank_for(self, fraction: float) -> int:
        cum = np.cumsum(self.energy) / self.energy.sum()
        return int(np.searchsorted(cum, fraction) + 1)

    def truncate(self, r: int):
        from run_sindy import POD

        p = POD(self, r)
        p.kvec, p.parity = self.kvec[:r], self.parity[:r]
        return p


def triad_mask(kvec: np.ndarray, parity: np.ndarray, ii: np.ndarray, jj: np.ndarray):
    """
    Boolean (r, n_features) support allowed by translation + inversion equivariance, in
    run_sindy.Library order [1, a_i, a_i a_j (i <= j)].
    """
    r = len(kvec)
    k = kvec
    lin = (np.all(k[:, None] == k[None, :], -1) | np.all(k[:, None] == -k[None, :], -1)) & (
        parity[:, None] == parity[None, :]
    )
    ki, kj = k[ii], k[jj]  # (P, 2)
    cands = np.stack([ki + kj, ki - kj], 0)  # (2, P, 2); +- of each is also allowed
    quad = np.zeros((r, len(ii)), bool)
    pp = parity[ii] * parity[jj]
    for t in range(r):
        kt = k[t]
        hit = (np.all(cands == kt, -1) | np.all(cands == -kt, -1)).any(0)
        quad[t] = hit & (pp == parity[t])
    return np.concatenate([np.zeros((r, 1), bool), lin, quad], 1)


def quadratic_coefficients(f, r: int, ii: np.ndarray, jj: np.ndarray, batch: int = 2048):
    """
    Coefficients (r, n_features) of an exactly quadratic map f: (B, r) -> (B, r), in
    Library order, by polarization: c = f(0), linear and diagonal terms from f(+-e_i),
    cross terms from f(e_i + e_j).
    """
    eye = np.eye(r)
    c = f(np.zeros((1, r)))[0]
    fp, fm = f(eye), f(-eye)
    lin = (fp - fm) / 2  # (r, r): row i = d f / d a_i
    diag = (fp + fm) / 2 - c
    quad = np.zeros((len(ii), r))
    for b in range(0, len(ii), batch):
        i, j = ii[b : b + batch], jj[b : b + batch]
        off = i != j
        pts = eye[i] + eye[j]
        val = f(pts)
        q = np.where(off[:, None], val - fp[i] - fp[j] + c, diag[i])
        quad[b : b + batch] = q
    return np.concatenate([c[:, None], lin.T, quad.T], 1)
