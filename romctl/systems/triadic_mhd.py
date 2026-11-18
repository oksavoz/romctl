"""
Carbone & Veltri (1992) triad-interaction model of 2D incompressible MHD, in the
real, zero-background-field form used by Kaptanoglu et al., "Promoting global
stability in data-driven models of quadratic nonlinear dynamics", Eq. (41).

State a = (V1, V2, V3, B1, B2, B3): normalized Fourier amplitudes of velocity and
magnetic field (Alfvén units) on the single triad of wavevectors

    k1 = (1, 1),  k2 = (2, -1),  k3 = (3, 0),   k3 = k1 + k2,
    |k|^2 = 2, 5, 9.

    V1' = -2 nu V1 + 4 (V2 V3 - B2 B3)
    V2' = -5 nu V2 - 7 (V1 V3 - B1 B3)
    V3' = -9 nu V3 + 3 (V1 V2 - B1 B2)
    B1' = -2 mu B1 + 2 (V2 B3 - V3 B2)
    B2' = -5 mu B2 + 5 (V3 B1 - V1 B3)
    B3' = -9 mu B3 + 9 (V1 B2 - V2 B1)

With nu = mu = 0 (the paper's test case) the system conserves energy
E = 1/2 sum(V^2 + B^2), cross-helicity H_c = sum(V B) and the mean-square vector
potential A = sum(B^2 / |k|^2); it is bounded but admits no trapping region. With
nu, mu > 0 and no forcing, every trajectory decays to the origin.

The model is written in the Galerkin form a' = L a + Q(a, a), with Q_ijk symmetric
in (j, k), so the true coefficients are available for the trapping diagnostics
(A^S = L^S - m^T Q) and for the coefficient error E_m.
"""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
from scipy.integrate import solve_ivp

from romctl.systems.base import DynamicalSystem, Trajectory

STATE_NAMES = ["V1", "V2", "V3", "B1", "B2", "B3"]
K_SQUARED = np.array([2.0, 5.0, 9.0])

# Quadratic terms as (equation i, coefficient c, j, k), meaning a_i' += c * a_j * a_k.
# Indices: V1..V3 -> 0..2, B1..B3 -> 3..5.
# fmt: off
_QUADRATIC_TERMS = [
    (0, 4.0, 1, 2), (0, -4.0, 4, 5),   # V1' = 4 (V2 V3 - B2 B3)
    (1, -7.0, 0, 2), (1, 7.0, 3, 5),   # V2' = -7 (V1 V3 - B1 B3)
    (2, 3.0, 0, 1), (2, -3.0, 3, 4),   # V3' = 3 (V1 V2 - B1 B2)
    (3, 2.0, 1, 5), (3, -2.0, 2, 4),   # B1' = 2 (V2 B3 - V3 B2)
    (4, 5.0, 2, 3), (4, -5.0, 0, 5),   # B2' = 5 (V3 B1 - V1 B3)
    (5, 9.0, 0, 4), (5, -9.0, 1, 3),   # B3' = 9 (V1 B2 - V2 B1)
]
# fmt: on


class TriadicMHD(DynamicalSystem):
    """
    Triadic MHD model (6 states, autonomous, no control input).

    Parameters
    ----------
    t0, t_end : float
        First and last sample time (inclusive).
    dt : float
        Sample spacing. The paper uses 1e-3.
    nu, mu : float
        Viscosity and resistivity. The paper's case is nu = mu = 0.
    x0 : sequence of 6 floats, optional
        Initial state (V1, V2, V3, B1, B2, B3) at t0. If omitted, drawn
        uniformly from [-ic_scale, ic_scale]^6 using `seed`.
    ic_scale : float
        Half-width of the random initial-condition box.
    seed : int, optional
        Seed for the random initial condition. Ignored when x0 is given.
    rtol, atol : float
        Solver tolerances. Tight by default: the inviscid invariants are a useful
        check on the data, and solver drift would show up as spurious dissipation.
    method : str
        `scipy.integrate.solve_ivp` method.
    """

    def __init__(
        self,
        t0: float = 0.0,
        t_end: float = 50.0,
        dt: float = 1e-3,
        nu: float = 0.0,
        mu: float = 0.0,
        x0: Optional[Sequence[float]] = None,
        ic_scale: float = 1.0,
        seed: Optional[int] = None,
        rtol: float = 1e-10,
        atol: float = 1e-12,
        method: str = "DOP853",
    ):
        if t_end <= t0:
            raise ValueError(f"t_end ({t_end}) must exceed t0 ({t0})")
        if dt <= 0:
            raise ValueError(f"dt must be positive, got {dt}")
        if nu < 0 or mu < 0:
            raise ValueError(f"nu and mu must be non-negative, got nu={nu}, mu={mu}")

        self.t0 = float(t0)
        self.t_end = float(t_end)
        self.dt = float(dt)
        self.nu = float(nu)
        self.mu = float(mu)
        self.rtol = rtol
        self.atol = atol
        self.method = method
        self.ic_scale = float(ic_scale)

        if x0 is None:
            rng = np.random.default_rng(seed)
            self.x0 = rng.uniform(-ic_scale, ic_scale, size=6)
        else:
            self.x0 = np.asarray(x0, dtype=float)
            if self.x0.shape != (6,):
                raise ValueError(f"x0 must have 6 entries, got shape {self.x0.shape}")

        self.L, self.Q = self._galerkin_coefficients(self.nu, self.mu)

    # ------------------------------------------------------------------ model

    @staticmethod
    def _galerkin_coefficients(nu: float, mu: float) -> tuple[np.ndarray, np.ndarray]:
        """L (6, 6) and Q (6, 6, 6) with Q[i, j, k] = Q[i, k, j]."""
        L = -np.diag(np.concatenate([nu * K_SQUARED, mu * K_SQUARED]))
        Q = np.zeros((6, 6, 6))
        for i, c, j, k in _QUADRATIC_TERMS:
            Q[i, j, k] += c / 2
            Q[i, k, j] += c / 2
        return L, Q

    def rhs(self, t: float, a: np.ndarray) -> np.ndarray:
        V1, V2, V3, B1, B2, B3 = a
        nu, mu = self.nu, self.mu
        return np.array(
            [
                -2 * nu * V1 + 4 * (V2 * V3 - B2 * B3),
                -5 * nu * V2 - 7 * (V1 * V3 - B1 * B3),
                -9 * nu * V3 + 3 * (V1 * V2 - B1 * B2),
                -2 * mu * B1 + 2 * (V2 * B3 - V3 * B2),
                -5 * mu * B2 + 5 * (V3 * B1 - V1 * B3),
                -9 * mu * B3 + 9 * (V1 * B2 - V2 * B1),
            ]
        )

    def sample_times(self) -> np.ndarray:
        n = int(round((self.t_end - self.t0) / self.dt)) + 1
        return self.t0 + self.dt * np.arange(n)

    def sample_initial_state(self, rng: np.random.Generator) -> np.ndarray:
        return rng.uniform(-self.ic_scale, self.ic_scale, size=6)

    def generate(self, x0: Optional[np.ndarray] = None) -> Trajectory:
        x0 = self.x0 if x0 is None else np.asarray(x0, dtype=float)
        if x0.shape != (6,):
            raise ValueError(f"x0 must have 6 entries, got shape {x0.shape}")
        t = self.sample_times()
        sol = solve_ivp(
            self.rhs,
            (t[0], t[-1]),
            x0,
            t_eval=t,
            method=self.method,
            rtol=self.rtol,
            atol=self.atol,
        )
        if not sol.success:
            raise RuntimeError(f"TriadicMHD integration failed: {sol.message}")
        return Trajectory(
            t=t,
            states=sol.y.T,
            state_shape=(6,),
            state_names=list(STATE_NAMES),
        )

    # ------------------------------------------------------------ diagnostics

    @staticmethod
    def invariants(states: np.ndarray) -> dict[str, np.ndarray]:
        """
        Ideal invariants along a trajectory, shape (T,) each: energy E,
        cross-helicity H_c, mean-square vector potential A. Constant when
        nu = mu = 0; use on a fitted model's rollout to test what it conserves.
        """
        V, B = states[..., :3], states[..., 3:]
        return {
            "E": 0.5 * np.sum(V**2 + B**2, axis=-1),
            "H_c": np.sum(V * B, axis=-1),
            "A": np.sum(B**2 / K_SQUARED, axis=-1),
        }

    def coefficient_matrix(self, feature_names: Sequence[str]) -> np.ndarray:
        """
        True coefficients in a PySINDy library's column order, shape
        (6, n_features), for E_m = ||Xi_true - Xi||_F / ||Xi_true||_F.

        `feature_names` is e.g. `PolynomialLibrary(degree=2).get_feature_names(
        STATE_NAMES)`: entries like "1", "V1", "V1^2", "V1 V2". Library terms
        absent from the true model get zero; a true term missing from the
        library raises, since E_m would then be silently wrong.
        """
        index = {name: i for i, name in enumerate(STATE_NAMES)}

        def key(name: str) -> tuple[int, ...]:
            if name.strip() == "1":
                return ()
            idx = []
            for tok in name.split():
                base, _, power = tok.partition("^")
                if base not in index:
                    raise KeyError(f"unrecognised feature {name!r}")
                idx += [index[base]] * (int(power) if power else 1)
            return tuple(sorted(idx))

        col = {}
        for c, name in enumerate(feature_names):
            col[key(name)] = c

        Xi = np.zeros((6, len(feature_names)))
        for i in range(6):
            for j in range(6):
                if self.L[i, j] != 0:
                    Xi[i, self._column(col, (j,))] += self.L[i, j]
            for j in range(6):
                for k in range(j, 6):
                    # Q is symmetric, so a_j a_k (j != k) carries Q_ijk + Q_ikj.
                    c = self.Q[i, j, k] * (1 if j == k else 2)
                    if c != 0:
                        Xi[i, self._column(col, (j, k))] += c
        return Xi

    @staticmethod
    def _column(col: dict, key: tuple[int, ...]) -> int:
        if key not in col:
            names = " ".join(STATE_NAMES[i] for i in key)
            raise KeyError(f"true term {names!r} is not in the library")
        return col[key]

    # ---------------------------------------------------------------- display

    def __str__(self, precision: int = 3) -> str:
        """True equations, formatted as `SINDy.print()` would print them."""
        from itertools import combinations_with_replacement

        names = (
            ["1"]
            + STATE_NAMES
            + [
                f"{STATE_NAMES[j]}^2" if j == k else f"{STATE_NAMES[j]} {STATE_NAMES[k]}"
                for j, k in combinations_with_replacement(range(6), 2)
            ]
        )
        Xi = self.coefficient_matrix(names)
        lines = []
        for i, row in enumerate(Xi):
            terms = [
                f"{c: .{precision}f} {n}" for c, n in zip(row, names) if np.round(c, precision) != 0
            ]
            eq = " + ".join(terms) if terms else f"{0: .{precision}f}"
            lines.append(f"({STATE_NAMES[i]})' = {eq}")
        return "\n".join(lines)
