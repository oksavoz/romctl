"""
Two-dimensional Kuramoto-Sivashinsky equation on a doubly periodic square [0, L)^2:

    u_t = -lap(u) - lap(lap(u)) - 1/2 |grad u|^2

Derived for laminar flame fronts (Kuramoto; Sivashinsky) and, independently, for
the nonlinear saturation of trapped-ion modes in plasmas (LaQuey, Mahajan,
Rutherford & Tang, PRL 1975).

Convention: the 1/2 on the nonlinear term is explicit. (Dynabench documents the
same form, but its implementation uses py-pde's `gradient_squared`, which has no
1/2, on a (0, 64)^2 grid that its docstring calls (0, 1)^2.)

Linear stability: a Fourier mode with |k| = kappa grows at rate kappa^2 - kappa^4,
so modes with 0 < kappa < 1 are unstable and the number of unstable modes grows
like (L / 2pi)^2. `L` is therefore the complexity knob: L of a few times 2pi gives
low-dimensional chaos; L = 64 (Dynabench) is spatiotemporally chaotic.

Spatial mean
------------
Only gradients of u appear on the right-hand side, so the mean does not feed back
into the other modes, while d/dt mean(u) = -1/2 <|grad u|^2> < 0 drifts without
bound. The mean is removed: the solver drops the k = 0 component of the
nonlinear term, which evolves exactly u - mean(u). Kept, the drift would dominate
the first POD mode and any normalization.

Numerics
--------
Pseudo-spectral in space with 2/3-rule dealiasing of the quadratic term, ETDRK4 in
time (Cox & Matthews 2002, with the contour-integral coefficients of Kassam &
Trefethen 2005), which integrates the stiff linear part exactly. The solver runs
on an `n_grid`^2 grid; observations are spectrally truncated to `n_obs`^2, so the
observed field is band-limited rather than aliased.

Hermitian symmetry
------------------
The state is stored in rfft2's half-plane layout. The kx = 0 and kx = Nyquist
columns hold both +ky and -ky, which for a real field are complex conjugates.
Nothing in the time stepper enforces this: round-off seeds an anti-Hermitian part
in those columns, which `irfft2` silently discards (so it is invisible in u) and
which the nonlinear term never damps, while the linear operator grows it at the
unstable rate kappa^2 - kappa^4. Left alone it grows from 1e-16 to ~1e15 in a few
hundred time units, then leaks back through round-off and the solve blows up
(t ~ 350 at L = 16). `_hermitian` projects those columns back after every step.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from romctl.systems.base import DynamicalSystem, Trajectory


class KuramotoSivashinsky2D(DynamicalSystem):
    """
    Parameters
    ----------
    L : float
        Side length of the periodic domain.
    n_grid : int
        Solver grid points per side (even).
    n_obs : int
        Observed grid points per side (even, <= n_grid). The state has shape
        (1, n_obs, n_obs).
    dt : float
        Sample spacing; a multiple of `dt_sim`.
    dt_sim : float
        Internal ETDRK4 step.
    t0, t_end : float
        First and last sample time. The initial state applies at `t0`.
    seed : int
        Seed for the random initial condition.
    ic_amplitude : float
        Standard deviation of the initial field.
    ic_kmax : float
        Initial condition contains only wavenumbers |k| <= ic_kmax (in units of
        the fundamental 2pi/L), so it is smooth on the observed grid.
    """

    def __init__(
        self,
        L: float = 32.0,
        n_grid: int = 64,
        n_obs: int = 32,
        dt: float = 0.5,
        dt_sim: float = 0.05,
        t0: float = 0.0,
        t_end: float = 200.0,
        seed: int = 0,
        ic_amplitude: float = 0.1,
        ic_kmax: float = 4.0,
    ):
        self.L = float(L)
        self.n_grid = int(n_grid)
        self.n_obs = int(n_obs)
        self.dt = float(dt)
        self.dt_sim = float(dt_sim)
        self.t0 = float(t0)
        self.t_end = float(t_end)
        self.seed = int(seed)
        self.ic_amplitude = float(ic_amplitude)
        self.ic_kmax = float(ic_kmax)

        if self.n_grid % 2 or self.n_obs % 2:
            raise ValueError("n_grid and n_obs must be even")
        if self.n_obs > self.n_grid:
            raise ValueError(f"n_obs={self.n_obs} exceeds n_grid={self.n_grid}")
        if self.dt <= 0 or self.dt_sim <= 0:
            raise ValueError("dt and dt_sim must be positive")
        self.substeps = int(round(self.dt / self.dt_sim))
        if self.substeps < 1 or not np.isclose(self.substeps * self.dt_sim, self.dt):
            raise ValueError(f"dt={self.dt} must be a multiple of dt_sim={self.dt_sim}")
        if self.t_end <= self.t0:
            raise ValueError("t_end must be greater than t0")

        self._setup_operators()

    # -- spectral operators -------------------------------------------------

    def _setup_operators(self):
        n = self.n_grid
        k1 = 2 * np.pi / self.L * np.fft.fftfreq(n, d=1.0 / n)  # full axis
        k1r = 2 * np.pi / self.L * np.fft.rfftfreq(n, d=1.0 / n)  # half axis (rfft)
        self.ky, self.kx = np.meshgrid(k1, k1r, indexing="ij")  # (n, n//2 + 1)
        k2 = self.kx**2 + self.ky**2

        self.lin = k2 - k2**2  # Fourier symbol of -lap - lap^2

        # 2/3 rule on the quadratic term; also drop k = 0 (mean removal).
        kcut = (2.0 / 3.0) * np.abs(k1).max()
        self.dealias = (np.abs(self.kx) < kcut) & (np.abs(self.ky) < kcut)
        self.dealias[0, 0] = False

        # ETDRK4 coefficients via contour integrals (Kassam & Trefethen 2005, eq. 2.5ff).
        h = self.dt_sim
        Lh = h * self.lin
        self.E = np.exp(Lh)
        self.E2 = np.exp(Lh / 2)
        M = 32
        r = np.exp(1j * np.pi * (np.arange(1, M + 1) - 0.5) / M)
        LR = Lh[..., None] + r
        self.Q = h * np.real(np.mean((np.exp(LR / 2) - 1) / LR, axis=-1))
        self.f1 = h * np.real(
            np.mean((-4 - LR + np.exp(LR) * (4 - 3 * LR + LR**2)) / LR**3, axis=-1)
        )
        self.f2 = h * np.real(np.mean((2 + LR + np.exp(LR) * (-2 + LR)) / LR**3, axis=-1))
        self.f3 = h * np.real(
            np.mean((-4 - 3 * LR - LR**2 + np.exp(LR) * (4 - LR)) / LR**3, axis=-1)
        )

    def _nonlinear(self, u_hat: np.ndarray) -> np.ndarray:
        """Fourier transform of -1/2 |grad u|^2, dealiased, mean removed."""
        n = self.n_grid
        ux = np.fft.irfft2(1j * self.kx * u_hat, s=(n, n))
        uy = np.fft.irfft2(1j * self.ky * u_hat, s=(n, n))
        return -0.5 * np.fft.rfft2(ux**2 + uy**2) * self.dealias

    def _hermitian(self, v: np.ndarray) -> np.ndarray:
        """
        Project the self-conjugate columns (kx = 0 and kx = Nyquist) of a half-plane
        spectrum onto Hermitian symmetry, v(-ky) = conj(v(ky)). See the module docstring.
        """
        neg = (-np.arange(self.n_grid)) % self.n_grid  # row index of -ky
        for j in (0, -1):
            col = v[:, j]
            v[:, j] = 0.5 * (col + np.conj(col[neg]))
        return v

    def _step(self, v: np.ndarray) -> np.ndarray:
        """One ETDRK4 step in Fourier space, followed by the Hermitian projection."""
        Nv = self._nonlinear(v)
        a = self.E2 * v + self.Q * Nv
        Na = self._nonlinear(a)
        b = self.E2 * v + self.Q * Na
        Nb = self._nonlinear(b)
        c = self.E2 * a + self.Q * (2 * Nb - Nv)
        Nc = self._nonlinear(c)
        v = self.E * v + Nv * self.f1 + 2 * (Na + Nb) * self.f2 + Nc * self.f3
        return self._hermitian(v)

    # -- observation --------------------------------------------------------

    def observe(self, u: np.ndarray) -> np.ndarray:
        """Spectrally truncate a solver-grid field (n_grid, n_grid) to (n_obs, n_obs)."""
        n, m = self.n_grid, self.n_obs
        if m == n:
            return u.copy()
        U = np.fft.fft2(u)
        idx = np.fft.fftfreq(m, d=1.0 / m).astype(int)  # target modes, as indices into n-grid
        U_m = U[np.ix_(idx, idx)]
        # Zero the target grid's Nyquist row/column: they cannot be represented symmetrically.
        U_m[m // 2, :] = 0
        U_m[:, m // 2] = 0
        return np.real(np.fft.ifft2(U_m)) * (m * m) / (n * n)

    # -- DynamicalSystem ----------------------------------------------------

    def sample_initial_state(self, rng: np.random.Generator) -> np.ndarray:
        """
        Random smooth zero-mean field on the solver grid, shape (n_grid, n_grid).
        The random draw covers only the modes |k| <= ic_kmax, in a fixed order, so
        the same seed gives the same physical field at any `n_grid`.
        """
        n = self.n_grid
        K = int(np.floor(self.ic_kmax))
        if 2 * K + 1 > n:
            raise ValueError(f"ic_kmax={self.ic_kmax} is not resolved by n_grid={n}")
        my = np.arange(-K, K + 1)[:, None]  # mode indices, units of 2pi/L
        mx = np.arange(0, K + 1)[None, :]
        mask = (my**2 + mx**2 <= self.ic_kmax**2) & ((my != 0) | (mx != 0))
        draw = rng.standard_normal((2, *mask.shape))
        coeffs = np.zeros((n, n // 2 + 1), dtype=complex)
        coeffs[my % n, mx] = (draw[0] + 1j * draw[1]) * mask
        u = np.fft.irfft2(coeffs, s=(n, n))
        u -= u.mean()
        std = u.std()
        return u * (self.ic_amplitude / std) if std > 0 else u

    def generate(self, x0: Optional[np.ndarray] = None) -> Trajectory:
        """
        Integrate from `x0` (a solver-grid field, (n_grid, n_grid)) or, if None,
        from a random initial condition drawn with `seed`.
        """
        if x0 is None:
            x0 = self.sample_initial_state(np.random.default_rng(self.seed))
        x0 = np.asarray(x0, dtype=float)
        if x0.shape != (self.n_grid, self.n_grid):
            raise ValueError(f"x0 must have shape {(self.n_grid,) * 2}, got {x0.shape}")

        n_samples = int(round((self.t_end - self.t0) / self.dt)) + 1
        t = self.t0 + self.dt * np.arange(n_samples, dtype=float)

        v = self._hermitian(np.fft.rfft2(x0 - x0.mean()))
        states = np.empty((n_samples, 1, self.n_obs, self.n_obs))
        states[0, 0] = self.observe(np.fft.irfft2(v, s=x0.shape))
        for i in range(1, n_samples):
            for _ in range(self.substeps):
                v = self._step(v)
            u = np.fft.irfft2(v, s=x0.shape)
            if not np.all(np.isfinite(u)):
                raise RuntimeError(f"KS solve blew up at t={t[i]:g}; reduce dt_sim")
            states[i, 0] = self.observe(u)

        return Trajectory(t=t, states=states, state_shape=(1, self.n_obs, self.n_obs))

    def __str__(self) -> str:
        return (
            "u_t = -lap(u) - lap(lap(u)) - 0.5 |grad u|^2  (mean removed)\n"
            f"periodic [0, {self.L:g})^2, solver {self.n_grid}^2 -> observed {self.n_obs}^2, "
            f"dt={self.dt:g}"
        )
