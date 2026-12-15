"""
Two-dimensional reduced MHD (Strauss 1976) with a tearing-unstable current sheet and
a localized current-drive actuator: the "reduced-MHD tearing" plant of the MHD plan.

Equations
---------
On the doubly periodic box [0, 2pi) x [0, Ly), with stream function phi, flux
function psi, vorticity omega = lap(phi), current J = lap(psi), v = z x grad(phi),
B = z x grad(psi) and [a, b] = a_x b_y - a_y b_x:

    omega_t + [phi, omega] = [psi, J] + nu lap(omega)
    psi_t   + [phi, psi]   = eta (J - J_eq - J_cd)

The source J_eq holds the equilibrium psi_eq = cos x (J_eq = -cos x, B_y = sin x)
against resistive decay. The solver evolves the perturbation psi1 = psi - psi_eq
(J1 = J - J_eq), so the J_eq source cancels exactly and the equilibrium is the
zero state:

    psi1_t = -[phi, psi_eq + psi1] + eta lap(psi1) - eta J_cd

The state is the perturbation (phi, psi1), shape (2, ny, nx). Its energy is
E = 1/2 int |grad phi|^2 + |grad psi1|^2 (kinetic + perturbed magnetic); see
`energy` and `energy_coordinates`.

Equilibrium and tearing
-----------------------
psi_eq = cos x has two current sheets, at x = 0 (J_eq = -1, psi_eq maximal) and
x = pi (J_eq = +1, psi_eq minimal), where B_y reverses. Outside the resistive
layers a perturbation psi1 = f(x) cos(k y) obeys f'' + (1 - k^2) f = 0, so modes
with k < 1 can tear. The unstable one has f(0) = f(pi) (same sign at both sheets)
and tearing index

    Delta' = 2 alpha tan(alpha pi / 2),   alpha = sqrt(1 - k^2).

With the default Ly = 2pi / 0.8 only the fundamental k = 0.8 is unstable,
Delta' = 1.65: small, so the constant-psi (FKR) regime applies, with linear growth
rate gamma ~ 0.548 Delta'^(4/5) eta^(3/5) (k B'_s)^(2/5) (B'_s = 1), then
algebraic Rutherford island growth, then saturation.

Because f(0) = f(pi), the O-point of one sheet's island sits at the y of the other
sheet's X-point: for f > 0 the O-points are at (0, 0) and (pi, Ly/2).

Actuator
--------
J_cd = u g(x, y): one input, the amplitude u of Gaussian current-drive deposits (the
analogue of ECCD) placed at the island O-points of a mode with f > 0:

    g = G(x - x_d, y - y_d) - G(x - x_d - pi, y - y_d - Ly/2),  G peak 1, width sigma

(x_d = y_d = 0 by default). `u` is therefore the peak driven current density in
units of the equilibrium current. The sign is chosen so that u > 0 shrinks an
island with f > 0: the deposits are *counter* to the local equilibrium current
(J_eq = -1 at x = 0, +1 at x = pi). In a field-reversed sheet the island O-point
is a concentration of the sheet current (a current filament: psi has a maximum
there, so J = lap(psi) has the sign of J_eq), so co-current drive at the O-point
feeds the island and counter-current drive starves it. (In a tokamak, where the
island lives in the helical flux of a sheared field, the stabilizing sign is
co-current at the O-point; the geometry, not the actuator, sets the sign.) A
mode with f < 0 has its O-points where g has its X-point deposits, so the sign of
u that shrinks an island depends on its phase.
The spatial mean of J_cd is dropped (a periodic box carries no net current).

Symmetry
--------
The equations preserve reflection y -> -y with psi even and phi odd. With
`symmetric=True` (the default) the initial state is drawn in that subspace and the
solution is projected onto it every step. This pins the island O- and X-points at
y = 0 and Ly/2 and removes the continuous translation symmetry along the sheet,
which would otherwise make POD modes come in degenerate shifted pairs (the problem
found with periodic KS). It corresponds to a deposit locked to the island phase.
The deposit must then sit at y_d = 0 or Ly/2.

Numerics
--------
Pseudo-spectral with 2/3-rule dealiasing, ETDRK4 (Kassam & Trefethen 2005) with the
dissipation integrated exactly; everything else, including the linear coupling to
the equilibrium (Alfven waves), is in the explicit part, so `dt_sim` is limited by
roughly k_max * max|B| ~ nx / 3. The solver runs on (ny, nx); observations are
spectrally truncated to (ny_obs, nx_obs). A state passed to `generate` or `step` is
at the observed resolution and is zero-padded to the solver grid, so a closed loop
loses the truncated modes each control interval unless the observed grid equals
the solver grid.
"""

from __future__ import annotations

from typing import Mapping, Optional

import numpy as np
import scipy.fft as sfft

from romctl.systems.base import ControlFn, DynamicalSystem, PiecewiseConstantInput, Trajectory
from romctl.systems.inputs import make_excitation

LX = 2 * np.pi


def tearing_delta_prime(k: float) -> float:
    """Tearing index of the unstable mode of psi_eq = cos x at wavenumber k < 1."""
    alpha = np.sqrt(1.0 - k**2)
    return float(2 * alpha * np.tan(alpha * np.pi / 2))


def fkr_growth_rate(k: float, eta: float) -> float:
    """Constant-psi (Furth-Killeen-Rosenbluth) growth rate, inviscid, B'_s = 1."""
    from math import gamma as G

    c = (G(0.25) / (2 * np.pi * G(0.75))) ** 0.8
    return float(c * tearing_delta_prime(k) ** 0.8 * eta**0.6 * k**0.4)


class ReducedMHD2D(DynamicalSystem):
    """
    Parameters
    ----------
    Ly : float
        Box length along the sheet. Modes with 2pi m / Ly < 1 can tear.
    nx, ny : int
        Solver grid (x across the sheet, y along it), even.
    nx_obs, ny_obs : int, optional
        Observed grid (spectral truncation); default the solver grid.
    eta, nu : float
        Resistivity and viscosity (inverse Lundquist and Reynolds numbers).
    dt, dt_sim : float
        Sample spacing (also the natural control interval) and ETDRK4 step.
    deposit_x, deposit_y, deposit_width : float
        Centre of the first deposit (the second is at +pi, +Ly/2) and Gaussian width.
    symmetric : bool
        Restrict to the y -> -y reflection-symmetric subspace (see module docstring).
    excitation : mapping, optional
        Open-loop input for `generate` (`romctl.systems.inputs.make_excitation`);
        None means zero input. Each sampled trajectory draws its own.
    input_seed : int
        Seed of the excitation used by `generate()` without `u_fn`.
    ic_amplitude : float
        RMS of psi1 in the random initial state (phi gets `ic_phi_fraction` of it).
    ic_kmax : int
        Initial perturbation uses harmonics |kx| <= ic_kmax, |m| <= ic_kmax.
    ic_log_range : (float, float), optional
        If set, each sampled initial state draws its amplitude log-uniformly from
        this range instead of using `ic_amplitude`.
    """

    n_control = 1

    def __init__(
        self,
        Ly: float = 2 * np.pi / 0.8,
        nx: int = 128,
        ny: int = 64,
        nx_obs: Optional[int] = None,
        ny_obs: Optional[int] = None,
        eta: float = 3e-3,
        nu: float = 3e-3,
        dt: float = 1.0,
        dt_sim: float = 0.02,
        t0: float = 0.0,
        t_end: float = 500.0,
        deposit_x: float = 0.0,
        deposit_y: float = 0.0,
        deposit_width: float = 0.3,
        symmetric: bool = True,
        excitation: Optional[Mapping] = None,
        input_seed: int = 0,
        seed: int = 0,
        ic_amplitude: float = 1e-3,
        ic_phi_fraction: float = 0.0,
        ic_kmax: int = 3,
        ic_log_range: Optional[tuple[float, float]] = None,
        workers: int = 1,
    ):
        self.Ly = float(Ly)
        self.nx, self.ny = int(nx), int(ny)
        self.nx_obs = self.nx if nx_obs is None else int(nx_obs)
        self.ny_obs = self.ny if ny_obs is None else int(ny_obs)
        self.eta, self.nu = float(eta), float(nu)
        self.dt, self.dt_sim = float(dt), float(dt_sim)
        self.t0, self.t_end = float(t0), float(t_end)
        self.deposit_x, self.deposit_y = float(deposit_x), float(deposit_y)
        self.deposit_width = float(deposit_width)
        self.symmetric = bool(symmetric)
        self.seed = int(seed)
        self.ic_amplitude = float(ic_amplitude)
        self.ic_phi_fraction = float(ic_phi_fraction)
        self.ic_kmax = int(ic_kmax)
        self.ic_log_range = None if ic_log_range is None else tuple(map(float, ic_log_range))
        self.workers = int(workers)

        for name in ("nx", "ny", "nx_obs", "ny_obs"):
            if getattr(self, name) % 2:
                raise ValueError(f"{name} must be even")
        if self.nx_obs > self.nx or self.ny_obs > self.ny:
            raise ValueError("observed grid exceeds the solver grid")
        self.substeps = int(round(self.dt / self.dt_sim))
        if self.substeps < 1 or not np.isclose(self.substeps * self.dt_sim, self.dt):
            raise ValueError(f"dt={self.dt} must be a multiple of dt_sim={self.dt_sim}")
        if self.symmetric and not any(
            np.isclose(np.mod(self.deposit_y, self.Ly / 2), v) for v in (0.0, self.Ly / 2)
        ):
            raise ValueError("symmetric=True needs deposit_y = 0 or Ly/2 (mod Ly)")

        self.state_shape = (2, self.ny_obs, self.nx_obs)
        self._setup()
        self.excitation = None if excitation is None else dict(excitation)
        self.default_u_fn: Optional[ControlFn] = (
            None
            if self.excitation is None
            else self.sample_input(np.random.default_rng(input_seed))
        )

    # -- grids and operators ------------------------------------------------

    @staticmethod
    def _wavenumbers(nx: int, ny: int, Ly: float):
        kx = np.fft.rfftfreq(nx, d=1.0 / nx) * (2 * np.pi / LX)
        ky = np.fft.fftfreq(ny, d=1.0 / ny) * (2 * np.pi / Ly)
        KY, KX = np.meshgrid(ky, kx, indexing="ij")  # (ny, nx//2 + 1)
        return KX, KY

    def grid(self, observed: bool = True) -> tuple[np.ndarray, np.ndarray]:
        """Physical coordinates (x, y), each 1D."""
        nx, ny = (self.nx_obs, self.ny_obs) if observed else (self.nx, self.ny)
        return np.arange(nx) * LX / nx, np.arange(ny) * self.Ly / ny

    def _setup(self):
        nx, ny = self.nx, self.ny
        self.kx, self.ky = self._wavenumbers(nx, ny, self.Ly)
        self.k2 = self.kx**2 + self.ky**2
        self.inv_k2 = np.where(self.k2 > 0, 1.0 / np.where(self.k2 > 0, self.k2, 1.0), 0.0)

        kxmax = np.abs(self.kx).max()
        kymax = np.abs(self.ky).max()
        self.dealias = (np.abs(self.kx) < 2 / 3 * kxmax) & (np.abs(self.ky) < 2 / 3 * kymax)
        self.dealias[0, 0] = False
        self._neg_y = (-np.arange(ny)) % ny  # index of -ky

        x, y = self.grid(observed=False)
        X, Y = np.meshgrid(x, y)
        self.sin_x = np.sin(X)
        self.cos_x = np.cos(X)

        # Actuator shape: periodic Gaussians (sum over nearest images), mean removed.
        def gauss(xc, yc):
            dx = np.mod(X - xc + LX / 2, LX) - LX / 2
            dy = np.mod(Y - yc + self.Ly / 2, self.Ly) - self.Ly / 2
            return np.exp(-(dx**2 + dy**2) / (2 * self.deposit_width**2))

        g = gauss(self.deposit_x, self.deposit_y) - gauss(
            self.deposit_x + np.pi, self.deposit_y + self.Ly / 2
        )
        self.deposit = g - g.mean()
        self.deposit_hat = self._rfft(self.deposit) * self.dealias

        # ETDRK4 coefficients for the two diagonal linear operators (omega, psi1).
        lin = np.stack([-self.nu * self.k2, -self.eta * self.k2])
        h = self.dt_sim
        Lh = h * lin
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

    def _rfft(self, a):
        return sfft.rfft2(a, workers=self.workers)

    def _irfft(self, a, shape=None):
        return sfft.irfft2(a, s=shape or (self.ny, self.nx), workers=self.workers)

    # -- right-hand side ----------------------------------------------------

    def _nonlinear(self, v: np.ndarray, u: float) -> np.ndarray:
        """Explicit part for v = (omega_hat, psi1_hat), shape (2, ny, nx//2+1)."""
        w, p = v
        phi = -w * self.inv_k2
        J1 = -self.k2 * p
        ikx, iky = 1j * self.kx, 1j * self.ky
        d = self._irfft(
            np.stack([ikx * phi, iky * phi, ikx * w, iky * w, ikx * p, iky * p, ikx * J1, iky * J1])
        )
        phx, phy, wx, wy, px, py, jx, jy = d
        psx = px - self.sin_x  # d/dx (psi_eq + psi1), psi_eq = cos x
        jtx = jx + self.sin_x  # d/dx (J_eq + J1),     J_eq = -cos x
        n_w = -(phx * wy - phy * wx) + (psx * jy - py * jtx)
        n_p = -(phx * py - phy * psx)
        out = self._rfft(np.stack([n_w, n_p])) * self.dealias
        if u != 0.0:
            out[1] -= self.eta * u * self.deposit_hat
        return out

    def _project(self, v: np.ndarray) -> np.ndarray:
        if not self.symmetric:
            return v
        w, p = v
        return np.stack([0.5 * (w - w[self._neg_y]), 0.5 * (p + p[self._neg_y])])

    def _step(self, v: np.ndarray, u: float) -> np.ndarray:
        Nv = self._nonlinear(v, u)
        a = self.E2 * v + self.Q * Nv
        Na = self._nonlinear(a, u)
        b = self.E2 * v + self.Q * Na
        Nb = self._nonlinear(b, u)
        c = self.E2 * a + self.Q * (2 * Nb - Nv)
        Nc = self._nonlinear(c, u)
        return self._project(self.E * v + Nv * self.f1 + 2 * (Na + Nb) * self.f2 + Nc * self.f3)

    # -- state <-> spectral -------------------------------------------------

    def _to_spectral(self, state: np.ndarray) -> np.ndarray:
        """Observed (phi, psi1) fields -> solver-grid (omega_hat, psi1_hat), zero-padded."""
        state = np.asarray(state, dtype=float)
        if state.shape != self.state_shape:
            raise ValueError(f"state must have shape {self.state_shape}, got {state.shape}")
        hat = sfft.rfft2(state, workers=self.workers)  # (2, ny_obs, nx_obs//2+1)
        hat *= (self.nx * self.ny) / (self.nx_obs * self.ny_obs)
        full = np.zeros((2, self.ny, self.nx // 2 + 1), dtype=complex)
        iy = np.fft.fftfreq(self.ny_obs, d=1.0 / self.ny_obs).astype(int) % self.ny
        full[:, iy, : self.nx_obs // 2 + 1] = hat
        full[:, 0, 0] = 0  # means carry no physics (gauge of phi, psi)
        v = np.stack([-self.k2 * full[0], full[1]]) * self.dealias
        return self._project(v)

    def _observe(self, v: np.ndarray) -> np.ndarray:
        """Solver (omega_hat, psi1_hat) -> observed (phi, psi1), spectrally truncated."""
        hat = np.stack([-v[0] * self.inv_k2, v[1]])
        m, n = self.nx_obs, self.ny_obs
        iy = np.fft.fftfreq(n, d=1.0 / n).astype(int) % self.ny
        sub = hat[:, iy, : m // 2 + 1].copy()
        sub[:, n // 2, :] = 0  # Nyquist rows/columns of the target grid
        sub[:, :, m // 2] = 0
        sub *= (m * n) / (self.nx * self.ny)
        return sfft.irfft2(sub, s=(n, m), workers=self.workers)

    # -- DynamicalSystem ----------------------------------------------------

    def sample_initial_state(self, rng: np.random.Generator) -> np.ndarray:
        """
        Smooth random perturbation (phi, psi1) on the observed grid, harmonics
        |kx|, |m| <= ic_kmax, reflection-symmetric if `symmetric`. psi1 has RMS
        `ic_amplitude` (or a log-uniform draw from `ic_log_range`).
        """
        K = self.ic_kmax
        nx, ny = self.nx_obs, self.ny_obs
        amp = self.ic_amplitude
        if self.ic_log_range is not None:
            lo, hi = np.log10(self.ic_log_range)
            amp = 10 ** rng.uniform(lo, hi)
        mx = np.arange(0, K + 1)[None, :]
        my = np.arange(-K, K + 1)[:, None]
        mask = (mx > 0) | (my != 0)
        fields = []
        for scale in (self.ic_phi_fraction, 1.0):
            draw = rng.standard_normal((2, *mask.shape))
            c = np.zeros((ny, nx // 2 + 1), dtype=complex)
            c[my % ny, mx] = (draw[0] + 1j * draw[1]) * mask
            f = sfft.irfft2(c, s=(ny, nx))
            s = f.std()
            fields.append(f * (scale * amp / s) if s > 0 else f)
        state = np.stack(fields)
        if self.symmetric:
            state[0] = 0.5 * (state[0] - np.roll(state[0][::-1], 1, axis=0))
            state[1] = 0.5 * (state[1] + np.roll(state[1][::-1], 1, axis=0))
            s = state[1].std()
            state *= amp / s if s > 0 else 1.0
        return state

    def sample_input(self, rng: np.random.Generator) -> Optional[ControlFn]:
        if self.excitation is None:
            return None
        return make_excitation(self.excitation, rng, self.t0, self.t_end, self.n_control)

    def sample_times(self) -> np.ndarray:
        n = int(round((self.t_end - self.t0) / self.dt)) + 1
        return self.t0 + self.dt * np.arange(n, dtype=float)

    def step(self, state: np.ndarray, u: np.ndarray, t: float, dt: float) -> np.ndarray:
        n = int(round(dt / self.dt_sim))
        if n < 1 or not np.isclose(n * self.dt_sim, dt):
            raise ValueError(f"control interval {dt} must be a multiple of dt_sim={self.dt_sim}")
        u = float(np.asarray(u, dtype=float).reshape(-1)[0])
        v = self._to_spectral(state)
        for _ in range(n):
            v = self._step(v, u)
        out = self._observe(v)
        if not np.all(np.isfinite(out)):
            raise RuntimeError(f"reduced MHD blew up in step at t={t:g}; reduce dt_sim")
        return out

    def generate(
        self, x0: Optional[np.ndarray] = None, u_fn: Optional[ControlFn] = None
    ) -> Trajectory:
        """
        Integrate from `x0` (observed-grid (phi, psi1)) or a random state from `seed`,
        under `u_fn` (or the configured excitation, or zero). The input is sampled
        once per `dt_sim` step, at its start; a `PiecewiseConstantInput` switching
        on the `dt_sim` grid is therefore applied exactly.
        """
        if x0 is None:
            x0 = self.sample_initial_state(np.random.default_rng(self.seed))
        if u_fn is None:
            u_fn = self.default_u_fn or PiecewiseConstantInput([self.t0], np.zeros((1, 1)))
        t = self.sample_times()
        v = self._to_spectral(x0)
        states = np.empty((t.size, *self.state_shape))
        states[0] = self._observe(v)
        for i in range(1, t.size):
            for j in range(self.substeps):
                v = self._step(v, float(u_fn(t[i - 1] + j * self.dt_sim)[0]))
            states[i] = self._observe(v)
            if not np.all(np.isfinite(states[i])):
                raise RuntimeError(f"reduced MHD blew up at t={t[i]:g}; reduce dt_sim")
        return Trajectory(
            t=t,
            states=states,
            state_shape=self.state_shape,
            u=np.stack([u_fn(ti) for ti in t]),
            u_fn=u_fn,
        )

    # -- diagnostics (observed grid) ----------------------------------------

    def _obs_wavenumbers(self):
        return self._wavenumbers(self.nx_obs, self.ny_obs, self.Ly)

    def energy_coordinates(self, states: np.ndarray) -> np.ndarray:
        """
        (-lap)^(1/2) applied to (phi, psi1): fields whose plain L2 norm, times the
        cell area dx dy / 2, is the perturbation energy. POD of these is POD in the
        MHD energy inner product. Input (..., 2, ny_obs, nx_obs).
        """
        KX, KY = self._obs_wavenumbers()
        k = np.sqrt(KX**2 + KY**2)
        hat = sfft.rfft2(states, axes=(-2, -1), workers=self.workers)
        return sfft.irfft2(hat * k, s=states.shape[-2:], axes=(-2, -1), workers=self.workers)

    def cell_area(self) -> float:
        return LX * self.Ly / (self.nx_obs * self.ny_obs)

    def energy(self, states: np.ndarray) -> np.ndarray:
        """Kinetic and magnetic perturbation energy, shape (..., 2)."""
        q = self.energy_coordinates(states)
        return 0.5 * self.cell_area() * (q**2).sum(axis=(-2, -1))

    def harmonic_energy(self, states: np.ndarray, m_max: int = 4) -> np.ndarray:
        """Total perturbation energy in each y-harmonic m = 0..m_max, shape (..., m_max+1)."""
        KX, KY = self._obs_wavenumbers()
        k2 = KX**2 + KY**2
        hat = sfft.rfft2(states, axes=(-2, -1), workers=self.workers)
        w = np.where(KX == 0, 1.0, 2.0)  # rfft half-plane weights
        dens = (w * k2 * np.abs(hat) ** 2).sum(axis=-3)  # sum phi, psi1
        n = self.nx_obs * self.ny_obs
        dens = 0.5 * self.cell_area() * dens / n
        m = np.rint(np.abs(KY) * self.Ly / (2 * np.pi)).astype(int)
        return np.stack([dens[..., m == j].sum(axis=-1) for j in range(m_max + 1)], axis=-1)

    def mode_amplitude(self, states: np.ndarray, m: int = 1) -> np.ndarray:
        """
        Signed amplitude of the cos(m k1 y) component of psi1 on the sheet x = 0,
        shape (...). For m = 1 it is half the reconnected flux in the linear regime,
        positive for an island with O-point at y = 0 (the phase the deposit
        targets), negative for the opposite phase. Uses the observed grid's x = 0
        column, so it needs no interpolation.
        """
        _, y = self.grid()
        w = np.cos(m * 2 * np.pi / self.Ly * y)
        return (states[..., 1, :, 0] * w).sum(axis=-1) * (2.0 / y.size)

    def island(self, state: np.ndarray, sheet: int = 0) -> dict[str, float]:
        """
        Island diagnostics at the sheet x = 0 (`sheet=0`) or x = pi (`sheet=1`):
        reconnected flux `dpsi` = psi(O) - psi(X) (psi sign-flipped at x = pi so the
        sheet is a maximum), O-point y, and full island `width` across the sheet at
        the O-point (separatrix crossings, linear interpolation). Total psi =
        psi_eq + psi1; extrema in x refined by parabolic interpolation.
        """
        x, y = self.grid()
        psi = state[1] + np.cos(x)[None, :]
        if sheet == 1:
            psi = -psi
        nx = x.size
        c = 0 if sheet == 0 else nx // 2
        half = nx // 4
        cols = (c + np.arange(-half, half + 1)) % nx
        band = psi[:, cols]  # (ny, ncols), sheet in the middle
        i = np.argmax(band, axis=1)
        i = np.clip(i, 1, band.shape[1] - 2)
        rows = np.arange(band.shape[0])
        fm, f0, fp = band[rows, i - 1], band[rows, i], band[rows, i + 1]
        denom = fm - 2 * f0 + fp
        off = np.where(denom < 0, 0.5 * (fm - fp) / np.where(denom < 0, denom, -1), 0.0)
        ridge = f0 - 0.25 * (fm - fp) * off
        jo, jx = int(np.argmax(ridge)), int(np.argmin(ridge))
        psi_o, psi_x = ridge[jo], ridge[jx]
        # Width: along the O-point row, the excursion where psi > psi_X around the
        # O-point. The row is spectrally interpolated (a grid cell is comparable to a
        # small island), then searched over the half period on either side.
        up = 32
        fine = sfft.irfft(sfft.rfft(np.roll(psi[jo], -c)), n=nx * up) * up  # sheet at index 0
        n2 = fine.size // 2
        fine = np.roll(fine, n2)  # sheet at index n2; the other sheet at the ends
        io = n2 + int(np.argmax(fine[n2 - n2 // 2 : n2 + n2 // 2])) - n2 // 2
        width = np.nan
        left = np.nonzero(fine[:io] <= psi_x)[0]
        right = np.nonzero(fine[io:] <= psi_x)[0]
        if left.size and right.size:
            a, b = left[-1], io + right[0]
            xa = a + (psi_x - fine[a]) / (fine[a + 1] - fine[a])
            xb = b - 1 + (psi_x - fine[b - 1]) / (fine[b] - fine[b - 1])
            width = (xb - xa) * LX / fine.size
        return {"dpsi": float(psi_o - psi_x), "width": float(width), "y_O": float(y[jo])}

    def __str__(self) -> str:
        return (
            "reduced MHD: omega_t + [phi,omega] = [psi,J] + nu lap omega; "
            "psi_t + [phi,psi] = eta (J - J_eq - u g)\n"
            f"psi_eq = cos x, box 2pi x {self.Ly:.4g}, eta={self.eta:g}, nu={self.nu:g}, "
            f"solver {self.ny}x{self.nx} -> observed {self.ny_obs}x{self.nx_obs}, "
            f"k1={2 * np.pi / self.Ly:.3g}, Delta'={tearing_delta_prime(2 * np.pi / self.Ly):.3g}"
        )
