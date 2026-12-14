"""
Polynomial vector fields with an input, x' = Xi theta(x, u).

theta is the vector of monomials in the joint variable z = (x, u), given by an
exponent matrix `powers` of shape (n_features, n_x + n_u). This is the layout of
pysindy's `PolynomialLibrary.powers_`, and how SINDYc treats a control input: the
library is built on the state and the input together, so a fitted model can hold
`u`, `x u` and `u^2` terms as well as the usual ones.

One class holds the true model of a known system (`from_terms`, `from_galerkin`)
and a fitted SINDy model (`from_sindy`). Controllers built from either therefore
run the same code, and `coefficients_on` expresses one model in another's library
so their coefficients can be compared entry by entry. Jacobians are analytic, for
linearization (LQR) and gradient-based MPC.
"""

from __future__ import annotations

from itertools import combinations_with_replacement
from typing import Iterable, Sequence

import numpy as np


def monomial_powers(n_vars: int, degree: int, include_bias: bool = True) -> np.ndarray:
    """
    Exponents of all monomials up to `degree` in `n_vars` variables, shape
    (n_features, n_vars), in pysindy's `PolynomialLibrary` order: constant, then
    degree 1, 2, ..., each in `combinations_with_replacement` order.
    """
    rows = []
    for d in range(0 if include_bias else 1, degree + 1):
        for combo in combinations_with_replacement(range(n_vars), d):
            row = np.zeros(n_vars, dtype=int)
            for j in combo:
                row[j] += 1
            rows.append(row)
    return np.array(rows, dtype=int).reshape(-1, n_vars)


def feature_names(
    powers: np.ndarray, state_names: Sequence[str], input_names: Sequence[str] = ()
) -> list[str]:
    """Names of the monomials, spelled as pysindy spells them ("1", "x0", "x0^2", "x0 u0")."""
    names = list(state_names) + list(input_names)
    out = []
    for row in powers:
        parts = [n if p == 1 else f"{n}^{p}" for n, p in zip(names, row) if p > 0]
        out.append(" ".join(parts) if parts else "1")
    return out


class PolynomialModel:
    """
    x' = coefficients @ theta(x, u).

    Parameters
    ----------
    coefficients : np.ndarray
        Shape (n_x, n_features); row i is equation i.
    powers : np.ndarray
        Integer exponents, shape (n_features, n_x + n_u).
    n_x : int
        Number of states; the remaining columns of `powers` are inputs.
    """

    def __init__(self, coefficients: np.ndarray, powers: np.ndarray, n_x: int):
        self.coefficients = np.asarray(coefficients, dtype=float)
        self.powers = np.asarray(powers, dtype=int)
        self.n_x = int(n_x)
        self.n_u = self.powers.shape[1] - self.n_x
        if self.coefficients.shape != (self.n_x, self.powers.shape[0]):
            raise ValueError(
                f"coefficients has shape {self.coefficients.shape}, expected "
                f"({self.n_x}, {self.powers.shape[0]})"
            )
        if self.n_u < 0 or np.any(self.powers < 0):
            raise ValueError("powers must be non-negative with at least n_x columns")
        # theta_f as a product of degree-many factors gathered from (z, 1): row f lists
        # the variable of each factor, padded with the index of the trailing 1.
        n_z = self.powers.shape[1]
        degree = max(int(self.powers.sum(axis=1).max(initial=0)), 1)
        self._factors = np.full((self.powers.shape[0], degree), n_z)
        for f, row in enumerate(self.powers):
            v = np.repeat(np.arange(n_z), row)
            self._factors[f, : v.size] = v

    # ------------------------------------------------------------ evaluation

    def _z(self, x: np.ndarray, u: np.ndarray | None) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        if self.n_u == 0:
            return x
        u = np.asarray(u, dtype=float)
        u = np.broadcast_to(u, x.shape[:-1] + (self.n_u,))
        return np.concatenate([x, u], axis=-1)

    def features(self, x: np.ndarray, u: np.ndarray | None = None) -> np.ndarray:
        """theta(x, u); `x` (..., n_x) and `u` (..., n_u) give (..., n_features)."""
        z = self._z(x, u)
        z1 = np.concatenate([z, np.ones(z.shape[:-1] + (1,))], axis=-1)
        g = z1[..., self._factors]  # (..., n_features, degree)
        theta = g[..., 0]
        for d in range(1, g.shape[-1]):
            theta = theta * g[..., d]
        return theta

    def rhs(self, x: np.ndarray, u: np.ndarray | None = None) -> np.ndarray:
        """x' at `x` (..., n_x) and `u` (..., n_u)."""
        if np.ndim(x) == 1:
            # Single point, the hot path of a rollout: skip the broadcasting in features().
            z1 = np.empty(self.n_x + self.n_u + 1)
            z1[: self.n_x] = x
            z1[self.n_x : -1] = 0.0 if u is None else u
            z1[-1] = 1.0
            g = z1[self._factors]
            theta = g[:, 0]
            for d in range(1, g.shape[1]):
                theta = theta * g[:, d]
            return self.coefficients @ theta
        return self.features(x, u) @ self.coefficients.T

    def jacobians(
        self, x: np.ndarray, u: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        (d rhs / dx, d rhs / du), shapes (..., n_x, n_x) and (..., n_x, n_u), at
        points `x` (..., n_x) and `u` (..., n_u). Evaluating many points in one call
        is much cheaper than one at a time.
        """
        z = self._z(x, u)
        n_z = z.shape[-1]
        z1 = np.concatenate([z, np.ones(z.shape[:-1] + (1,))], axis=-1)
        g = z1[..., self._factors]  # (..., n_features, degree)
        # Product rule over the factors: factor d contributes the product of the
        # others to the derivative with respect to its own variable.
        n_f, degree = self._factors.shape
        rows = np.arange(n_f)
        dtheta = np.zeros(z.shape[:-1] + (n_f, n_z + 1))
        for d in range(degree):
            others = np.ones(g.shape[:-1])
            for e in range(degree):
                if e != d:
                    others = others * g[..., e]
            dtheta[..., rows, self._factors[:, d]] += others
        J = np.einsum("if,...fj->...ij", self.coefficients, dtheta[..., :n_z])
        return J[..., : self.n_x], J[..., self.n_x :]

    # ---------------------------------------------------------- construction

    @classmethod
    def from_sindy(cls, model) -> "PolynomialModel":
        """From a fitted `pysindy.SINDy` model with a `PolynomialLibrary` (state and input)."""
        import pysindy as ps

        lib = model.feature_library
        if not isinstance(lib, ps.PolynomialLibrary):
            raise TypeError(f"need a PolynomialLibrary, got {type(lib).__name__}")
        coefficients = model.coefficients()
        return cls(coefficients, lib.powers_, n_x=coefficients.shape[0])

    @classmethod
    def from_terms(
        cls, n_x: int, n_u: int, terms: Iterable[tuple[int, float, Sequence[int]]]
    ) -> "PolynomialModel":
        """
        From explicit terms `(equation i, coefficient, exponents over (x, u))`;
        repeated monomials in one equation add up.
        """
        terms = list(terms)
        keys = sorted({tuple(int(p) for p in e) for _, _, e in terms}, key=lambda k: (sum(k), k))
        if any(len(k) != n_x + n_u for k in keys):
            raise ValueError(f"every exponent tuple needs n_x + n_u = {n_x + n_u} entries")
        col = {k: c for c, k in enumerate(keys)}
        Xi = np.zeros((n_x, len(keys)))
        for i, c, e in terms:
            Xi[i, col[tuple(int(p) for p in e)]] += c
        return cls(Xi, np.array(keys, dtype=int).reshape(-1, n_x + n_u), n_x)

    @classmethod
    def from_galerkin(
        cls, c: np.ndarray, L: np.ndarray, Q: np.ndarray, B: np.ndarray | None = None
    ) -> "PolynomialModel":
        """
        From the Galerkin form a' = c + L a + Q(a, a) + B u, with
        Q(a, a)_i = sum_jk Q[i, j, k] a_j a_k, on the full degree-2 library.
        """
        n_x = L.shape[0]
        B = np.zeros((n_x, 0)) if B is None else np.asarray(B, dtype=float)
        n_z = n_x + B.shape[1]
        eye = np.eye(n_z, dtype=int)
        terms = []
        for i in range(n_x):
            terms.append((i, c[i], eye[0] * 0))
            terms += [(i, L[i, j], eye[j]) for j in range(n_x)]
            terms += [(i, B[i, j], eye[n_x + j]) for j in range(B.shape[1])]
            terms += [(i, Q[i, j, k], eye[j] + eye[k]) for j in range(n_x) for k in range(n_x)]
        model = cls.from_terms(n_x, B.shape[1], terms)
        return model.reorder(monomial_powers(n_z, 2))

    # -------------------------------------------------------------- comparison

    def coefficients_on(self, powers: np.ndarray) -> np.ndarray:
        """
        This model's coefficients in the column order of another library `powers`,
        shape (n_x, len(powers)). Library terms absent from the model get zero; a
        nonzero term missing from the library raises, since a coefficient error
        would then be silently wrong.
        """
        powers = np.asarray(powers, dtype=int)
        if powers.shape[1] != self.powers.shape[1]:
            raise ValueError(
                f"library has {powers.shape[1]} variables, model has {self.powers.shape[1]}"
            )
        col = {tuple(p): c for c, p in enumerate(powers)}
        Xi = np.zeros((self.n_x, powers.shape[0]))
        for f, p in enumerate(self.powers):
            nonzero = self.coefficients[:, f] != 0
            if not nonzero.any():
                continue
            if tuple(p) not in col:
                raise KeyError(f"term with exponents {tuple(p)} is not in the library")
            Xi[:, col[tuple(p)]] += self.coefficients[:, f]
        return Xi

    def reorder(self, powers: np.ndarray) -> "PolynomialModel":
        """The same model on the library `powers` (see `coefficients_on`)."""
        return PolynomialModel(self.coefficients_on(powers), powers, self.n_x)
