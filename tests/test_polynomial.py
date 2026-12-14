import numpy as np
import pysindy as ps
import pytest

from romctl.polynomial import PolynomialModel, feature_names, monomial_powers


def _random_model(rng, n_x=3, n_u=2, degree=3):
    powers = monomial_powers(n_x + n_u, degree)
    return PolynomialModel(rng.standard_normal((n_x, len(powers))), powers, n_x)


def test_monomial_powers_match_pysindy_layout():
    rng = np.random.default_rng(0)
    x, u = rng.standard_normal((50, 2)), rng.standard_normal((50, 1))
    model = ps.SINDy(feature_library=ps.PolynomialLibrary(degree=3)).fit(
        x, t=0.1, u=u, x_dot=rng.standard_normal((50, 2))
    )
    np.testing.assert_array_equal(model.feature_library.powers_, monomial_powers(3, 3))
    assert feature_names(monomial_powers(3, 3), ["x0", "x1"], ["u0"]) == model.get_feature_names()


def test_from_sindy_matches_predict():
    rng = np.random.default_rng(1)
    x, u = rng.standard_normal((200, 2)), rng.standard_normal((200, 1))
    x_dot = np.stack([x[:, 1] + 0.3 * u[:, 0] * x[:, 0], -(x[:, 0] ** 3) + u[:, 0] ** 2], axis=1)
    sindy = ps.SINDy(
        feature_library=ps.PolynomialLibrary(degree=3), optimizer=ps.STLSQ(threshold=0.01)
    ).fit(x, t=0.1, u=u, x_dot=x_dot)
    model = PolynomialModel.from_sindy(sindy)
    np.testing.assert_allclose(model.rhs(x, u), sindy.predict(x, u=u), atol=1e-12)


def test_jacobians_match_finite_differences():
    rng = np.random.default_rng(2)
    model = _random_model(rng)
    x, u = rng.standard_normal(3), rng.standard_normal(2)
    A, B = model.jacobians(x, u)
    h = 1e-6
    A_fd = np.stack(
        [(model.rhs(x + h * e, u) - model.rhs(x - h * e, u)) / (2 * h) for e in np.eye(3)], 1
    )
    B_fd = np.stack(
        [(model.rhs(x, u + h * e) - model.rhs(x, u - h * e)) / (2 * h) for e in np.eye(2)], 1
    )
    np.testing.assert_allclose(A, A_fd, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(B, B_fd, rtol=1e-6, atol=1e-6)


def test_coefficients_on_reorders_and_rejects_missing_terms():
    rng = np.random.default_rng(3)
    model = _random_model(rng, n_x=2, n_u=1, degree=2)
    perm = rng.permutation(len(model.powers))
    other = model.reorder(model.powers[perm])
    x, u = rng.standard_normal((5, 2)), rng.standard_normal((5, 1))
    np.testing.assert_allclose(other.rhs(x, u), model.rhs(x, u))
    with pytest.raises(KeyError):
        model.coefficients_on(model.powers[1:])  # drops the constant term


def test_from_galerkin():
    rng = np.random.default_rng(4)
    c, L, B = rng.standard_normal(3), rng.standard_normal((3, 3)), rng.standard_normal((3, 1))
    Q = rng.standard_normal((3, 3, 3))
    Q = 0.5 * (Q + Q.transpose(0, 2, 1))
    model = PolynomialModel.from_galerkin(c, L, Q, B)
    a, u = rng.standard_normal(3), rng.standard_normal(1)
    expected = c + L @ a + np.einsum("ijk,j,k->i", Q, a, a) + B @ u
    np.testing.assert_allclose(model.rhs(a, u), expected)
