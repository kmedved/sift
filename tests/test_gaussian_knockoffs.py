"""Gaussian knockoff moments, covariance feasibility and sampling."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize_scalar

from sift.estimators.copula import weighted_corr_with_vector
from sift.estimators.knockoffs import (
    _diagonal_s_loss,
    _min_noise_eig,
    _mvr_me_coordinate_delta,
    _solve_mvr_me_s,
    fit_gaussian_knockoffs,
    knockoff_target_correlations,
    sample_gaussian_knockoffs,
)


def _ar1_cov(p: int, rho: float = 0.4) -> np.ndarray:
    idx = np.arange(p)
    return rho ** np.abs(idx[:, None] - idx[None, :])


def _noise_cov(model):
    D = np.diag(model.s)
    cf = cho_factor(model.Sigma_g, lower=True, check_finite=False)
    return 2.0 * D - D @ cho_solve(cf, D, check_finite=False)


@pytest.mark.slow
def test_sample_gaussian_knockoffs_matches_analytic_joint_covariance():
    rng = np.random.default_rng(0)
    Sigma = _ar1_cov(6, rho=0.35)
    model = fit_gaussian_knockoffs(Sigma, min_eig=0.001)
    Z = rng.multivariate_normal(np.zeros(Sigma.shape[0]), model.Sigma_g, size=25000)
    Zt = sample_gaussian_knockoffs(Z.astype(np.float32), model, rng)
    D = np.diag(model.s)
    G = np.block([[model.Sigma_g, model.Sigma_g - D], [model.Sigma_g - D, model.Sigma_g]])
    empirical = np.cov(np.column_stack([Z, Zt]).T, bias=True)
    np.testing.assert_allclose(empirical, G, atol=0.05)


def test_equi_s_uses_smallest_eigenvalue_with_slack():
    Sigma = np.array([[1.0, 0.2, 0.0], [0.2, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    model = fit_gaussian_knockoffs(Sigma, min_eig=0.001)
    expected = min(2.0 * 0.8, 1.0) * (1.0 - 1e-06)
    np.testing.assert_allclose(model.s, np.full(3, expected))


@pytest.mark.parametrize("s_method", ["mvr", "me"])
def test_mvr_and_me_s_methods_are_feasible_and_improve_their_objective(s_method):
    Sigma = _ar1_cov(8, rho=0.75)
    equi = fit_gaussian_knockoffs(Sigma, s_method="equi")
    model = fit_gaussian_knockoffs(Sigma, s_method=s_method)
    assert np.all(model.s > 0.0)
    assert _diagonal_s_loss(Sigma, model.s, objective=s_method) <= _diagonal_s_loss(
        Sigma, equi.s, objective=s_method
    )
    assert _min_noise_eig(Sigma, model.s) >= -1e-08
    min_noise_eig = float(np.linalg.eigvalsh(_noise_cov(model)).min())
    assert min_noise_eig >= -1e-08
    np.testing.assert_allclose(
        model.noise_chol @ model.noise_chol.T, _noise_cov(model), atol=1e-08
    )


@pytest.mark.parametrize("objective", ["mvr", "me"])
def test_mvr_me_sweep_matches_recomputing_the_inverse(objective):
    Sigma = _ar1_cov(48, rho=0.7)
    s_init = np.full(len(Sigma), 0.2)
    expected = s_init.copy()
    for j in range(len(expected)):
        Ainv = np.linalg.inv(2.0 * Sigma - np.diag(expected))
        expected[j] += _mvr_me_coordinate_delta(Ainv, expected, j, objective=objective)

    actual = _solve_mvr_me_s(Sigma, objective=objective, s_init=s_init, sweeps=1)
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-10)
    assert _min_noise_eig(Sigma, actual) > 0.0


@pytest.mark.parametrize(
    "objective,coord", [pytest.param("mvr", 1, id="1-mvr"), pytest.param("me", 1, id="1-me")]
)
def test_mvr_me_coordinate_delta_matches_bruteforce_coordinate_minimum(objective, coord):
    Sigma = _ar1_cov(6, rho=0.4)
    s = fit_gaussian_knockoffs(Sigma, s_method="equi").s.copy()
    A = 2.0 * Sigma - np.diag(s)
    cf = cho_factor(A, lower=True, check_finite=False)
    Ainv = cho_solve(cf, np.eye(Sigma.shape[0]), check_finite=False)
    c = float(Ainv[coord, coord])
    lower = 1e-08 - s[coord]
    upper = (1.0 - 1e-06) / c
    closed = _mvr_me_coordinate_delta(Ainv, s, coord, objective=objective)
    closed = min(max(closed, lower), upper)

    def loss_for_delta(delta):
        candidate = s.copy()
        candidate[coord] += delta
        return _diagonal_s_loss(Sigma, candidate, objective=objective)

    brute = minimize_scalar(
        loss_for_delta, bounds=(lower, upper), method="bounded", options={"xatol": 1e-12}
    )
    assert brute.success
    assert closed == pytest.approx(float(brute.x), abs=0.0001)


def test_shrinkage_triggers_warning_and_stores_sigma_g():
    Sigma = np.ones((4, 4), dtype=np.float64)
    with pytest.warns(UserWarning, match="approximate plug-in"):
        model = fit_gaussian_knockoffs(Sigma, min_eig=0.01)
    assert model.gamma > 0.0
    assert model.lambda_min < 1e-08
    assert np.linalg.eigvalsh(model.Sigma_g).min() == pytest.approx(0.01, abs=1e-08)


def test_sample_gaussian_knockoffs_is_deterministic_for_same_seed():
    rng = np.random.default_rng(4)
    Sigma = _ar1_cov(5, rho=0.2)
    model = fit_gaussian_knockoffs(Sigma)
    Z = rng.normal(size=(200, 5)).astype(np.float32)
    out1 = sample_gaussian_knockoffs(Z, model, np.random.default_rng(123))
    out2 = sample_gaussian_knockoffs(Z, model, np.random.default_rng(123))
    out3 = sample_gaussian_knockoffs(Z, model, np.random.default_rng(124))
    np.testing.assert_array_equal(out1, out2)
    assert not np.array_equal(out1, out3)


def test_knockoff_target_correlations_match_materialized_draw():
    # More rows than one sampling block, non-uniform weights, and a target equal
    # to a feature so that r exceeds the correlation clip.
    n, p = 9000, 6
    gen = np.random.default_rng(11)
    model = fit_gaussian_knockoffs(_ar1_cov(p))
    w = gen.uniform(0.1, 3.0, size=n)
    Z = gen.multivariate_normal(np.zeros(p), _ar1_cov(p), size=n)
    Z -= np.average(Z, axis=0, weights=w)
    Z = (Z / np.sqrt(np.average(Z**2, axis=0, weights=w))).astype(np.float32)
    zy = Z[:, 0].astype(np.float64)
    wy = w * zy
    rng, rng_moment = np.random.default_rng(5), np.random.default_rng(5)
    expected = weighted_corr_with_vector(sample_gaussian_knockoffs(Z, model, rng), zy, w)
    actual = knockoff_target_correlations(model, rng_moment, Z.T @ wy / w.sum(), wy, w.sum())
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1.2e-7)
    assert rng.bit_generator.state == rng_moment.bit_generator.state


@pytest.mark.parametrize(
    "bad_min_eig", [pytest.param(0.0, id="0.0"), pytest.param(1.0, id="1.0")]
)
def test_fit_gaussian_knockoffs_rejects_bad_min_eig(bad_min_eig):
    with pytest.raises(ValueError, match="min_eig"):
        fit_gaussian_knockoffs(np.eye(3), min_eig=bad_min_eig)


def test_fit_gaussian_knockoffs_rejects_unknown_s_method():
    with pytest.raises(ValueError, match="s_method"):
        fit_gaussian_knockoffs(np.eye(3), s_method="sdp")
