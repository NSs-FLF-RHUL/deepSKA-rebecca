from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

from gains.analysis.analyse_spin_up import fit_spin_up


@pytest.fixture
def t_span() -> np.ndarray:
    """Fixture for time series."""
    return np.linspace(0, 20, 500)


@pytest.fixture
def omega_data(t_span: np.ndarray) -> np.ndarray:
    """Fixture for noisy data to fit."""
    rng = np.random.default_rng()

    omega_exact = 2.0 * t_span + 5.0
    return omega_exact + rng.normal(loc=0, scale=0.2, size=500)


@pytest.fixture
def f() -> Callable:
    """Fixture for linear function to fit."""

    def _make_linear(t: np.ndarray, *, m: float, c: float) -> np.ndarray:
        return m * t + c

    return _make_linear


@pytest.mark.parametrize(
    ("given_args", "fit_args", "expected_params"),
    [
        pytest.param({"c": 5}, ["m"], [2.0], id="Given y intercept"),
        pytest.param({"m": 2.0}, ["c"], [5.0], id="Given gradient"),
        pytest.param({}, ["m", "c"], [2.0, 5.0], id="Both parameters fitted"),
    ],
)
def test_fitting(
    t_span: np.ndarray,
    f: Callable,
    omega_data: np.ndarray,
    given_args: dict[str, Any],
    fit_args: list[str],
    expected_params: list[float],
) -> None:
    """Test fitting works correctly."""
    popt, pcov = fit_spin_up(f, given_args, fit_args, t_span, omega_data)
    serrs = np.sqrt(np.diag(pcov))
    for i, param in enumerate(popt):
        assert param == pytest.approx(expected_params[i], abs=5 * serrs[i])
