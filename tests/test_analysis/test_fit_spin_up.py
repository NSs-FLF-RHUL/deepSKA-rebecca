import pytest
import numpy as np

from gains.analysis.analyse_spin_up import fit_spin_up
import matplotlib.pyplot as plt

@pytest.fixture
def t_span(): 
    return np.linspace(0, 20, 500)

@pytest.fixture
def omega_data(t_span):
    rng = np.random.default_rng()

    omega_exact = 2.0*t_span + 5.0
    return omega_exact + rng.normal(loc=0, scale = 0.2, size=500)

@pytest.fixture
def f():
    def _make_linear(t, *, m, c):
        return m*t + c
    return _make_linear



@pytest.mark.parametrize(
        ("given_args", "fit_args", "expected_params"),
        [
            pytest.param(
                {"c": 5},
                ["m"],
                [2.0],
                id="Given y intercept"
            ),
            pytest.param(
                {"m": 2.0},
                ["c"],
                [5.0],
                id="Given gradient"
            ),
            pytest.param(
                {},
                ["m", "c"],
                [2.0, 5.0],
                id="Both parameters fitted"
            )
        ]
)
def test_fitting(t_span, f, omega_data, given_args, fit_args, expected_params):
    popt, pcov = fit_spin_up(f, given_args, fit_args, t_span, omega_data)
    serrs = np.sqrt(np.diag(pcov))
    for i, param in enumerate(popt):
        assert param == pytest.approx(expected_params[i], abs=5 * serrs[i])
