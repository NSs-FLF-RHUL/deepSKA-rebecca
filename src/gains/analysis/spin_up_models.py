"""Functions that can be fitted as potential spin up models."""

import numpy as np


def spin_up_exp(t: np.ndarray, tau_sf: float, delta_omega: float) -> np.ndarray:
    """Exponential spin-up for fitting."""
    return delta_omega * (1 - np.exp(-t / tau_sf))


def spin_up_exp_stretched(
    t: np.ndarray, tau_sf: float, beta: float, delta_omega: float
) -> np.ndarray:
    """Streched exponential spin-up for fitting."""
    return delta_omega * (1 - np.exp(-((t / tau_sf) ** beta)))
