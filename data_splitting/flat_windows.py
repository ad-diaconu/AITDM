"""One definition of a WISDM window without gravity ("flat"), shared by the audit (E15) and later tooling (B7).

A phone accelerometer at rest measures gravity, so the mean of a 10 s window has a norm near 9.8 m/s^2 for every
activity. In about a fifth of the WISDM windows it is close to 0 instead (some devices / app versions recorded
without gravity; docs/flat_windows.md). The rule uses the raw window in m/s^2, before any normalisation:

    flat  <=>  || mean over the window of (x, y, z) ||  <  FLAT_THRESHOLD

FLAT_THRESHOLD = 1 m/s^2 lies in the empty gap of the label-free histogram of that norm (E15), so the rule does
not depend on the exact value. numpy only, so experiments/ and fl_app/ can import it.
"""

from __future__ import annotations

import numpy as np

FLAT_THRESHOLD = 1.0  # m/s^2, frozen by the E15 audit (docs/flat_windows.md)


def gravity_norm(x: np.ndarray) -> np.ndarray:
    """Norm of the window-mean acceleration; x is (N, T, 3) or (T, 3), raw m/s^2."""
    x = np.asarray(x, dtype=np.float64)
    return np.linalg.norm(x.mean(axis=-2), axis=-1)


def flat_mask(x: np.ndarray, threshold: float = FLAT_THRESHOLD) -> np.ndarray:
    """True for windows without gravity; x is (N, T, 3) -> (N,) bool, or (T, 3) -> bool."""
    return gravity_norm(x) < threshold
