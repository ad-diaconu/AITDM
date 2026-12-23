"""data_splitting/flat_windows.py: the rule for windows without gravity."""

import numpy as np
from flat_windows import FLAT_THRESHOLD, flat_mask, gravity_norm


def test_gravity_on_any_axis_is_not_flat():
    rng = np.random.default_rng(0)
    windows = []
    for axis in range(3):
        w = rng.normal(0, 0.05, (200, 3))
        w[:, axis] += 9.81
        windows.append(w)
    tilted = rng.normal(0, 0.05, (200, 3)) + np.array([5.0, 5.0, 6.0])
    walking = rng.normal(0, 4.0, (200, 3)) + np.array([0.0, 9.81, 0.0])
    assert not flat_mask(np.stack(windows + [tilted, walking])).any()


def test_no_gravity_is_flat_even_with_motion():
    rng = np.random.default_rng(1)
    zero = np.zeros((200, 3))
    noise = rng.normal(0, 0.01, (200, 3))
    motion = np.sin(np.linspace(0, 40, 200))[:, None] * np.array([2.0, 1.5, 1.0])  # mean ~0
    assert flat_mask(np.stack([zero, noise, motion])).all()


def test_shapes_and_threshold():
    w = np.zeros((200, 3))
    w[:, 2] = FLAT_THRESHOLD - 1e-3
    assert flat_mask(w) and not flat_mask(w + 2e-3)
    assert gravity_norm(np.zeros((4, 200, 3))).shape == (4,)
    assert np.isclose(gravity_norm(np.full((200, 3), 2.0)), np.sqrt(12.0))
