import numpy as np

GRAVITY = 9.81
LONG_G_LIMIT = 6.0  # anything past this is a solver artefact, not real braking or traction


def segment_lengths(path: np.ndarray) -> np.ndarray:
    diffs = np.diff(path, axis=0, append=path[[0]])
    return np.linalg.norm(diffs, axis=1)


def cumulative_distance(path: np.ndarray) -> np.ndarray:
    ds = segment_lengths(path)
    return np.concatenate([[0.0], np.cumsum(ds)])


def lateral_g(v: np.ndarray, kappa: np.ndarray) -> np.ndarray:
    return v ** 2 * kappa / GRAVITY


def longitudinal_g(path: np.ndarray, v: np.ndarray) -> np.ndarray:
    ds     = np.maximum(segment_lengths(path), 1e-6)
    v_next = np.roll(v, -1)
    g      = (v_next ** 2 - v ** 2) / (2.0 * ds) / GRAVITY

    bad = np.abs(g) > LONG_G_LIMIT
    if bad.any():
        idx    = np.arange(len(g))
        g[bad] = np.interp(idx[bad], idx[~bad], g[~bad], period=len(g))
    return g


def smooth_circular(values: np.ndarray, window: int = 9) -> np.ndarray:
    if window <= 1 or len(values) < window:
        return values.copy()
    pad    = window // 2
    padded = np.concatenate([values[-pad:], values, values[:pad]])
    kernel = np.ones(window) / window
    return np.convolve(padded, kernel, mode="valid")


def lap_fraction_to_sector(fraction: float, boundaries: list) -> int:
    sector = 1
    for b in boundaries:
        if fraction >= b:
            sector += 1
    return sector