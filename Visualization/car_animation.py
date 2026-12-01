import math

import numpy as np
import pygame

from Track.curvature import compute_curvature
from Utilities.math_helpers import (
    cumulative_distance, lateral_g, longitudinal_g, smooth_circular,
)


CAR_LENGTH_PX = 14   # smallest the car is drawn, so it stays visible at full-track zoom
CAR_WIDTH_PX  = 6
CAR_LENGTH_M  = 5.5  # real size, used once zooming makes it bigger than the minimum
CAR_WIDTH_M   = 2.0
CAR_COLOR     = (255, 255, 255)
CAR_OUTLINE   = (20, 20, 20)

SPEED_STEPS       = [0.25, 0.5, 1.0, 2.0, 4.0]
DEFAULT_SPEED_IDX = 2  # 1x
STEP_SECONDS      = 0.1


class CarAnimation:
    def __init__(self, path: np.ndarray, v: np.ndarray, kappa: np.ndarray = None):
        self.set_lap(path, v, kappa)

        self.playing   = True
        self.speed_idx = DEFAULT_SPEED_IDX
        self.clock     = 0.0

    def set_lap(self, path: np.ndarray, v: np.ndarray, kappa: np.ndarray = None) -> None:
        if len(path) != len(v):
            raise ValueError(
                f"path and v must have the same length. "
                f"Got path={len(path)}, v={len(v)}"
            )

        old_fraction = 0.0
        if hasattr(self, "lap_time") and self.lap_time > 0:
            old_fraction = self.clock / self.lap_time

        v = np.asarray(v, dtype=float)
        if kappa is None:
            kappa = compute_curvature(path)

        # Close the loop so the last segment runs back to the first point
        self._path = np.vstack([path, path[0]])
        self._v    = np.append(v, v[0])

        diffs = np.diff(self._path, axis=0)
        ds    = np.linalg.norm(diffs, axis=1)

        v_next = np.roll(v, -1)
        v_avg  = np.maximum((v + v_next) / 2.0, 0.1)  # same guard as lap_time.py
        seg_dt = ds / v_avg

        # _times[i] = time at which the car reaches point i, _times[-1] = lap time
        self._times    = np.concatenate([[0.0], np.cumsum(seg_dt)])
        self._headings = np.arctan2(diffs[:, 1], diffs[:, 0])
        self.lap_time  = float(self._times[-1])

        lat_g  = smooth_circular(lateral_g(v, kappa))
        long_g = smooth_circular(longitudinal_g(path, v))
        self._lat_g  = np.append(lat_g, lat_g[0])
        self._long_g = np.append(long_g, long_g[0])

        self._dist          = cumulative_distance(path)
        self.total_distance = float(self._dist[-1])

        self.clock = old_fraction * self.lap_time

    @property
    def multiplier(self) -> float:
        return SPEED_STEPS[self.speed_idx]

    def update(self, dt: float) -> None:
        """Advance the lap clock. Call once per frame with delta time in seconds."""
        if not self.playing:
            return
        self.clock = (self.clock + dt * self.multiplier) % self.lap_time

    def toggle_play(self) -> None:
        self.playing = not self.playing

    def restart(self) -> None:
        self.clock = 0.0

    def step(self, direction: int = 1) -> None:
        self.clock = (self.clock + direction * STEP_SECONDS) % self.lap_time

    def faster(self) -> None:
        self.speed_idx = min(self.speed_idx + 1, len(SPEED_STEPS) - 1)

    def slower(self) -> None:
        self.speed_idx = max(self.speed_idx - 1, 0)

    def handle_key(self, key: int) -> None:
        if key == pygame.K_SPACE:
            self.toggle_play()
        elif key == pygame.K_r:
            self.restart()
        elif key == pygame.K_UP:
            self.faster()
        elif key == pygame.K_DOWN:
            self.slower()
        elif key == pygame.K_RIGHT:
            self.step(1)
        elif key == pygame.K_LEFT:
            self.step(-1)

    def _locate(self, t: float) -> tuple:
        """Return (segment index, fraction along that segment) for lap time t."""
        t = t % self.lap_time

        i = int(np.searchsorted(self._times, t, side="right")) - 1
        i = max(0, min(i, len(self._headings) - 1))

        seg_len = self._times[i + 1] - self._times[i]
        frac    = (t - self._times[i]) / seg_len if seg_len > 1e-12 else 0.0
        return i, frac

    def _interp(self, values: np.ndarray, t: float) -> float:
        i, frac = self._locate(t)
        return float(values[i] + (values[i + 1] - values[i]) * frac)

    def state_at(self, t: float) -> tuple:
        i, frac = self._locate(t)

        p0  = self._path[i]
        p1  = self._path[i + 1]
        pos = p0 + (p1 - p0) * frac

        return float(pos[0]), float(pos[1]), float(self._headings[i])

    def speed_at(self, t: float) -> float:
        """Speed in m/s at lap time t (from the solver's profile)."""
        return self._interp(self._v, t)

    def distance_at(self, t: float) -> float:
        """Distance in metres covered from the start line at lap time t."""
        return self._interp(self._dist, t)

    def lateral_g_at(self, t: float) -> float:
        return self._interp(self._lat_g, t)

    def longitudinal_g_at(self, t: float) -> float:
        return self._interp(self._long_g, t)

    def current_index(self) -> int:
        """Index of the path point the car has most recently passed."""
        i = int(np.searchsorted(self._times, self.clock, side="right")) - 1
        return max(0, min(i, len(self._headings) - 1))

    def draw(self, screen: pygame.Surface, renderer) -> None:
        """Draw the car. Call every frame."""
        x, y, heading = self.state_at(self.clock)
        cx, cy = renderer.world_to_screen((x, y))
        heading = renderer.heading_to_screen(heading)

        cos_h = math.cos(heading)
        sin_h = math.sin(heading)

        half_l = max(CAR_LENGTH_PX, CAR_LENGTH_M * renderer.scale) / 2.0
        half_w = max(CAR_WIDTH_PX,  CAR_WIDTH_M  * renderer.scale) / 2.0

        # Rectangle corners in the car's own frame (x forward, y sideways), rotated by the heading and moved to the screen position.
        corners = []
        for fx, fy in [(half_l, -half_w), (half_l, half_w), (-half_l, half_w), (-half_l, -half_w)]:
            sx = cx + fx * cos_h - fy * sin_h
            sy = cy + fx * sin_h + fy * cos_h
            corners.append((sx, sy))

        pygame.draw.polygon(screen, CAR_COLOR, corners)
        pygame.draw.polygon(screen, CAR_OUTLINE, corners, 1)