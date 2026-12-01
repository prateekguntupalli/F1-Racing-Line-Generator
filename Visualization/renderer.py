import numpy as np
import pygame

from Visualization.speedcolormap import colors_for_speeds


TRACK_SURFACE_COLOR = (70, 70, 78)
TRACK_EDGE_COLOR    = (230, 230, 230)
RUNOFF_COLOR        = (35, 35, 40)
GRIP_TINT_COLOR     = (60, 120, 255)
GRIP_TINT_STRENGTH  = 0.5

EDGE_LINE_WIDTH          = 2
RACING_LINE_HALF_WIDTH_M = 0.5   # drawn half width of the speed-coloured line
GRIP_ZONE_HALF_WIDTH_M   = 1.25  # same as RACING_LINE_HALF_WIDTH in grip_zones.py
GRIP_TINT_MIN_WIDTH_PX   = 8     # the tint never gets thinner than this, so it still shows when zoomed out

START_LINE_COLOR  = (255, 255, 255)
START_LINE_WIDTH  = 4
SECTOR_LINE_COLOR = (255, 210, 60)
SECTOR_LINE_WIDTH = 2
MARKER_OVERHANG   = 1.0  # how far a marker line sticks out past each track edge (fraction of track width)

ARROW_COLOR       = (255, 255, 255)
ARROW_DISTANCE_PX = 22   # how far ahead of the start line the arrow sits
ARROW_SIZE_PX     = 8
ARROW_LOOKAHEAD   = 30   # path points ahead used to work out the direction of travel

SCREEN_MARGIN_PX = 80    # empty space kept around the track when auto-scaling

ZOOM_STEPS       = [1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0]
FOLLOW_ZOOM_IDX  = 3     # zoom used when follow is switched on from the full view
FOLLOW_SMOOTHING = 10.0  # higher = camera sticks closer to the car

BUFFER_SCALE   = 2  # when zoomed, the cached picture is this many times the screen size
CULL_MARGIN_PX = 60 # segments this far outside the picture are still drawn
REBUILD_PAD_PX = 40 # redraw the picture when the view gets this close to its edge


def _blend(a: tuple, b: tuple, t: float) -> tuple:
    return tuple(int(a[k] * (1 - t) + b[k] * t) for k in range(3))


class TrackRenderer:
    def __init__(self, screen_width: int, screen_height: int):
        self.screen_width  = screen_width
        self.screen_height = screen_height

        self.base_scale = 1.0
        self.zoom_index = 0
        self.center     = np.zeros(2)
        self.fit_center = np.zeros(2)
        self.following  = False

        self._left = self._right = None
        self._left_run = self._right_run = None
        self._path = None
        self._colors = None
        self._markers_on = False
        self._sector_fractions = None
        self._show_grip = False

        self._buffer = None
        self._buffer_center = None
        self._dirty = True

    @property
    def zoom(self) -> float:
        return ZOOM_STEPS[self.zoom_index]

    @property
    def scale(self) -> float:
        return self.base_scale * self.zoom

    def fit(
        self,
        left_edge: np.ndarray,
        right_edge: np.ndarray,
        left_runoff: np.ndarray = None,
        right_runoff: np.ndarray = None,
    ) -> None:
        all_points = np.vstack([left_edge, right_edge])
        if left_runoff is not None and right_runoff is not None:
            all_points = np.vstack([all_points, left_runoff, right_runoff])

        mins = all_points.min(axis=0)
        maxs = all_points.max(axis=0)

        track_width_m  = maxs[0] - mins[0]
        track_height_m = maxs[1] - mins[1]

        available_w = self.screen_width  - 2 * SCREEN_MARGIN_PX
        available_h = self.screen_height - 2 * SCREEN_MARGIN_PX

        scale_x = available_w / track_width_m  if track_width_m  > 1e-6 else 1.0
        scale_y = available_h / track_height_m if track_height_m > 1e-6 else 1.0

        self.base_scale = min(scale_x, scale_y)
        self.fit_center = (mins + maxs) / 2.0
        self.center     = self.fit_center.copy()
        self.zoom_index = 0
        self.following  = False

        self._left, self._right = left_edge, right_edge
        self._left_run, self._right_run = left_runoff, right_runoff

        # Anything drawn for the old track is gone
        self._path = None
        self._colors = None
        self._markers_on = False
        self._sector_fractions = None
        self._dirty = True

    def set_racing_line(self, path: np.ndarray, v: np.ndarray) -> None:
        self._path   = path
        self._colors = colors_for_speeds(v)
        self._dirty  = True

    def set_markers(self, left_edge: np.ndarray, right_edge: np.ndarray, sector_fractions=None) -> None:
        self._left, self._right = left_edge, right_edge
        self._sector_fractions  = sector_fractions
        self._markers_on = True
        self._dirty = True

    def set_grip_overlay(self, enabled: bool) -> None:
        self._show_grip = enabled
        self._dirty = True

    def zoom_in(self) -> None:
        self._set_zoom(self.zoom_index + 1)

    def zoom_out(self) -> None:
        self._set_zoom(self.zoom_index - 1)

    def reset_view(self) -> None:
        self._set_zoom(0)

    def _set_zoom(self, index: int) -> None:
        index = max(0, min(index, len(ZOOM_STEPS) - 1))
        if index == self.zoom_index:
            return
        self.zoom_index = index
        if index == 0:
            self.center    = self.fit_center.copy()
            self.following = False
        self._dirty = True

    def toggle_follow(self) -> None:
        self.following = not self.following
        if self.following and self.zoom_index == 0:
            self._set_zoom(FOLLOW_ZOOM_IDX)

    def follow_point(self, point, dt: float) -> None:
        """Move the view towards a world point. Call every frame while following."""
        if not self.following:
            return
        target = np.asarray(point, dtype=float)
        alpha  = 1.0 - np.exp(-FOLLOW_SMOOTHING * dt)
        self.center = self.center + (target - self.center) * alpha

    def pan(self, dx_px: float, dy_px: float) -> None:
        """Drag the view by a number of screen pixels (only when zoomed in and not following)."""
        if self.zoom_index == 0 or self.following:
            return
        self.center = self.center + np.array([-dx_px, dy_px]) / self.scale

    def world_to_screen(self, point) -> tuple:
        """Convert a single (x, y) point in metres to screen pixel coordinates."""
        x, y = point
        s = self.scale
        return (
            (x - self.center[0]) * s + self.screen_width  / 2.0,
            -(y - self.center[1]) * s + self.screen_height / 2.0,
        )

    @staticmethod
    def heading_to_screen(heading: float) -> float:
        # World Y points up, screen Y points down
        return -heading

    def draw(self, screen: pygame.Surface) -> None:
        """Blit the cached picture of the track. Call every frame."""
        if self._left is None:
            return

        self._ensure_buffer()

        s = self.scale
        bw, bh = self._buffer.get_size()
        ox = (self._buffer_center[0] - self.center[0]) * s + (self.screen_width  - bw) / 2.0
        oy = (self.center[1] - self._buffer_center[1]) * s + (self.screen_height - bh) / 2.0

        previous = screen.get_clip()
        screen.set_clip(pygame.Rect(0, 0, self.screen_width, self.screen_height))
        screen.blit(self._buffer, (round(ox), round(oy)))
        screen.set_clip(previous)

    def _ensure_buffer(self) -> None:
        if self._dirty or self._buffer is None:
            self._render_buffer()
            return

        if self.zoom_index == 0:
            return

        s = self.scale
        bw, bh = self._buffer.get_size()
        moved_x = abs(self._buffer_center[0] - self.center[0]) * s
        moved_y = abs(self._buffer_center[1] - self.center[1]) * s
        if moved_x > (bw - self.screen_width) / 2.0 - REBUILD_PAD_PX or \
           moved_y > (bh - self.screen_height) / 2.0 - REBUILD_PAD_PX:
            self._render_buffer()

    def _render_buffer(self) -> None:
        zoomed = self.zoom_index > 0
        bw = self.screen_width  * (BUFFER_SCALE if zoomed else 1)
        bh = self.screen_height * (BUFFER_SCALE if zoomed else 1)

        buf = pygame.Surface((bw, bh), pygame.SRCALPHA)
        self._buffer        = buf
        self._buffer_center = self.center.copy()
        self._dirty         = False

        s = self.scale
        cx, cy = self._buffer_center

        def px(points: np.ndarray) -> np.ndarray:
            out = np.empty((len(points), 2))
            out[:, 0] =  (points[:, 0] - cx) * s + bw / 2.0
            out[:, 1] = -(points[:, 1] - cy) * s + bh / 2.0
            return out

        def visible(*arrays) -> np.ndarray:
            mask = np.zeros(len(arrays[0]), dtype=bool)
            for a in arrays:
                mask |= (a[:, 0] > -CULL_MARGIN_PX) & (a[:, 0] < bw + CULL_MARGIN_PX) & \
                        (a[:, 1] > -CULL_MARGIN_PX) & (a[:, 1] < bh + CULL_MARGIN_PX)
            return mask

        def segments(mask: np.ndarray) -> np.ndarray:
            # segment i joins point i and point i + 1
            return np.nonzero(mask | np.roll(mask, -1))[0]

        left, right = px(self._left), px(self._right)
        n = len(left)
        has_runoff = self._left_run is not None and self._right_run is not None

        if has_runoff:
            left_run, right_run = px(self._left_run), px(self._right_run)
            seg = segments(visible(left, right, left_run, right_run))
            LR, RR = left_run.tolist(), right_run.tolist()
            for i in seg:
                j = (i + 1) % n
                pygame.draw.polygon(buf, RUNOFF_COLOR, [LR[i], LR[j], RR[j], RR[i]])
        else:
            seg = segments(visible(left, right))

        L, R = left.tolist(), right.tolist()
        for i in seg:
            j = (i + 1) % n
            pygame.draw.polygon(buf, TRACK_SURFACE_COLOR, [L[i], L[j], R[j], R[i]])

        if self._path is not None:
            path_px  = px(self._path)
            pseg     = segments(visible(path_px))
            P        = path_px.tolist()
            m        = len(P)

            if self._show_grip:
                tint  = _blend(TRACK_SURFACE_COLOR, GRIP_TINT_COLOR, GRIP_TINT_STRENGTH)
                track_px = np.linalg.norm(left[0] - right[0])
                width    = max(GRIP_TINT_MIN_WIDTH_PX, round(2 * GRIP_ZONE_HALF_WIDTH_M * s))
                width    = max(2, min(width, round(track_px * 0.8)))  # never wider than the track
                for i in pseg:
                    pygame.draw.line(buf, tint, P[i], P[(i + 1) % m], width)
                    if width >= 4:
                        pygame.draw.circle(buf, tint, P[i], width // 2)

        for i in seg:
            j = (i + 1) % n
            pygame.draw.line(buf, TRACK_EDGE_COLOR, L[i], L[j], EDGE_LINE_WIDTH)
            pygame.draw.line(buf, TRACK_EDGE_COLOR, R[i], R[j], EDGE_LINE_WIDTH)

        if self._path is not None:
            width = max(2, round(2 * RACING_LINE_HALF_WIDTH_M * s))
            for i in pseg:
                color = self._colors[i]
                pygame.draw.line(buf, color, P[i], P[(i + 1) % m], width)
                if width >= 4:
                    pygame.draw.circle(buf, color, P[i], width // 2)

        if self._markers_on:
            self._draw_markers(buf, left, right)

    def _draw_markers(self, buf: pygame.Surface, left: np.ndarray, right: np.ndarray) -> None:
        n = len(left)

        # Sector lines go first so the start line draws on top of them
        for fraction in (self._sector_fractions or []):
            index = int(round(fraction * n)) % n
            self._draw_cross_line(buf, left[index], right[index], SECTOR_LINE_COLOR, SECTOR_LINE_WIDTH)

        self._draw_cross_line(buf, left[0], right[0], START_LINE_COLOR, START_LINE_WIDTH)

        # Direction arrow: the track centre a few points ahead minus the centre at the start gives the way the car drives
        ahead        = min(ARROW_LOOKAHEAD, n - 1)
        centre_start = (left[0]     + right[0])     / 2.0
        centre_ahead = (left[ahead] + right[ahead]) / 2.0

        direction = centre_ahead - centre_start
        length = np.linalg.norm(direction)
        if length < 1e-9:
            return
        direction = direction / length
        sideways  = np.array([-direction[1], direction[0]])

        tip  = centre_start + direction * (ARROW_DISTANCE_PX + ARROW_SIZE_PX)
        base = centre_start + direction * ARROW_DISTANCE_PX
        points = [
            tuple(tip),
            tuple(base + sideways * ARROW_SIZE_PX * 0.8),
            tuple(base - sideways * ARROW_SIZE_PX * 0.8),
        ]
        pygame.draw.polygon(buf, ARROW_COLOR, points)

    @staticmethod
    def _draw_cross_line(buf, left_px, right_px, color, width) -> None:
        """Draw a line across the track, sticking out a little past both edges."""
        extra = (right_px - left_px) * MARKER_OVERHANG
        a = tuple(left_px - extra)
        b = tuple(right_px + extra)
        pygame.draw.line(buf, color, a, b, width)