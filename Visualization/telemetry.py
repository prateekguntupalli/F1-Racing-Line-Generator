import math

import numpy as np
import pygame

from Solver.lap_time import format_lap_time
from Utilities import config
from Visualization.speedcolormap import colors_for_speeds
from Weather.conditions import DISPLAY_LABELS


PANEL_COLOR = (24, 24, 30)
BORDER_COLOR = (55, 55, 66)
TEXT_COLOR = (235, 235, 240)
MUTED_COLOR = (130, 130, 145)
GRID_COLOR = (48, 48, 58)
CURSOR_COLOR = (255, 255, 255)
COLD_COLOR = (90, 160, 255)
HOT_COLOR = (255, 110, 90)
ACCEL_COLOR = (110, 220, 130)
BRAKE_COLOR = (255, 110, 90)

PADDING = 20
CELL_H = 46
GRID_Y = 200
TRACE_LABEL_Y = 440
TRACE_Y = 456
TRACE_HEIGHT = 130
AXIS_LABEL_W = 38 # space left of the trace for the km/h labels
TOP_PAD = 10 # space above the trace so the top km/h label isn't clipped
TIME_LABEL_H = 20 # space under the trace for the start/end time labels
GRID_STEP_KMH = 100
KMH_ROUND_UP = 50 # the trace's top edge is the lap's max speed rounded up to this
MIN_PROJECTION_FRACTION = 0.02 # no projected lap time until this much of the lap is done


class TelemetryPanel:
    def __init__(self, rect, car_anim, condition="dry", lap_type="flying", sector_fractions=None):
        self.rect = pygame.Rect(rect)
        self.car  = car_anim

        self.condition = condition
        self.lap_type  = lap_type
        self.sectors   = list(sector_fractions or [])

        self._fonts = {}
        self._trace_layer = None
        self._plot = None # (x, y, w, h) of the plot area inside the trace layer
        self._v_top_kmh = 0.0
        self._tyre_times = None
        self._tyre_temps = None

        self.rebuild()

    def set_context(self, condition, lap_type, sector_fractions=None) -> None:
        self.condition = condition
        self.lap_type  = lap_type
        self.sectors   = list(sector_fractions or [])
        self.rebuild()

    def _font(self, size: int) -> pygame.font.Font:
        if size not in self._fonts:
            self._fonts[size] = pygame.font.Font(None, size)
        return self._fonts[size]

    def _text(self, screen, text, size, color, x, y) -> None:
        screen.blit(self._font(size).render(text, True, color), (x, y))

    @property
    def _trace_origin(self) -> tuple:
        """Top-left of the trace layer on screen."""
        return self.rect.x + PADDING, self.rect.y + TRACE_Y

    def _estimate_tyre_temps(self) -> None:
        """Rough tyre temperature over the lap: heats with g load, cools toward ambient."""
        car, cfg = self.car, config
        lap      = car.lap_time
        times    = np.linspace(0.0, lap, cfg.TYRE_SAMPLES, endpoint=False)
        dt       = lap / cfg.TYRE_SAMPLES

        g2 = np.array([car.lateral_g_at(t) ** 2 + car.longitudinal_g_at(t) ** 2 for t in times])

        ambient = cfg.TYRE_AMBIENT_C.get(self.condition, 28.0)
        target  = cfg.TYRE_TARGET_MEAN_C.get(self.condition, 95.0)
        heat    = (target - ambient) * cfg.TYRE_COOL_PER_S / max(g2.mean(), 1e-6)
        temp    = ambient if self.lap_type == "standing_start" else target

        temps = np.zeros(len(times))
        for i in range(len(times)):
            temps[i] = temp
            temp += (heat * g2[i] - cfg.TYRE_COOL_PER_S * (temp - ambient)) * dt
            temp  = min(temp, target + cfg.TYRE_MAX_OVER_TARGET_C)

        self._tyre_times = times
        self._tyre_temps = temps

    def _tyre_temp_at(self, t: float) -> float:
        return float(np.interp(t, self._tyre_times, self._tyre_temps, period=self.car.lap_time))

    def _sector_at(self, fraction: float) -> str:
        if not self.sectors:
            return "--"
        sector = 1 + sum(fraction >= b for b in self.sectors)
        return f"S{sector}"

    def rebuild(self) -> None:
        """Redraw the cached speed trace and tyre estimate from the car's current lap."""
        self._estimate_tyre_temps()

        width = self.rect.width - 2 * PADDING
        height = TOP_PAD + TRACE_HEIGHT + TIME_LABEL_H
        layer = pygame.Surface((width, height), pygame.SRCALPHA)

        plot_x, plot_y = AXIS_LABEL_W, TOP_PAD
        plot_w, plot_h = width - AXIS_LABEL_W, TRACE_HEIGHT
        self._plot = (plot_x, plot_y, plot_w, plot_h)

        # One speed sample per pixel column, spread evenly over lap time
        lap_time = self.car.lap_time
        times = np.linspace(0.0, lap_time, plot_w, endpoint=False)
        speeds = np.array([self.car.speed_at(t) for t in times])  # m/s
        speeds_kmh = speeds * 3.6

        top = math.ceil(speeds_kmh.max() / KMH_ROUND_UP) * KMH_ROUND_UP
        self._v_top_kmh = float(max(top, KMH_ROUND_UP))

        def y_of(kmh: float) -> float:
            return plot_y + plot_h - (kmh / self._v_top_kmh) * plot_h

        # Grid lines and km/h labels
        label_font = self._font(18)
        kmh = 0
        while kmh <= self._v_top_kmh:
            y = y_of(kmh)
            pygame.draw.line(layer, GRID_COLOR, (plot_x, y), (plot_x + plot_w, y), 1)
            label = label_font.render(str(kmh), True, MUTED_COLOR)
            layer.blit(label, (AXIS_LABEL_W - 6 - label.get_width(), y - label.get_height() / 2))
            kmh += GRID_STEP_KMH

        # Sector boundaries on the trace (by distance, so look them up through the car)
        for b in self.sectors:
            t_b = self._time_at_fraction(b)
            x_b = plot_x + t_b / lap_time * plot_w
            pygame.draw.line(layer, MUTED_COLOR, (x_b, plot_y), (x_b, plot_y + plot_h), 1)

        # The trace, coloured with the same map as the racing line on the track
        colors = colors_for_speeds(speeds)
        points = [(plot_x + i, y_of(s)) for i, s in enumerate(speeds_kmh)]
        for i in range(len(points) - 1):
            pygame.draw.line(layer, colors[i], points[i], points[i + 1], 2)

        # Start and end times under the trace
        start = label_font.render(format_lap_time(0.0), True, MUTED_COLOR)
        end = label_font.render(format_lap_time(lap_time), True, MUTED_COLOR)
        layer.blit(start, (plot_x, plot_y + plot_h + 4))
        layer.blit(end,   (plot_x + plot_w - end.get_width(), plot_y + plot_h + 4))

        self._trace_layer = layer

    def _time_at_fraction(self, fraction: float) -> float:
        """Lap time at which the car has covered this fraction of the lap distance."""
        target = fraction * self.car.total_distance
        return float(np.interp(target, self.car._dist, self.car._times))

    def _cell(self, screen, col, row, label, value, color=TEXT_COLOR) -> None:
        half = (self.rect.width - 2 * PADDING) // 2
        x = self.rect.x + PADDING + col * half
        y = self.rect.y + GRID_Y + row * CELL_H
        self._text(screen, label, 18, MUTED_COLOR, x, y)
        self._text(screen, value, 30, color, x, y + 16)

    def draw(self, screen: pygame.Surface) -> None:
        """Draw the whole panel. Call every frame, after the track and car."""
        car = self.car
        t   = car.clock
        x   = self.rect.x + PADDING
        y   = self.rect.y

        pygame.draw.rect(screen, PANEL_COLOR, self.rect)
        pygame.draw.line(screen, BORDER_COLOR, self.rect.topleft, self.rect.bottomleft, 1)

        state = "playing" if car.playing else "paused"
        self._text(screen, "TELEMETRY", 22, MUTED_COLOR, x, y + PADDING)
        tag = self._font(22).render(f"{car.multiplier:g}x  {state}", True, TEXT_COLOR)
        screen.blit(tag, (self.rect.right - PADDING - tag.get_width(), y + PADDING))

        # Speed
        speed_kmh = car.speed_at(t) * 3.6
        self._text(screen, f"{speed_kmh:.0f}", 100, TEXT_COLOR, x, y + 48)
        self._text(screen, "km/h", 30, MUTED_COLOR, x + 160, y + 96)

        # Lap clock and projection
        dist     = car.distance_at(t)
        fraction = dist / car.total_distance
        if fraction >= MIN_PROJECTION_FRACTION:
            projected = format_lap_time(t / fraction)
        else:
            projected = "--:--.---"

        self._text(screen, "ELAPSED", 18, MUTED_COLOR, x, y + 140)
        self._text(screen, format_lap_time(t), 44, TEXT_COLOR, x, y + 156)
        self._text(screen, "PROJECTED", 18, MUTED_COLOR, x + 190, y + 140)
        self._text(screen, projected, 28, TEXT_COLOR, x + 190, y + 164)

        # Readout grid
        lat_g  = car.lateral_g_at(t)
        long_g = car.longitudinal_g_at(t)
        long_color = ACCEL_COLOR if long_g > 0.05 else BRAKE_COLOR if long_g < -0.05 else TEXT_COLOR

        tyre = self._tyre_temp_at(t)
        tyre_color = COLD_COLOR if tyre < config.TYRE_COLD_BELOW_C else HOT_COLOR if tyre > config.TYRE_HOT_ABOVE_C else TEXT_COLOR

        self._cell(screen, 0, 0, "LATERAL G",     f"{abs(lat_g):.2f} g")
        self._cell(screen, 1, 0, "LONGITUDINAL G", f"{long_g:+.2f} g", long_color)
        self._cell(screen, 0, 1, "DISTANCE",      f"{dist / 1000:.2f} km")
        self._cell(screen, 1, 1, "REMAINING",     f"{(car.total_distance - dist) / 1000:.2f} km")
        self._cell(screen, 0, 2, "SECTOR",        self._sector_at(fraction))
        self._cell(screen, 1, 2, "TYRES (EST.)",  f"{tyre:.0f} C", tyre_color)
        self._cell(screen, 0, 3, "WEATHER",       DISPLAY_LABELS.get(self.condition, self.condition))
        self._cell(screen, 1, 3, "LAP TYPE",      config.LAP_TYPE_LABELS.get(self.lap_type, self.lap_type))

        # Speed trace with a cursor at the car's position in the lap
        self._text(screen, "SPEED TRACE", 20, MUTED_COLOR, x, y + TRACE_LABEL_Y)
        ox, oy = self._trace_origin
        screen.blit(self._trace_layer, (ox, oy))

        plot_x, plot_y, plot_w, plot_h = self._plot
        cx = ox + plot_x + t / car.lap_time * plot_w
        cy = oy + plot_y + plot_h - (speed_kmh / self._v_top_kmh) * plot_h
        pygame.draw.line(screen, CURSOR_COLOR, (cx, oy + plot_y), (cx, oy + plot_y + plot_h), 1)
        pygame.draw.circle(screen, CURSOR_COLOR, (cx, cy), 5)

        # Key hints (stand-in until the UI buttons exist)
        hints = ["Space: play/pause   R: restart", "Up/Down: speed   Left/Right: step",
                 "+/-/wheel: zoom   F: follow   0: reset"]
        for k, line in enumerate(hints):
            self._text(screen, line, 20, MUTED_COLOR, x, y + 650 + k * 21)