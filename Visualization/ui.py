import numpy as np
import pygame

from Track.loader import load_centerline
from Utilities import config
from Vehicle.car_model import CarModel
from Solver.lap_time import format_lap_time
from Weather.conditions import ALL_CONDITIONS, DISPLAY_LABELS


PANEL_COLOR  = (24, 24, 30)
BORDER_COLOR = (55, 55, 66)
TEXT_COLOR   = (235, 235, 240)
MUTED_COLOR  = (130, 130, 145)
BUTTON_COLOR = (44, 44, 54)
HOVER_COLOR  = (58, 58, 72)
ACCENT_COLOR = (70, 130, 240)
GOOD_COLOR   = (110, 220, 130)
DISABLED_TEXT = (85, 85, 98)
MAP_COLOR    = (190, 190, 205)

PADDING  = 20
ROW_GAP  = 6
MAP_POINTS = 160


class Button:
    def __init__(self, rect, label):
        self.rect    = pygame.Rect(rect)
        self.label   = label
        self.enabled = True
        self.selected = False
        self.accent   = False

    def hit(self, pos) -> bool:
        return self.enabled and self.rect.collidepoint(pos)

    def draw(self, screen, font) -> None:
        mouse = pygame.mouse.get_pos()
        if self.selected or self.accent:
            color = ACCENT_COLOR
        elif self.enabled and self.rect.collidepoint(mouse):
            color = HOVER_COLOR
        else:
            color = BUTTON_COLOR
        pygame.draw.rect(screen, color, self.rect, border_radius=4)
        text_color = TEXT_COLOR if self.enabled else DISABLED_TEXT
        label = font.render(self.label, True, text_color)
        screen.blit(label, label.get_rect(center=self.rect.center))


class Slider:
    def __init__(self, rect, label, value, fmt=None):
        self.rect  = pygame.Rect(rect)
        self.label = label
        self.value = value
        self.fmt   = fmt or (lambda v: f"{v * 100:.0f}")
        self.dragging = False

    def _set_from_x(self, x) -> None:
        self.value = float(np.clip((x - self.rect.x) / self.rect.width, 0.0, 1.0))

    def handle(self, event, enabled) -> bool:
        if not enabled:
            self.dragging = False
            return False
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            grab = self.rect.inflate(0, 22)
            if grab.collidepoint(event.pos):
                self.dragging = True
                self._set_from_x(event.pos[0])
                return True
        elif event.type == pygame.MOUSEMOTION and self.dragging:
            self._set_from_x(event.pos[0])
            return True
        elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
            self.dragging = False
        return False

    def draw(self, screen, font, enabled) -> None:
        label = font.render(self.label, True, TEXT_COLOR if enabled else DISABLED_TEXT)
        screen.blit(label, (self.rect.x, self.rect.y - 18))
        val = font.render(self.fmt(self.value), True, MUTED_COLOR)
        screen.blit(val, (self.rect.right - val.get_width(), self.rect.y - 18))
        pygame.draw.rect(screen, BUTTON_COLOR, self.rect, border_radius=3)
        fill = pygame.Rect(self.rect.x, self.rect.y, int(self.rect.width * self.value), self.rect.height)
        pygame.draw.rect(screen, ACCENT_COLOR if enabled else MUTED_COLOR, fill, border_radius=3)
        cx = self.rect.x + int(self.rect.width * self.value)
        pygame.draw.circle(screen, TEXT_COLOR, (cx, self.rect.centery), 7)


class SetupPanel:
    def __init__(self, rect, defaults):
        self.rect = pygame.Rect(rect)
        self._fonts = {}
        self._maps  = {}

        self.circuits = list(config.CIRCUITS)
        self.circuit_idx = self.circuits.index(defaults["circuit"])
        self.condition = defaults["condition"]
        self.lap_type  = defaults["lap_type"]

        self.busy     = None   # None, "compute" or "optimize"
        self.progress = 0.0
        self.status   = ""
        self.times    = {}     # {"centerline": secs, "optimized": secs}
        self.mode     = "centerline"
        self.applied  = None   # settings the shown lap was computed with

        x, w = self.rect.x + PADDING, self.rect.width - 2 * PADDING
        y = self.rect.y + 12

        self.prev_btn = Button((x, y + 18, 34, 30), "<")
        self.next_btn = Button((x + w - 34, y + 18, 34, 30), ">")
        self.map_rect = pygame.Rect(x, y + 56, w, 96)
        y += 170

        self.weather_btns = {}
        bw = (w - 2 * ROW_GAP) // 3
        for i, cond in enumerate(ALL_CONDITIONS):
            col, row = i % 3, i // 3
            r = (x + col * (bw + ROW_GAP), y + 18 + row * 32, bw, 28)
            self.weather_btns[cond] = Button(r, DISPLAY_LABELS[cond].replace(" (Optimal)", ""))
        self._weather_y = y
        y += 18 + 64 + 8

        self.lap_btns = {}
        lw = (w - ROW_GAP) // 2
        for i, lt in enumerate(config.LAP_TYPES):
            self.lap_btns[lt] = Button((x + i * (lw + ROW_GAP), y + 18, lw, 28), config.LAP_TYPE_LABELS[lt])
        self._lap_y = y
        y += 18 + 28 + 10

        self.sliders = {}
        self._car_y = y
        y += 18
        for i, (key, label) in enumerate(config.CAR_PARAM_LABELS.items()):
            r = (x, y + 20 + i * 34, w, 8)
            self.sliders[key] = Slider(r, label, defaults["car"][key], lambda n, k=key: config.format_car_param(k, n))
        y += 20 + 4 * 34 - 4
        self._info_y = y
        y += 40

        self.compute_btn  = Button((x, y, w, 32), "COMPUTE")
        y += 36
        half = (w - ROW_GAP) // 2
        self.optimize_btn = Button((x, y, half, 28), "OPTIMIZE LINE")
        self.stop_btn     = Button((x, y, half, 28), "STOP")
        self.replay_btn   = Button((x + half + ROW_GAP, y, half, 28), "REPLAY")
        y += 32
        self.center_btn = Button((x, y, half, 26), "Centerline")
        self.optim_btn  = Button((x + half + ROW_GAP, y, half, 26), "Optimized")
        y += 32
        self._status_y = y

    def _font(self, size):
        if size not in self._fonts:
            self._fonts[size] = pygame.font.Font(None, size)
        return self._fonts[size]

    def settings(self) -> dict:
        return {
            "circuit":   self.circuits[self.circuit_idx],
            "condition": self.condition,
            "lap_type":  self.lap_type,
            "car":       {k: round(s.value, 3) for k, s in self.sliders.items()},
        }

    @property
    def locked(self) -> bool:
        return self.busy is not None

    @property
    def dirty(self) -> bool:
        return self.applied != self.settings()

    def _step_circuit(self, d) -> None:
        self.circuit_idx = (self.circuit_idx + d) % len(self.circuits)

    def handle_event(self, event):
        """Returns an action name, or None."""
        changed = False
        for s in self.sliders.values():
            changed |= s.handle(event, not self.locked)

        if event.type == pygame.MOUSEWHEEL and not self.locked:
            if self.rect.collidepoint(pygame.mouse.get_pos()):
                self._step_circuit(-1 if event.y > 0 else 1)
            return None

        if event.type != pygame.MOUSEBUTTONDOWN or event.button != 1:
            return None
        pos = event.pos

        if self.busy == "optimize":
            if self.stop_btn.hit(pos):
                return "stop"
        if self.replay_btn.hit(pos):
            return "replay"
        if self.center_btn.hit(pos) and "centerline" in self.times:
            return "mode_centerline"
        if self.optim_btn.hit(pos) and "optimized" in self.times:
            return "mode_optimized"
        if self.locked:
            return None

        if self.prev_btn.hit(pos):
            self._step_circuit(-1)
        elif self.next_btn.hit(pos):
            self._step_circuit(1)
        for cond, b in self.weather_btns.items():
            if b.hit(pos):
                self.condition = cond
        for lt, b in self.lap_btns.items():
            if b.hit(pos):
                self.lap_type = lt
        if self.compute_btn.hit(pos):
            return "compute"
        if self.optimize_btn.hit(pos) and not self.dirty and "centerline" in self.times:
            return "optimize"
        return None

    def _map_points(self, name):
        if name not in self._maps:
            pts = load_centerline(name)
            step = max(1, len(pts) // MAP_POINTS)
            pts = pts[::step]
            pts = pts - pts.min(axis=0)
            span = pts.max(axis=0)
            scale = min((self.map_rect.width - 16) / max(span[0], 1e-6),
                        (self.map_rect.height - 16) / max(span[1], 1e-6))
            pts = pts * scale
            pts = pts + (np.array([self.map_rect.width, self.map_rect.height]) - pts.max(axis=0)) / 2
            pts[:, 1] = self.map_rect.height - pts[:, 1]   # y is up in the data
            self._maps[name] = pts
        return self._maps[name]

    def _label(self, screen, text, x, y):
        screen.blit(self._font(18).render(text, True, MUTED_COLOR), (x, y))

    def draw(self, screen) -> None:
        small, mid = self._font(22), self._font(26)
        x = self.rect.x + PADDING
        w = self.rect.width - 2 * PADDING
        locked = self.locked
        pygame.draw.rect(screen, PANEL_COLOR, self.rect)
        pygame.draw.line(screen, BORDER_COLOR, self.rect.topleft, self.rect.bottomleft, 1)

        name = self.circuits[self.circuit_idx]
        self._label(screen, "CIRCUIT", x, self.rect.y + 12)
        for b in (self.prev_btn, self.next_btn):
            b.enabled = not locked
            b.draw(screen, mid)
        title = mid.render(name.replace("_", " ").title(), True, TEXT_COLOR if not locked else MUTED_COLOR)
        screen.blit(title, title.get_rect(center=(x + w // 2, self.prev_btn.rect.centery)))

        pygame.draw.rect(screen, BUTTON_COLOR, self.map_rect, border_radius=4)
        pts = self._map_points(name) + np.array(self.map_rect.topleft)
        pygame.draw.lines(screen, MAP_COLOR, True, pts.tolist(), 2)
        pygame.draw.circle(screen, ACCENT_COLOR, pts[0].astype(int).tolist(), 4)

        self._label(screen, "WEATHER", x, self._weather_y)
        for cond, b in self.weather_btns.items():
            b.selected, b.enabled = cond == self.condition, not locked
            b.draw(screen, small)
        self._label(screen, "LAP TYPE", x, self._lap_y)
        for lt, b in self.lap_btns.items():
            b.selected, b.enabled = lt == self.lap_type, not locked
            b.draw(screen, small)

        self._label(screen, "CAR", x, self._car_y)
        for s in self.sliders.values():
            s.draw(screen, small, not locked)

        car  = CarModel(mass_kg=config.DEFAULT_CAR["mass_kg"], **self.settings()["car"])
        top  = (car.power_w / car.k_drag) ** (1 / 3) * 3.6
        info = f"Top {top:.0f} km/h   {car.power_w * 0.00134102:.0f} hp   {car.mass:.0f} kg"
        pygame.draw.rect(screen, BUTTON_COLOR, (x, self._info_y, w, 30), border_radius=4)
        text = self._font(20).render(info, True, MUTED_COLOR)
        screen.blit(text, text.get_rect(center=(x + w // 2, self._info_y + 15)))

        self.compute_btn.label    = "COMPUTE" if self.busy != "compute" else "COMPUTING..."
        self.compute_btn.enabled  = not locked
        self.compute_btn.accent   = self.dirty and not locked
        self.compute_btn.draw(screen, mid)

        has_line = "centerline" in self.times and not self.dirty
        if self.busy == "optimize":
            self.stop_btn.draw(screen, small)
        else:
            self.optimize_btn.enabled = has_line and not locked
            self.optimize_btn.draw(screen, small)
        self.replay_btn.enabled = "centerline" in self.times
        self.replay_btn.draw(screen, small)

        self.center_btn.selected = self.mode == "centerline"
        self.center_btn.enabled  = "centerline" in self.times
        self.optim_btn.selected  = self.mode == "optimized"
        self.optim_btn.enabled   = "optimized" in self.times
        self.center_btn.draw(screen, small)
        self.optim_btn.draw(screen, small)

        y = self._status_y
        if self.busy:
            bar = pygame.Rect(x, y + 4, w, 8)
            pygame.draw.rect(screen, BUTTON_COLOR, bar, border_radius=3)
            pygame.draw.rect(screen, ACCENT_COLOR, (bar.x, bar.y, int(bar.width * self.progress), bar.height), border_radius=3)
            screen.blit(self._font(20).render(self.status, True, MUTED_COLOR), (x, y + 18))
        elif self.times:
            shown = self.times.get(self.mode, self.times["centerline"])
            screen.blit(self._font(20).render("LAP TIME", True, MUTED_COLOR), (x, y))
            screen.blit(self._font(40).render(format_lap_time(shown), True, TEXT_COLOR), (x, y + 16))
            if "optimized" in self.times:
                gain = self.times["centerline"] - self.times["optimized"]
                tag = self._font(24).render(f"-{gain:.2f} s", True, GOOD_COLOR)
                screen.blit(tag, (x + w - tag.get_width(), y + 26))
            if self.dirty:
                screen.blit(self._font(18).render("Settings changed. Press Compute.", True, MUTED_COLOR), (x, y + 50))