import os
os.environ["SDL_VIDEO_WINDOW_POS"] = "centered"

import sys
import threading
import time
import traceback

import numpy as np
import pygame

from Track.loader import load_centerline
from Track.geometry import fit_spline, resample, compute_edges
from Track.runoff import generate_runoff
from Track.curvature import compute_curvature
from Track.grip_zones import build_grip_map
from Vehicle.car_model import CarModel
from Vehicle.tyre_warmup import compute_warmup_factors
from Solver.speed_solver import solve
from Solver.lap_time import compute_lap_time, format_lap_time
from Optimizer.racing_line import optimize_racing_line
from Weather.conditions import DRY, DAMP, WET, HEAVY_RAIN
from Visualization.renderer import TrackRenderer
from Visualization.car_animation import CarAnimation
from Visualization.telemetry import TelemetryPanel
from Visualization.ui import SetupPanel
from Utilities import config

WINDOW_WIDTH  = 1400
WINDOW_HEIGHT = 780
PANEL_WIDTH   = 340  # right column, the track gets the rest
TRACK_AREA_W  = WINDOW_WIDTH - PANEL_WIDTH
TAB_H         = 34
TABS          = ("TELEMETRY", "SETUP")

BACKGROUND_COLOR = (15, 15, 18)
PANEL_COLOR      = (24, 24, 30)
BORDER_COLOR     = (55, 55, 66)
TEXT_COLOR       = (235, 235, 240)
MUTED_COLOR      = (130, 130, 145)
ACCENT_COLOR     = (70, 130, 240)

FPS = 60

CIRCUIT     = "silverstone"
TRACK_WIDTH = 15.0
CONDITION   = DRY
LAP_TYPE    = "flying"

WET_CONDITIONS = (DAMP, WET, HEAVY_RAIN)


def load_track(circuit_name: str, track_width: float):
    centerline  = load_centerline(circuit_name)
    tck, u      = fit_spline(centerline)
    path        = resample(tck, spacing_m=1.0)
    left, right = compute_edges(path, track_width)
    left_run, right_run = generate_runoff(left, right)
    return path, left, right, left_run, right_run


def compute_lap(path, left, right, car, condition, lap_type):
    kappa    = compute_curvature(path)
    grip_map = build_grip_map(path, left, right, condition)

    warmup = None
    if lap_type == "standing_start":
        v_rough = solve(path, kappa, grip_map, car, condition, "flying")
        f_lat   = car.f_lateral(v_rough, kappa)
        f_lon   = car.f_longitudinal_available(v_rough, kappa, grip_map)
        warmup  = compute_warmup_factors(f_lat, f_lon, car.mass, condition, lap_type)

    v        = solve(path, kappa, grip_map, car, condition, lap_type, warmup)
    lap_time = compute_lap_time(path, v)
    return v, lap_time


def build_car(params: dict) -> CarModel:
    return CarModel(mass_kg=config.DEFAULT_CAR["mass_kg"], **params)


def settings_key(s: dict) -> tuple:
    return (s["circuit"], s["condition"], s["lap_type"], tuple(sorted(s["car"].items())))


class Job:
    """Runs work(job) on a background thread. The work reads job.cancel and sets job.progress / job.text."""

    def __init__(self, work):
        self.cancel   = False
        self.progress = 0.0
        self.text     = ""
        self.result   = None
        self.error    = None
        self.done     = False
        self.started  = time.time()
        threading.Thread(target=self._run, args=(work,), daemon=True).start()

    def _run(self, work):
        try:
            self.result = work(self)
        except Exception as e:
            from Optimizer.racing_line import OptimizationCancelled
            if not isinstance(e, OptimizationCancelled):
                self.error = e
                traceback.print_exc()
        self.done = True


def centerline_work(s: dict, tracks: dict):
    def work(job):
        name = s["circuit"]
        job.text = f"Loading {name.replace('_', ' ').title()}"
        if name not in tracks:
            tracks[name] = load_track(name, TRACK_WIDTH)
        track = tracks[name]
        job.progress = 0.4

        job.text = "Solving lap"
        path, left, right, _, _ = track
        v, lap = compute_lap(path, left, right, build_car(s["car"]), s["condition"], s["lap_type"])
        job.progress = 1.0
        return {"track": track, "path": path, "v": v, "lap": lap}
    return work


def optimize_work(s: dict, track):
    def work(job):
        path, left, right, _, _ = track
        car      = build_car(s["car"])
        kappa    = compute_curvature(path)
        grip_map = build_grip_map(path, left, right, s["condition"])

        def progress(stage, i, total, best_lap):
            if stage == "guess":
                job.progress = 0.5 * i / total
                job.text = f"Initial guess {i}/{total}"
            else:
                job.progress = 0.5 + 0.5 * min(i / total, 1.0)
                job.text = f"Iteration {i}, best {format_lap_time(best_lap)}"

        _, path_opt, _ = optimize_racing_line(
            left, right, kappa, grip_map, car, s["condition"], s["lap_type"],
            n_points=config.OPTIMIZER_POINTS, max_iter=config.OPTIMIZER_MAX_ITER,
            verbose=False, guess_iterations=config.OPTIMIZER_GUESS_ITERATIONS,
            progress=progress, should_cancel=lambda: job.cancel,
        )
        v, lap = compute_lap(path_opt, left, right, car, s["condition"], s["lap_type"])
        return {"path": path_opt, "v": v, "lap": lap}
    return work


class App:
    def __init__(self):
        pygame.init()
        pygame.display.set_caption("F1 Racing Line Generator")
        self.screen = pygame.display.set_mode((WINDOW_WIDTH, WINDOW_HEIGHT))
        self.clock  = pygame.time.Clock()
        self.fonts  = {}

        self.renderer = TrackRenderer(TRACK_AREA_W, WINDOW_HEIGHT)
        self.setup    = SetupPanel(
            (TRACK_AREA_W, TAB_H, PANEL_WIDTH, WINDOW_HEIGHT - TAB_H),
            {"circuit": CIRCUIT, "condition": CONDITION, "lap_type": LAP_TYPE, "car": dict(
                (k, config.DEFAULT_CAR[k]) for k in config.CAR_PARAM_LABELS)},
        )
        self.car_anim  = None
        self.telemetry = None
        self.tab       = 0

        self.tracks = {}
        self.cache  = {}   # settings key -> {"track", "centerline", "optimized"}
        self.job    = None
        self.job_kind = None
        self.job_settings = None
        self.shown_circuit = None
        self.drag    = None
        self.running = True

        self.start_compute()

    def _font(self, size):
        if size not in self.fonts:
            self.fonts[size] = pygame.font.Font(None, size)
        return self.fonts[size]

    # ---- jobs ----

    def start_compute(self):
        s = self.setup.settings()
        k = settings_key(s)
        if k in self.cache:
            self.show(s, "optimized" if "optimized" in self.cache[k] else "centerline")
            return
        print(f"Computing {s['circuit']}...")
        self.job, self.job_kind, self.job_settings = Job(centerline_work(s, self.tracks)), "compute", s
        self.setup.busy, self.setup.progress, self.setup.status = "compute", 0.0, "Starting"

    def start_optimize(self):
        s = self.setup.applied
        entry = self.cache[settings_key(s)]
        print("Optimizing racing line (this takes a while)...")
        self.job, self.job_kind, self.job_settings = Job(optimize_work(s, entry["track"])), "optimize", s
        self.setup.busy, self.setup.progress, self.setup.status = "optimize", 0.0, "Starting"

    def poll_job(self):
        job = self.job
        if job is None:
            return
        if not job.done:
            self.setup.progress = job.progress
            self.setup.status   = job.text
            return

        s, kind = self.job_settings, self.job_kind
        self.job = None
        self.setup.busy = None
        self.setup.status = ""

        if job.error is not None:
            self.setup.status = f"Failed: {job.error}"
            return
        if job.result is None or (job.cancel and kind == "compute"):
            return

        entry = self.cache.setdefault(settings_key(s), {})
        if kind == "compute":
            entry["track"]      = job.result["track"]
            entry["centerline"] = job.result
            self.show(s, "centerline")
        else:
            entry["optimized"] = job.result
            self.show(s, "optimized")
            print(f"Optimized lap: {format_lap_time(job.result['lap'])}")

    # ---- showing a result ----

    def show(self, s: dict, mode: str):
        entry = self.cache[settings_key(s)]
        res   = entry[mode]
        path, left, right, left_run, right_run = entry["track"]
        sectors = config.SECTOR_FRACTIONS.get(s["circuit"])

        new_circuit = s["circuit"] != self.shown_circuit
        if new_circuit:
            self.renderer.fit(left, right, left_run, right_run)
            self.renderer.set_markers(left, right, sectors)
            self.shown_circuit = s["circuit"]
        self.renderer.set_racing_line(res["path"], res["v"])
        self.renderer.set_grip_overlay(s["condition"] in WET_CONDITIONS)

        if self.car_anim is None or new_circuit:
            self.car_anim = CarAnimation(res["path"], res["v"])
        else:
            self.car_anim.set_lap(res["path"], res["v"])

        if self.telemetry is None:
            self.telemetry = TelemetryPanel(
                (TRACK_AREA_W, TAB_H, PANEL_WIDTH, WINDOW_HEIGHT - TAB_H),
                self.car_anim, s["condition"], s["lap_type"], sectors)
        else:
            self.telemetry.car = self.car_anim
            self.telemetry.set_context(s["condition"], s["lap_type"], sectors)

        self.setup.applied = s
        self.setup.mode    = mode
        self.setup.times   = {m: entry[m]["lap"] for m in ("centerline", "optimized") if m in entry}
        print(f"  {mode}: lap {format_lap_time(res['lap'])} | min {res['v'].min() * 3.6:.1f} | max {res['v'].max() * 3.6:.1f} km/h")

    # ---- input ----

    def handle(self, event):
        if event.type == pygame.QUIT:
            self.running = False
        elif event.type == pygame.KEYDOWN:
            self.handle_key(event.key)
        elif event.type == pygame.MOUSEWHEEL:
            if pygame.mouse.get_pos()[0] < TRACK_AREA_W:
                if event.y > 0:
                    self.renderer.zoom_in()
                elif event.y < 0:
                    self.renderer.zoom_out()
            elif self.tab == 1:
                self.setup.handle_event(event)
        elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            self.handle_click(event)
        elif event.type == pygame.MOUSEMOTION and event.buttons[0]:
            if self.drag == "track":
                self.renderer.pan(*event.rel)
            elif self.drag == "ui" and self.tab == 1:
                self.setup.handle_event(event)
        elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
            if self.tab == 1:
                self.setup.handle_event(event)
            self.drag = None

    def handle_key(self, key):
        if key == pygame.K_ESCAPE:
            self.running = False
        elif key == pygame.K_TAB:
            self.tab = 1 - self.tab
        elif key in (pygame.K_EQUALS, pygame.K_PLUS, pygame.K_KP_PLUS):
            self.renderer.zoom_in()
        elif key in (pygame.K_MINUS, pygame.K_KP_MINUS):
            self.renderer.zoom_out()
        elif key == pygame.K_f:
            self.renderer.toggle_follow()
        elif key == pygame.K_0:
            self.renderer.reset_view()
        elif self.car_anim is not None:
            self.car_anim.handle_key(key)

    def handle_click(self, event):
        x, y = event.pos
        if x < TRACK_AREA_W:
            self.drag = "track"
            if self.setup.busy == "compute" and self.car_anim is not None and self._cancel_rect().collidepoint(event.pos):
                self.job.cancel = True
            return

        self.drag = "ui"
        if y < TAB_H:
            self.tab = int(x >= TRACK_AREA_W + PANEL_WIDTH // 2)
            return
        if self.tab != 1:
            return

        action = self.setup.handle_event(event)
        if action == "compute":
            self.start_compute()
        elif action == "optimize":
            self.start_optimize()
        elif action == "stop" and self.job is not None:
            self.job.cancel = True
        elif action == "replay" and self.car_anim is not None:
            self.car_anim.restart()
            self.car_anim.playing = True
        elif action in ("mode_centerline", "mode_optimized"):
            self.show(self.setup.applied, action.split("_")[1])

    # ---- frame ----

    def update(self, dt):
        self.poll_job()
        if self.car_anim is None:
            return
        self.car_anim.update(dt)
        if self.renderer.following:
            x, y, _ = self.car_anim.state_at(self.car_anim.clock)
            self.renderer.follow_point((x, y), dt)

    def _cancel_rect(self):
        return pygame.Rect(TRACK_AREA_W // 2 - 60, WINDOW_HEIGHT // 2 + 100, 120, 34)

    def draw_loading(self):
        veil = pygame.Surface((TRACK_AREA_W, WINDOW_HEIGHT), pygame.SRCALPHA)
        veil.fill((15, 15, 18, 215))
        self.screen.blit(veil, (0, 0))

        cx, cy = TRACK_AREA_W // 2, WINDOW_HEIGHT // 2 - 30
        angle  = (time.time() * 4.0) % (2 * np.pi)
        pygame.draw.circle(self.screen, (44, 44, 54), (cx, cy), 28, 4)
        pygame.draw.arc(self.screen, ACCENT_COLOR, (cx - 28, cy - 28, 56, 56), angle, angle + 1.8, 4)

        name = self.setup.settings()["circuit"].replace("_", " ").title()
        title = self._font(34).render(f"Computing {name}", True, TEXT_COLOR)
        self.screen.blit(title, title.get_rect(center=(cx, cy + 56)))
        elapsed = time.time() - self.job.started if self.job else 0.0
        sub = self._font(22).render(f"{self.setup.status}   {elapsed:.0f}s", True, MUTED_COLOR)
        self.screen.blit(sub, sub.get_rect(center=(cx, cy + 82)))

        if self.car_anim is not None:
            r = self._cancel_rect()
            pygame.draw.rect(self.screen, (44, 44, 54), r, border_radius=4)
            label = self._font(24).render("CANCEL", True, TEXT_COLOR)
            self.screen.blit(label, label.get_rect(center=r.center))

    def draw_optimizer_banner(self):
        r = pygame.Rect(16, WINDOW_HEIGHT - 44, TRACK_AREA_W - 32, 30)
        pygame.draw.rect(self.screen, PANEL_COLOR, r, border_radius=4)
        bar = pygame.Rect(r.x, r.bottom - 4, int(r.width * self.setup.progress), 4)
        pygame.draw.rect(self.screen, ACCENT_COLOR, bar)
        text = self._font(22).render(f"Optimizing racing line   {self.setup.status}   (STOP is in the Setup tab)", True, TEXT_COLOR)
        self.screen.blit(text, (r.x + 12, r.y + 7))

    def draw_tabs(self):
        w = PANEL_WIDTH // 2
        for i, name in enumerate(TABS):
            r = pygame.Rect(TRACK_AREA_W + i * w, 0, w, TAB_H)
            pygame.draw.rect(self.screen, PANEL_COLOR if i == self.tab else (18, 18, 22), r)
            label = self._font(22).render(name, True, TEXT_COLOR if i == self.tab else MUTED_COLOR)
            self.screen.blit(label, label.get_rect(center=r.center))
            if i == self.tab:
                pygame.draw.line(self.screen, ACCENT_COLOR, r.bottomleft, r.bottomright, 2)
        pygame.draw.line(self.screen, BORDER_COLOR, (TRACK_AREA_W, 0), (TRACK_AREA_W, TAB_H), 1)

    def draw(self):
        self.screen.fill(BACKGROUND_COLOR)
        if self.car_anim is not None:
            self.renderer.draw(self.screen)
            self.car_anim.draw(self.screen, self.renderer)

        if self.tab == 0 and self.telemetry is not None:
            self.telemetry.draw(self.screen)
        elif self.tab == 1:
            self.setup.draw(self.screen)
        else:
            pygame.draw.rect(self.screen, PANEL_COLOR, (TRACK_AREA_W, 0, PANEL_WIDTH, WINDOW_HEIGHT))
        self.draw_tabs()

        if self.setup.busy == "compute":
            self.draw_loading()
        elif self.setup.busy == "optimize":
            self.draw_optimizer_banner()

    def run(self):
        sys.setswitchinterval(0.001)  # keep the window responsive while a job thread is busy
        while self.running:
            dt = self.clock.tick(FPS) / 1000.0
            for event in pygame.event.get():
                self.handle(event)
            self.update(dt)
            self.draw()
            pygame.display.flip()
        pygame.quit()


def main():
    App().run()
    sys.exit()


if __name__ == "__main__":
    main()