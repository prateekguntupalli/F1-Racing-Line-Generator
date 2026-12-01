# F1 Racing Line Generator

A physics-based racing line generator for F1 circuits, written in Python. It builds a track from real FastF1 telemetry, solves the fastest speed profile a car can hold around it, optimizes the racing line, and plays the lap back in a Pygame window with live telemetry.

## Features

- 22 circuits built from FastF1 position data
- Friction circle speed solver (3-pass quasi-static) with a lap time estimate
- Weather: dry, sunny, damp, wet, heavy rain, with grip zones, kerbs and an aquaplaning penalty
- Flying lap or standing start, with a tyre warm-up model for standing starts
- Racing line optimizer (SQP via SciPy) over 100 control points between the track edges
- Car setup sliders in real units: engine power (hp), braking (% of grip), downforce and drag (kN at 300 km/h)
- Pygame viewer: speed-coloured racing line, zoom, follow camera, pan, playback from 0.25x to 4x
- Telemetry panel: speed, lateral and longitudinal G, distance covered and remaining, sector, tyre temperature (estimate), weather, lap type, elapsed and projected lap time, speed trace

## Setup

Python 3.9 or newer.

```
pip install -r requirements.txt
python main.py
```

## Controls

| Key / input          | Action                                      |
| -------------------- | ------------------------------------------- |
| Space                | Play / pause                                |
| R                    | Restart lap                                 |
| Up / Down            | Playback speed (0.25x, 0.5x, 1x, 2x, 4x)    |
| Left / Right         | Step back / forward while paused            |
| + / - or mouse wheel | Zoom                                        |
| F                    | Follow the car                              |
| 0                    | Reset view                                  |
| Drag                 | Pan                                         |
| Tab                  | Switch between the Telemetry and Setup tabs |
| Esc                  | Quit                                        |

## Using the Setup tab

1. Pick a circuit, weather, lap type and car settings. The Compute button turns blue when the settings differ from the lap on screen.
2. Press **Compute** to solve the lap on the track centerline. Results are cached, so going back to earlier settings is instant.
3. Press **Optimize Line** to optimize the racing line in the background. The app stays usable while it runs, and **Stop** keeps the best line found so far. A full run takes a long time (the initial guess stage alone is the bulk of it). `OPTIMIZER_GUESS_ITERATIONS` in `Utilities/config.py` shortens it.
4. Switch between **Centerline** and **Optimized** to compare the two. The time gain shows next to the lap time.

## Project layout

```
main.py                  App, background jobs, event handling
Circuits/                Circuit CSVs and downloader.py (FastF1)
Track/                   Loading, spline fitting, edges, runoff, curvature, grip zones
Vehicle/                 Car model and tyre warm-up
Solver/                  Speed solver and lap time
Weather/                 Conditions and aquaplaning detection
Optimizer/               Racing line optimizer, constraints, penalties
Visualization/           Renderer, car animation, telemetry panel, UI, colour map
Utilities/               Config constants and math helpers
```

## Settings worth knowing

Everything tunable lives in `Utilities/config.py`: the circuit list, car slider labels and units, the default car (a rough 2026 F1 setup), sector boundaries, tyre estimate constants and optimizer settings.

Sector boundaries are fractions of the lap distance, for example `SECTOR_FRACTIONS = {"silverstone": [0.31, 0.72]}`. Until a circuit has them, the sector readout shows `--`.

## Known limitations

- The car model is not calibrated against real lap times. The default car is a rough 2026 setup and lap times are slower than reality at most circuits.
- Tyre temperature is a heuristic estimate, not a tyre model.
- Some circuits show very low minimum speeds (Monaco, Montreal) caused by a curvature spike where the CSV loop closes at the start line.
- Optimized lap times are optimistic. The optimizer's 100 point line smooths away corner curvature, which accounts for most of the gain over the centerline (a plain centerline drawn through the same 100 points already laps about 18 s faster). Treat absolute times and improvements as model output, not real predictions.
- The centerline lap is probably too slow, because its curvature comes from noisy GPS data.
- The optimized line can leave the track in a few places between control points.
- Comparison mode is not built yet.
- A full optimizer run takes a long time and the result is not saved between sessions.

## Version 2 roadmap

This is version 1, the MVP. Planned for version 2:

- Make lap times realistic: smooth the centerline's curvature the same way as the optimized line so both are measured fairly, use more control points or add a curvature floor, add a hard in-track check on the whole path, and report the optimizer's gain against the 100 point baseline instead of the raw centerline.
- Faster optimizer: save finished racing lines to disk, then train a small ML model per circuit, weather and lap type as a warm start for the SQP optimizer. Unusual car setups would still fall back to the full optimizer.
- Calibrate the car model so lap times match real F1 lap times.
- Fix the curvature spike where the circuit loop closes at the start line (Monaco, Montreal), and the Budapest heavy rain standing start time.
- Fix the speed solver's start line jump on flying laps, so the telemetry no longer needs to filter it.
- Comparison mode for two setups or lines side by side.
- UI polish: a proper font, high resolution rendering and anti-aliased lines.
- Live preview of the best line while the optimizer runs.
- Packaging with Briefcase and GitHub Actions.

## Adding circuits

Install `fastf1` and `pandas`, add an entry to `CIRCUITS` in `Circuits/downloader.py`, run it, then add the circuit name to `CIRCUITS` in `Utilities/config.py`.

## License

CC BY-NC-SA 4.0. See LICENSE.
