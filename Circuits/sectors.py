import os
import numpy as np
import fastf1

CIRCUIT_EVENTS = {
    "COTA":              "United States Grand Prix",
    "abu_dhabi":         "Abu Dhabi Grand Prix",
    "azerbaijan":        "Azerbaijan Grand Prix",
    "bahrain":           "Bahrain Grand Prix",
    "barcelona":         "Spanish Grand Prix",
    "budapest":          "Hungarian Grand Prix",
    "interlagos":        "São Paulo Grand Prix",
    "jeddah":            "Saudi Arabian Grand Prix",
    "las_vegas":         "Las Vegas Grand Prix",
    "melbourne":         "Australian Grand Prix",
    "mexico":            "Mexico City Grand Prix",
    "miami":             "Miami Grand Prix",
    "monaco":            "Monaco Grand Prix",
    "montreal":          "Canadian Grand Prix",
    "monza":             "Italian Grand Prix",
    "qatar":             "Qatar Grand Prix",
    "silverstone":       "British Grand Prix",
    "singapore":         "Singapore Grand Prix",
    "spa_francorchamps": "Belgian Grand Prix",
    "spielberg":         "Austrian Grand Prix",
    "suzuka":            "Japanese Grand Prix",
    "zandvoort":         "Dutch Grand Prix",
}
YEAR = 2023  # same year and lap type as downloader.py, so the start line matches the CSVs

OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))


def sector_fractions(x, y, t_seconds, s1_seconds, s2_seconds) -> tuple:
    """x, y in FastF1 units (decimetres), t_seconds since the lap started."""
    step = np.hypot(np.diff(x), np.diff(y))
    dist = np.concatenate(([0.0], np.cumsum(step)))
    at_s1 = np.interp(s1_seconds, t_seconds, dist)
    at_s2 = np.interp(s1_seconds + s2_seconds, t_seconds, dist)
    return at_s1 / dist[-1], at_s2 / dist[-1]


def find_fractions(name: str, event_name: str) -> tuple:
    session = fastf1.get_session(YEAR, event_name, "Q")
    session.load()

    lap = session.laps.pick_fastest()
    tel = lap.get_telemetry()
    tel = tel.dropna(subset=["X", "Y"]).reset_index(drop=True)

    return sector_fractions(
        tel["X"].to_numpy(float), tel["Y"].to_numpy(float),
        tel["Time"].dt.total_seconds().to_numpy(),
        lap["Sector1Time"].total_seconds(), lap["Sector2Time"].total_seconds(),
    )


def main():
    cache_dir = os.path.join(OUTPUT_DIR, ".fastf1_cache")
    os.makedirs(cache_dir, exist_ok=True)
    fastf1.Cache.enable_cache(cache_dir)

    results, failed = {}, []
    for name, event_name in CIRCUIT_EVENTS.items():
        print(f"{name}...")
        try:
            s1, s2 = find_fractions(name, event_name)
            if not (0.1 < s1 < s2 < 0.95):
                print(f"  WARNING: odd values {s1:.3f}, {s2:.3f}, check this one")
            results[name] = [round(s1, 3), round(s2, 3)]
            print(f"  {results[name]}")
        except Exception as e:
            print(f"  FAILED: {e}")
            failed.append(name)

    print("\nPaste this into Utilities/config.py:\n")
    print("SECTOR_FRACTIONS = {")
    for name, (s1, s2) in results.items():
        print(f'    "{name}": [{s1}, {s2}],')
    print("}")
    if failed:
        print("\nFailed circuits:", ", ".join(failed))


if __name__ == "__main__":
    main()