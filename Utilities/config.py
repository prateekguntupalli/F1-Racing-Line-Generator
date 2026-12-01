CIRCUITS = [
    "COTA", "abu_dhabi", "azerbaijan", "bahrain", "barcelona", "budapest",
    "interlagos", "jeddah", "las_vegas", "melbourne", "mexico", "miami",
    "monaco", "montreal", "monza", "qatar", "silverstone", "singapore",
    "spa_francorchamps", "spielberg", "suzuka", "zandvoort",
]

LAP_TYPES = ("flying", "standing_start")
LAP_TYPE_LABELS = {"flying": "Flying lap", "standing_start": "Standing start"}

# Sector boundaries as fractions of the lap distance, e.g. {"silverstone": [0.31, 0.72]}
SECTOR_FRACTIONS = {
    "COTA": [0.301, 0.713],
    "abu_dhabi": [0.23, 0.675],
    "azerbaijan": [0.338, 0.674],
    "bahrain": [0.33, 0.736],
    "barcelona": [0.346, 0.728],
    "budapest": [0.397, 0.748],
    "interlagos": [0.291, 0.738],
    "jeddah": [0.339, 0.672],
    "las_vegas": [0.271, 0.545],
    "melbourne": [0.331, 0.6],
    "mexico": [0.448, 0.793],
    "miami": [0.335, 0.682],
    "monaco": [0.318, 0.741],
    "montreal": [0.247, 0.569],
    "monza": [0.329, 0.644],
    "qatar": [0.387, 0.681],
    "silverstone": [0.311, 0.727],
    "singapore": [0.331, 0.699],
    "spa_francorchamps": [0.324, 0.725],
    "spielberg": [0.281, 0.676],
    "suzuka": [0.377, 0.812],
    "zandvoort": [0.349, 0.693],
}

# Slider labels and real units. Each slider is linear between the model's min and max.
from Vehicle import car_model as _cm

_HP_PER_W = 0.00134102
_Q300     = (300 / 3.6) ** 2   # v^2 at 300 km/h, turns k_df and k_drag into forces

CAR_PARAM_LABELS = {
    "power":     "Engine power",
    "braking":   "Braking strength",
    "downforce": "Downforce at 300 km/h",
    "drag":      "Drag at 300 km/h",
}
CAR_PARAM_UNITS = {  # unit, value at 0, value at 1, decimals
    "power":     ("hp", _cm.POWER_MIN_W * _HP_PER_W, _cm.POWER_MAX_W * _HP_PER_W, 0),
    "braking":   ("% of grip", _cm.BRAKE_MIN * 100, _cm.BRAKE_MAX * 100, 0),
    "downforce": ("kN", _cm.DOWNFORCE_MIN * _Q300 / 1000, _cm.DOWNFORCE_MAX * _Q300 / 1000, 1),
    "drag":      ("kN", _cm.DRAG_MIN * _Q300 / 1000, _cm.DRAG_MAX * _Q300 / 1000, 1),
}


def format_car_param(key: str, norm: float) -> str:
    unit, lo, hi, decimals = CAR_PARAM_UNITS[key]
    return f"{lo + norm * (hi - lo):.{decimals}f} {unit}"


# 2026 F1 style: 768 kg minimum weight, about 750 kW (ICE ~400 kW + MGU-K 350 kW), low-drag straight mode
DEFAULT_CAR = {"power": 0.722, "braking": 0.7, "downforce": 0.6, "drag": 0.11, "mass_kg": 768.0}

# Tyre temperature readout. Heuristic estimate only, not a physical tyre model.
# Heating is scaled per lap so the lap-average sits at the target for that weather.
TYRE_SAMPLES     = 600
TYRE_COOL_PER_S  = 0.1
TYRE_AMBIENT_C     = {"sunny": 35.0, "dry": 28.0, "damp": 20.0, "wet": 15.0, "heavy_rain": 12.0}
TYRE_TARGET_MEAN_C = {"sunny": 105.0, "dry": 95.0, "damp": 75.0, "wet": 60.0, "heavy_rain": 50.0}
TYRE_MAX_OVER_TARGET_C = 30.0
TYRE_COLD_BELOW_C  = 70.0
TYRE_HOT_ABOVE_C   = 115.0

# Optimizer settings used by the UI's Optimize button
OPTIMIZER_POINTS           = 100
OPTIMIZER_MAX_ITER         = 500
OPTIMIZER_GUESS_ITERATIONS = 200