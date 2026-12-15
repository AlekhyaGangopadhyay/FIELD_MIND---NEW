"""Stateful Jetson inference with the unified demo's models and measured inputs."""
import logging
import math
import statistics
from collections import deque
from datetime import datetime
from pathlib import Path

from mine_display.gas_models import GasModels, FEATURES
from mine_display.telemetry import CATALOG, US_KEYS, numeric

ROOT = Path(__file__).resolve().parents[1]
BLAST = ("offset", "max_charge", "total_charge", "num_holes", "detonator_code",
         "trid_12", "trid_13", "trid_14", "gx", "gy", "gelev", "sx", "sy", "selev")
PPV = BLAST + ("scaled_distance_usbm", "scaled_distance_langefors", "elevation_diff")
DIRECTIONS = ("SD_front", "SD_left", "SD_right", "SD_back")


def complete(data, keys):
    return all(numeric(data.get(k)) for k in keys)


def environment(history, stamp, raw):
    """Match temperature_humidity/src/preprocess.py and the saved feature order."""
    t, h = raw["temp"], raw["humidity"]
    co2 = raw.get("MG811_CO2_ppm")
    history.append((t, h, co2))
    vapor = 6.11 * math.exp(5417.753 * (1/273.16 - 1/(273.15 + t))) * h / 100
    interactions = [t*h, t/(h + 1e-5), t + (5/9)*(vapor - 10)]
    stats = []
    for series in zip(*history):
        for size in (5, 30):
            samples = [v for v in series[-size:] if numeric(v)]
            if samples:
                stats.extend([statistics.mean(samples), statistics.stdev(samples) if len(samples) > 1 else 0])
    iot = [t, h, *interactions, *stats[:2], *stats[4:6]]
    occupancy = None
    if complete(raw, ("Light", "HumidityRatio", "MG811_CO2_ppm")):
        dt = datetime.fromtimestamp(stamp / 1000)
        occupancy = [t, h, raw["Light"], co2, raw["HumidityRatio"], dt.hour,
                     dt.weekday(), *interactions, t*co2, *stats]
    uci = [*iot, co2, *stats[8:10], t*co2] if numeric(co2) else None
    return iot, occupancy, uci


class LiveModels:
    def __init__(self):
        from atr_activation.detector_wrappers import Tier1Monitor
        self.gas = GasModels(CATALOG["registry"])
        self.monitor = Tier1Monitor(str(ROOT), load_gas=False)
        self.monitor._load_single_model("env_uci", ROOT / "temperature_humidity/models/isolation_forest_uci.joblib")
        self.windows = {}
        self.installed = list(self.gas.models) + list(self.monitor.models) + ["shock", "wall_motion"]

    def forget(self, key):
        self.windows.pop(key, None)
        self.monitor.displacement_model.history.pop(key, None)

    def predict(self, key, stamp, raw):
        outputs, failed = self.gas.predict(raw)
        ran = [name for name, fields in FEATURES.items()
               if complete(raw, fields) and name not in failed]
        monitor = self.monitor

        def run(name, predict):
            try:
                values = predict()
                if not values or any(isinstance(v, float) and not math.isfinite(v) for v in values.values()):
                    raise ValueError("No usable result")
                outputs.update(values)
                ran.append(name)
            except Exception:
                logging.exception("Jetson model failed: %s", name)
                failed.append(name)

        def score(name, vector, output, convert=int):
            def predict():
                value = monitor.models[name].predict([vector])[0]
                return {output: convert(value)}
            run(name, predict)

        if complete(raw, ("temp", "humidity")):
            try:
                iot, occupancy, uci = environment(self.windows.setdefault(key, deque(maxlen=30)), stamp, raw)
                outputs["humidex"] = iot[4]
                score("env_iforest", iot, "anomaly_detected", lambda value: int(value == -1))
                if uci is not None:
                    score("env_uci", uci, "co2_environment_anomaly", lambda value: int(value == -1))
                if occupancy is not None:
                    score("env_occupancy", occupancy, "occupancy_state")
            except (ArithmeticError, ValueError):
                failed.append("environment")
        else:
            self.windows.pop(key, None)
        supplied = [raw.get(f"occupancy_features[{i}]") for i in range(1, 24)]
        if "occupancy_state" not in outputs and all(map(numeric, supplied)):
            score("env_occupancy", supplied, "occupancy_state")

        if "vibration_pulses" in raw:
            run("shock", lambda: monitor.vibration_monitor.evaluate(raw["vibration_pulses"]))
        motion = monitor.displacement_model
        if "ultrasonic_distance" in raw:
            motion.add_reading(raw["ultrasonic_distance"], stamp / 1000, key)
            if len(motion.history[key]) >= 2:
                run("wall_motion", lambda: motion.evaluate(key))
                if len(motion.history[key]) < 3:
                    outputs.pop("acceleration", None)
                    outputs.pop("collapse_imminent", None)
        else:
            motion.history.pop(key, None)
        if complete(raw, BLAST):
            score("vib_classifier", [raw[k] for k in BLAST], "vibration_hazard")
        if complete(raw, PPV):
            score("vib_regressor", [raw[k] for k in PPV], "predicted_ppv", math.exp)

        # An incomplete larger array must not silently switch to a different model.
        if any(k in raw for k in US_KEYS):
            fields = US_KEYS
        elif any(k in raw for k in DIRECTIONS[2:]):
            fields = DIRECTIONS
        else:
            fields = DIRECTIONS[:2]
        if complete(raw, fields) and all(raw[k] >= 0 for k in fields):
            size = len(fields)
            run(f"ultra_{size}", lambda: monitor.evaluate_ultrasonic(raw, config_type=size))
            if "min_distance" not in raw:
                outputs["min_distance"] = min(raw[k] for k in fields)
        return outputs, ran, failed
