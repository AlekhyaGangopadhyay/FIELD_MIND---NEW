"""Part 1 ADC conversion on Jetson using explicit per-node reference measurements."""
import json
from pathlib import Path

from gas_sensors.data.ingest_mine_part1 import CALIBRATION_PARAMS, GATES
from mine_display.telemetry import numeric

CHANNEL = {"flamable_gas": "MQ4_CH4_ppm", "MQ136_raw": "MQ136_H2S_ppm",
           "MQ7_raw": "MQ7_CO_ppm", "smoke": "MQ2_Smoke_ppm", "alcohol": "MQ3_Alcohol_ppm"}


def load_profiles(path):
    profiles = {}
    if path:
        for item in json.loads(Path(path).read_text(encoding="utf8")):
            pair = item["tunnel_id"], item["node_id"]
            refs = item["r0_kohm"]
            if pair in profiles or not refs or any(
                    k not in CALIBRATION_PARAMS or not numeric(v) or v <= 0 for k, v in refs.items()):
                raise ValueError("Invalid or duplicate Part 1 calibration profile")
            profiles[pair] = refs
    return profiles


def convert(raw, refs):
    """Match ingest_mine_part1.clean without fitting a baseline from a live stream."""
    faults = []
    # Part 1 labels t and h have narrower UART corruption gates than generic sensors.
    for key, canonical in (("t", "temp"), ("h", "humidity")):
        if key not in raw:
            continue
        value = raw[key]
        lo, hi = GATES[key]
        if not numeric(value) or not lo <= value <= hi:
            faults.append(key)
            raw.pop(key)
            if raw.get(canonical) == value:
                raw.pop(canonical, None)
    for key in CALIBRATION_PARAMS:
        if key not in raw:
            continue
        value = raw[key]
        lo, hi = GATES[key]
        if not numeric(value) or not lo < value < hi:
            faults.append(key)
            raw.pop(key)
            continue
        if key not in refs or not numeric(raw.get("temp")) or not numeric(raw.get("humidity")):
            continue
        params = CALIBRATION_PARAMS[key]
        cf = min(5, max(.1, 1 - .005*(raw["temp"]-20) - .002*(raw["humidity"]-65)))
        volts = value / 1000 if params["is_mv"] else value * 5 / 1023
        if not 0 < volts < 5:
            faults.append(key)
            continue
        rs = params["RL"] * (5 - volts) / volts
        ppm = params["a"] * (rs / cf / refs[key]) ** params["b"]
        raw.setdefault(CHANNEL.get(key, params["out_col"]), ppm)
    return faults
