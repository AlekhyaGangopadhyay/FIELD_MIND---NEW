"""FIELD-MIND adapters for both displays. No ML runtime on the default path."""
import json
import math
import sys
import time
from datetime import datetime
from pathlib import Path

from .gas_models import GASES, MULTI, REGISTRY, artifact

HERE = Path(__file__).resolve().parent
# Import only the deterministic evaluator. faiss_rag.__init__ loads the RAG stack.
sys.path.insert(0, str(HERE.parent / "faiss_rag"))
from safety_evaluator import SafetyProtocolEvaluator

CATALOG = json.loads((HERE / "catalog.js").read_text(encoding="utf8").split("const catalog = ")[1].strip().rstrip(";"))
CHANNELS = {**CATALOG["Gases"], **CATALOG["Mine"]}
HMI = ("MQ4_CH4_ppm", "MQ7_CO_ppm", "O2_pct", "temp", "air_velocity_mps")
INDUSTRIAL = ("MQ4_CH4_ppm", "MQ7_CO_ppm", "PM25_Dust_ugm3", "temp", "humidity",
              "vibration_pulses", "min_distance")
INSTALLED = [key for key in REGISTRY if artifact(key).is_file()]
TTL_MS = 6000
ALIASES = {
    "O2_pct": ("oxygen_pct", "o2_pct", "O2_percent", "oxygen_percent"),
    "air_velocity_mps": ("air_speed_mps", "air_velocity", "air_velocity_ms", "airflow_mps"),
    "MQ4_CH4_ppm": ("CH4_ppm", "ch4_ppm", "methane_ppm"),
    "MQ7_CO_ppm": ("CO_ppm", "co_ppm", "carbon_monoxide_ppm"),
    "MG811_CO2_ppm": ("CO2_ppm", "co2_ppm"),
    "MQ136_H2S_ppm": ("H2S_ppm", "h2s_ppm", "Sensor3[ppm]"),
    "MQ135_NH3_ppm": ("NH3_ppm", "NH3", "nh3_ppm"),
    "MQ2_LPG_ppm": ("LPG_ppm", "lpg_ppm"),
    "MQ135_NOx_ppm": ("NOx_ppm", "nox_ppm", "no2_ppm"),
    "MQ3_Benzene_ppm": ("C6H6_ppm", "benzene_ppm"),
    "H2_ppm": ("h2_ppm",), "CNG_ppm": ("cng_ppm",),
    "PM25_Dust_ugm3": ("dust_ug_m3", "PM2.5"),
    "temp": ("Temp_C", "temperature", "temperature_c", "Temperature[C]", "t"),
    "humidity": ("Humidity_pct", "humidity_pct", "relative_humidity", "Humidity[%]", "h"),
    "min_distance": ("minimum_distance_m", "distance_m"),
    "predicted_ppv": ("PPV", "ppv"),
}
CANONICAL = {alias: name for name, aliases in ALIASES.items() for alias in aliases}
CANONICAL.update({name: target for name, target in CATALOG["registry"].items()
                  if name not in CATALOG["Models"] and name != "multi_gas_detector"})
CHECK_KEYS = {
    "methane (CH4)": MULTI[0], "carbon monoxide (CO)": MULTI[1],
    "LPG/CNG": MULTI[6], "NOx/NO2": "MQ135_NOx_ppm", "temperature": "temp",
    "relative humidity": "humidity", "SW-420 vibration pulses": "vibration_pulses",
    "minimum clearance": "min_distance", "PPV": "predicted_ppv",
    "wall displacement": "ultrasonic_distance", "smoke/fire alarm": "smoke_alarm",
    "isolation-forest anomaly": "anomaly_detected",
}
# Additional warning/critical bands from model_registry.json and multi_node_safety_hub.
BANDS = {
    "MQ2_CO_ppm": (25, 50), "MQ135_CO2_ppm": (1000, 4000),
    "MQ7_CO_ppm": (25, 50), "MG811_CO2_ppm": (1000, 4000), "H2_ppm": (4000, 20000),
    "MQ136_H2S_ppm": (10, 20), "MQ135_NH3_ppm": (25, None),
    "PM25_Dust_ugm3": (50, None), "vibration_pulses": (10, 50)
}
LEVEL_KEYS = {**dict(zip(("ch4", "co", "co2", "h2", "h2s"), MULTI)), "shock": "vibration_pulses"}
FLAGS = {
    "nh3_hazard": MULTI[5], "co2_hazard": MULTI[2], "smoke_env_hazard": "smoke_env_hazard",
    "shock_alert": "vibration_pulses", "vibration_hazard": "predicted_ppv",
    "proximity_alert": "min_distance", "collapse_imminent": "ultrasonic_distance",
    "smoke_alarm": "smoke_alarm", "anomaly_detected": "anomaly_detected",
    "co2_environment_anomaly": "co2_environment_anomaly",
    "hardware_anomaly": "hardware_anomaly", "sensor_fault": "sensor_fault",
    "coherence_anomaly": "coherence_anomaly", "part1_warmup": "part1_warmup",
    "blockage_detected": "blockage_detected", "hazard_alert": "hazard_alert",
    "gas_hazard_lpg_cng": "gas_hazard_lpg_cng", "gas_hazard_co_nox_c6h6": "gas_hazard_co_nox_c6h6",
    **{gas + "_hazard": key for gas, key in LEVEL_KEYS.items()},
}
PRIORITY = ("critical", "danger", "fault", "warning", "review")
STATUS = {"critical": "critical", "emergency": "critical", "danger": "danger", "dangerous": "danger",
          "4": "critical", "3": "danger", "2": "warning", "1": None,
          "warning": "warning", "high": "danger", "medium": "warning", "fault": "fault",
          "review_model_disagreement": "review", "review": "review",
          "safe": None, "ok": None, "low": None, "normal": None, "idle": None, "active_reasoning": "review"}


def identity(row):
    tunnel = row.get("tunnel_id", row.get("segment_id"))
    node = row.get("node_id", row.get("name"))
    if not all(isinstance(s, str) and s.strip() for s in (tunnel, node)):
        raise ValueError("Missing location")
    location = node if node.startswith(tunnel + "_") else f"{tunnel} · {node}"
    return dict(id=json.dumps([tunnel, node]), tunnel=tunnel, name=node, location=location)


def timestamp(row):
    value = row["timestamp"]
    if numeric(value):
        # AgentBase.step uses Unix seconds. Also accept Unix milliseconds.
        return int(value if value >= 1e12 else value * 1000)
    stamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if stamp.tzinfo is None:
        raise ValueError("Timestamp requires timezone")
    return int(stamp.timestamp() * 1000)


def flatten(data, prefix=""):
    """Expose extra telemetry, including arrays, without dropping new sensor keys."""
    for name, value in data.items():
        key = prefix + name
        if isinstance(value, dict):
            yield from flatten(value, key + ".")
        elif isinstance(value, list):
            for index, item in enumerate(value, 1):
                yield from flatten({f"{key}[{index}]": item})
        else:
            yield key, None if isinstance(value, float) and not math.isfinite(value) else value


def numeric(value):
    return type(value) in (int, float) and math.isfinite(value)


def level_for(value):
    return STATUS.get(str(value).strip().lower().removeprefix("severity."), "fault")


METADATA = {"node_id", "tunnel_id", "name", "segment_id", "timestamp", "readings",
            "predictions", "inference", "alerts", "levels", "system"}
BOOLEAN_KEYS = FLAGS.keys() | {"methane_hazard", "co_nox_hazard", "lpg_hazard",
                             "sharp_turn_required", "collision_risk"}
US_KEYS = tuple(f"US{i}" for i in range(1, 25))


def unpack(row):
    # The hub emits flat segment/name rows. Agent features can be clamped or
    # default-filled, so keep them as diagnostics and use actual measurements.
    raw = row.get("readings")
    flat = "readings" not in row and "segment_id" in row and "name" in row
    if flat:
        raw = {k: v for k, v in row.items() if k not in METADATA}
    elif "readings" not in row and "inference" in row:
        raw = {}
    if not isinstance(raw, dict):
        raise ValueError("Expected a readings dictionary")
    source = dict(flatten(raw))
    problems = set()
    outputs = {}
    for field in ("inference", "predictions"):
        values = row.get(field, {})
        if not isinstance(values, dict):
            problems.add(field)
            continue
        for key, value in flatten(values):
            if field == "inference" and key in ("ultrasonic_distance", "vibration_pulses", "min_distance"):
                outputs["agent." + key] = value
                continue
            if key in outputs and outputs[key] != value:
                problems.add(key)
                outputs["agent." + key] = outputs[key]
            outputs[key] = value
    # Measured values take precedence. Never use unvalidated predictions as
    # fallback measurements, including when an invalid primary was removed.
    for key, aliases in ALIASES.items():
        for alias in aliases:
            if alias in source:
                source.setdefault(key, source[alias])
                if source[key] != source[alias]:
                    problems.add(key)
    for key in CHANNELS:
        if key in outputs:
            value = outputs.pop(key)
            if key in source:
                if value != source[key]:
                    outputs["reported." + key] = value
                    problems.add(key)
            elif key in ("predicted_ppv", "air_quality_score", "steering_decision",
                         "velocity", "acceleration", "humidex", "min_distance",
                         "vibration_pulses", "ultrasonic_distance"):
                source[key] = value
            else:
                outputs["reported." + key] = value
    # Agent ultrasonic arrays use metres. Derive only from a complete set.
    if all(key in source for key in US_KEYS):
        distances = [source[key] for key in US_KEYS]
        if all(numeric(v) and v >= 0 for v in distances):
            source.setdefault("min_distance", min(distances))
        else:
            problems.add("ultrasonic array")
    if "mq4_features" in raw:
        vector = raw["mq4_features"]
        if isinstance(vector, list) and len(vector) == 128 and all(map(numeric, vector)):
            for i, value in enumerate(vector, 1):
                source.pop(f"mq4_features[{i}]")
                source[f"feature_{i}"] = value
        else:
            problems.add("mq4_features")
    extras = {} if flat else dict(flatten({k: v for k, v in row.items() if k not in METADATA}))
    # Extra producer fields must not bypass channel validation in the UI.
    for key in extras.keys() & CHANNELS.keys():
        extras["extra." + key] = extras.pop(key)
    return source, outputs, extras, problems


def make_frame(row, models=None, *, required=HMI, ttl_ms=TTL_MS):
    info = identity(row)
    stamp = timestamp(row)
    if not 0 <= time.time() * 1000 - stamp < ttl_ms:
        raise ValueError("No current sample")
    source, outputs, extras, problems = unpack(row)
    valid, missing = {}, []
    for key, value in source.items():
        if key in CHANNELS and key != "steering_decision":
            signed = key in ("temp", "velocity", "acceleration", "humidex")
            if not numeric(value) or (value < 0 and not signed) or (key in ("humidity", "O2_pct") and value > 100):
                missing.append(key)
                continue
        valid[key] = value
    missing.extend(k for k in required if k not in source)
    local, failed = {}, []
    if models:
        try:
            local, failed = models.predict(valid)
        except Exception:
            # A model runtime failure must not hide the underlying measurements.
            failed = ["runtime"]
    # The evaluator uses truthiness for some structural flags. In particular
    # the strings "0" and "false" must never trigger a collapse or shock alarm.
    for field in (valid, outputs):
        for key in field.keys() & BOOLEAN_KEYS:
            flag = str(field[key]).strip().lower()
            if flag in ("false", "0", "0.0", "true", "1", "1.0"):
                field[key] = int(flag in ("true", "1", "1.0"))
            else:
                problems.add(key)
                field[key] = None
    for alias, key in CANONICAL.items():
        if alias in outputs and key not in CHANNELS:
            outputs.setdefault(key, outputs[alias])
    for gas in GASES:
        if gas + "_active" in outputs:
            outputs.setdefault("multigas_" + gas, outputs[gas + "_active"])
    # Preserve disagreements so the stronger result always reaches the operator.
    merged = {**local, **outputs}
    for key, value in local.items():
        if key in outputs and outputs[key] != value:
            merged["local." + key] = value
    alerts = {}

    def add(level, key, title=None):
        if level is None:
            return
        key = CANONICAL.get(key, key)
        if key in alerts and PRIORITY.index(alerts[key]["severity"]) <= PRIORITY.index(level):
            return
        spec = CHANNELS.get(key) or CATALOG["Models"].get(key)
        name = spec[0] if spec else key.replace("_", " ")
        alerts[key] = dict(severity=level, title=str(title or name), key=key)

    if missing:
        add("fault", "missing", "Missing or invalid readings")
    if failed:
        add("fault", "inference", "Model error")
    # Do not allow an invalid alias to bypass validation in the evaluator.
    inputs = {k: v for k, v in valid.items() if k in CHANNELS}
    signals = dict(merged)
    for key in ("velocity", "steering_decision"):
        if key in inputs:
            signals[key] = inputs[key]
    report = SafetyProtocolEvaluator().assess(inputs, signals)
    for check in report.checks:
        key = CHECK_KEYS.get(check.metric, check.metric)
        if check.severity in ("CRITICAL", "WARNING"):
            add(check.severity.lower(), key, "Collapse risk" if key == "ultrasonic_distance"
                and check.severity == "CRITICAL" else None)
        elif check.status in ("MODEL_MISS", "MODEL_ALERT"):
            add("review", key, "Check " + check.metric)
    for key, (warn, critical) in BANDS.items():
        v = valid.get(key)
        if v is not None and v >= warn:
            add("critical" if critical is not None and v >= critical else "warning", key)
    if valid.get("MQ2_CH4_ppm", 0) > 1000:
        add("critical" if valid["MQ2_CH4_ppm"] >= 5000 else "warning", "MQ2_CH4_ppm")
    if valid.get("velocity", 0) < -0.01 and "ultrasonic_distance" not in valid:
        add("warning", "velocity")
    if valid.get("temp", 20) < 5:
        add("warning", "temp")
    if valid.get("humidity", 50) < 15:
        add("warning", "humidity")
    # Preserve differing agent and upstream model alarms as independent signals.
    agent = {key[6:]: val for key, val in outputs.items() if key.startswith("agent.")}
    for signals in (valid, outputs, local, agent):
        if not signals:
            continue
        for gas, target in LEVEL_KEYS.items():
            for key in (gas + "_level", gas + "_severity", "severity_" + gas, gas + "_severity_dl_best"):
                if key not in signals:
                    continue
                level = str(signals[key]).lower()
                if level in ("2", "2.0", "l3"):
                    add("critical", target)
                elif level in ("1", "1.0", "l2"):
                    add("warning", target)
                elif level not in ("0", "0.0", "l1"):
                    add(STATUS.get(level, "fault"), target)
        for key, target in FLAGS.items():
            if signals.get(key) in (True, 1, "1", "true", "True"):
                severity = {"collapse_imminent": "critical", "sensor_fault": "fault",
                            "hardware_anomaly": "review", "part1_warmup": "review",
                            "coherence_anomaly": "review"}.get(key, "warning")
                add(severity, target, "Collapse risk" if key == "collapse_imminent" else None)
        for key, val in signals.items():
            if key.endswith("_over_tlv") and val in (1, True, "1"):
                add("warning", LEVEL_KEYS.get(key.split("_")[0], key))
            if key in ("device_state", "status", "severity", "overall_status", "new_state"):
                add(level_for(val), "system", "System alert")
            elif key.endswith("_status") or (key.endswith("_severity") and key[:-9] not in LEVEL_KEYS):
                add(level_for(val), key.removesuffix("_status").removesuffix("_severity"))
            elif key in ("methane_hazard", "co_nox_hazard", "lpg_hazard") and val in (True, 1, "1"):
                # These legacy fields can also come from the presence detector.
                target = {"methane_hazard": MULTI[0], "co_nox_hazard": MULTI[1], "lpg_hazard": MULTI[6]}[key]
                add("review", target, "Check " + CHANNELS[target][0])
    levels = row.get("levels", {})
    if not isinstance(levels, dict):
        problems.add("levels")
        levels = {}
    for key, level in levels.items():
        add(level_for(level), key)
    notices = row.get("alerts", [])
    if not isinstance(notices, list):
        problems.add("alerts")
        notices = []
    for i, item in enumerate(notices):
        if not isinstance(item, dict):
            problems.add("alerts")
            continue
        add(level_for(item.get("severity")), str(item.get("key") or f"alert_{i}"),
            item.get("title") or item.get("metric") or item.get("reason"))
    for key in ("status", "severity", "device_state", "overall_status"):
        if key in row:
            level = level_for(row[key])
            if level and not any(a["severity"] == level for a in alerts.values()):
                add(level, "system", "Node assessment")
    action = row.get("action")
    if isinstance(action, str) and action.startswith("ALERT:"):
        add(level_for(action[6:]), "agent", row.get("agent") or "Agent alert")
    if problems:
        add("fault", "format", "Invalid or conflicting data")
        extras["invalid_fields"] = ", ".join(sorted(problems))
    rated = [CANONICAL.get(k, k) for k in levels]
    return dict(**info, timestamp=stamp, readings=valid, predictions=merged, extra=extras, rated=rated,
                missing=missing, failed=failed, local=list(local),
                alerts=sorted(alerts.values(), key=lambda a: PRIORITY.index(a["severity"])))


INVALID = (OSError, ValueError, TypeError, KeyError, AttributeError, OverflowError, RecursionError)


def offline(info):
    location = {k: info[k] for k in ("id", "name", "tunnel", "location")}
    return dict(**location, timestamp=None, readings={}, predictions={}, alerts=[
        dict(severity="fault", key="connection", title="No current data")])


def snapshot(payload, models=None, *, required=HMI, ttl_ms=TTL_MS):
    """Select the latest record independently for each tunnel/node pair."""
    rows = payload.get("nodes", [payload]) if isinstance(payload, dict) else payload
    if not isinstance(rows, list) or not rows:
        raise ValueError("No nodes")
    now = time.time() * 1000
    latest = {}
    for i, row in enumerate(rows):
        try:
            info = identity(row)
        except INVALID:
            info = identity(dict(tunnel_id="Unknown", node_id=f"Record {i + 1}"))
        try:
            stamp = timestamp(row)
            if stamp > now:
                stamp = -1
        except INVALID:
            stamp = -1
        if info["id"] not in latest or stamp >= latest[info["id"]][0]:
            latest[info["id"]] = (stamp, info, row)
    nodes = []
    for stamp, info, row in latest.values():
        try:
            if stamp < 0:
                raise ValueError("Invalid or future timestamp")
            nodes.append(make_frame(row, models, required=required, ttl_ms=ttl_ms))
        except INVALID:
            nodes.append(offline(info))
    system = payload.get("system", {}) if isinstance(payload, dict) else {}
    health = {}
    if isinstance(system, dict) and system:
        for key in ("battery_pct", "mesh_pct", "lora_rssi_dbm"):
            value = system.get(key)
            if numeric(value) and (key.endswith("_dbm") or 0 <= value <= 100):
                health[key] = value
        if system.get("health") in ("ok","fault","degraded"):
            health["health"] = system["health"]
        try:
            stamp = timestamp(system) if "timestamp" in system else max(n["timestamp"] or 0 for n in nodes)
            if not 0 <= now - stamp < ttl_ms:
                raise ValueError("No current system data")
            health["timestamp"] = stamp
        except INVALID:
            health.clear()
    return dict(nodes=nodes, system=health, inference=models is not None,
                installed=INSTALLED)
