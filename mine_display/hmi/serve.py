"""Loopback display for a single observation or a snapshot of all mine nodes."""
import argparse
import os
import uuid
import json
import math
import sys
import time
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "faiss_rag"))
from safety_evaluator import SafetyProtocolEvaluator
if __package__:
    from .gas_models import GasModels, GASES, MULTI, REGISTRY, artifact
else:
    from gas_models import GasModels, GASES, MULTI, REGISTRY, artifact

FILES = {"index.html": "text/html", "display.css": "text/css",
         **{name + ".js": "text/javascript" for name in ("icons", "catalog", "display", "sources")}}
CATALOG = json.loads((HERE / "catalog.js").read_text(encoding="utf8").split("const catalog = ")[1].strip().rstrip(";"))
CHANNELS = {**CATALOG["Gases"], **CATALOG["Mine"]}
REQUIRED = ("MQ4_CH4_ppm", "MQ7_CO_ppm", "O2_pct", "temp", "air_velocity_mps")
ALIASES = {
    "O2_pct": ("oxygen_pct", "o2_pct", "O2_percent", "oxygen_percent"),
    "air_velocity_mps": ("air_speed_mps", "air_velocity", "air_velocity_ms", "airflow_mps"),
    "MQ4_CH4_ppm": ("CH4_ppm", "ch4_ppm", "methane_ppm"),
    "MQ7_CO_ppm": ("CO_ppm", "co_ppm", "carbon_monoxide_ppm"),
    "MG811_CO2_ppm": ("CO2_ppm", "co2_ppm"),
    "MQ136_H2S_ppm": ("H2S_ppm", "h2s_ppm", "Sensor3[ppm]"),
    "MQ135_NH3_ppm": ("NH3_ppm", "NH3", "nh3_ppm"),
    "MQ2_LPG_ppm": ("LPG_ppm", "lpg_ppm"),
    "MQ135_NOx_ppm": ("NOx_ppm", "nox_ppm"),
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
    tunnel, node = row["tunnel_id"], row["node_id"]
    if not all(isinstance(s, str) and s.strip() for s in (tunnel, node)):
        raise ValueError("Missing location")
    location = node if node.startswith(tunnel + "_") else f"{tunnel} · {node}"
    return dict(id=json.dumps([tunnel, node]), tunnel=tunnel, name=node, location=location)


def timestamp(row):
    stamp = datetime.fromisoformat(row["timestamp"].replace("Z", "+00:00"))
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


def make_frame(row, models=None):
    info = identity(row)
    stamp = timestamp(row)
    if not 0 <= time.time() * 1000 - stamp < 6000:
        raise ValueError("No current sample")
    raw = row["readings"]
    predictions = row.get("predictions", {})
    if not isinstance(raw, dict) or not isinstance(predictions, dict):
        raise ValueError("Expected dictionaries")
    source = dict(flatten(raw))
    outputs = dict(flatten(predictions))
    for key in CHANNELS:
        if key not in source and key in outputs:
            source[key] = outputs.pop(key)
    for key, aliases in ALIASES.items():
        if key not in source:
            for alias in aliases:
                if alias in source:
                    source[key] = source[alias]
                    break
    if isinstance(raw.get("mq4_features"), list) and len(raw["mq4_features"]) == 128:
        source.update({f"feature_{i}": v for i, v in enumerate(raw["mq4_features"], 1) if numeric(v)})
    valid, missing = {}, []
    for key, value in source.items():
        if key in CHANNELS and key != "steering_decision":
            signed = key in ("temp", "velocity", "acceleration", "humidex")
            if not numeric(value) or (value < 0 and not signed) or (key in ("humidity", "O2_pct") and value > 100):
                missing.append(key)
                continue
        valid[key] = value
    missing.extend(k for k in REQUIRED if k not in source)
    local, failed = models.predict(valid) if models else ({}, [])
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
    extras = dict(flatten({k: v for k, v in row.items() if k not in
                           ("node_id", "tunnel_id", "readings", "timestamp", "predictions", "alerts", "levels")}))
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
    report = SafetyProtocolEvaluator().assess(valid, merged)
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
    if valid.get("temp", 20) < 5:
        add("warning", "temp")
    if valid.get("humidity", 50) < 15:
        add("warning", "humidity")
    for signals in (valid, outputs, local):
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
    for key, level in row.get("levels", {}).items():
        add(level_for(level), key)
    for i, item in enumerate(row.get("alerts", [])):
        add(level_for(item.get("severity")), str(item.get("key") or f"alert_{i}"),
            item.get("title") or item.get("metric") or item.get("reason"))
    for key in ("status", "severity", "device_state", "overall_status"):
        if key in row:
            level = level_for(row[key])
            if level and not any(a["severity"] == level for a in alerts.values()):
                add(level, "system", "Node assessment")
    rated = [CANONICAL.get(k,k) for k in row.get("levels", {})]
    return dict(**info, timestamp=stamp, readings=valid, predictions=merged, extra=extras, rated=rated,
                missing=missing, failed=failed, local=list(local),
                alerts=sorted(alerts.values(), key=lambda a: PRIORITY.index(a["severity"])))


INVALID = (OSError, ValueError, TypeError, KeyError, AttributeError, OverflowError)


def snapshot(payload, models=None):
    """Select the latest record independently for each tunnel/node pair."""
    rows = payload.get("nodes", [payload]) if isinstance(payload, dict) else payload
    if not isinstance(rows, list) or not rows:
        raise ValueError("No nodes")
    latest = {}
    for i, row in enumerate(rows):
        try:
            info = identity(row)
        except INVALID:
            info = identity(dict(tunnel_id="Unknown", node_id=f"Record {i + 1}"))
        try:
            stamp = timestamp(row)
        except INVALID:
            stamp = -1
        if info["id"] not in latest or stamp >= latest[info["id"]][0]:
            latest[info["id"]] = (stamp, info, row)
    nodes = []
    for _, info, row in latest.values():
        try:
            nodes.append(make_frame(row, models))
        except INVALID:
            nodes.append(dict(**info, timestamp=None, readings={}, predictions={}, alerts=[
                dict(severity="fault", key="connection", title="No current data")]))
    system = payload.get("system", {}) if isinstance(payload, dict) else {}
    health = {}
    if isinstance(system, dict):
        for key in ("battery_pct", "mesh_pct", "lora_rssi_dbm"):
            value = system.get(key)
            if numeric(value) and (key.endswith("_dbm") or 0 <= value <= 100):
                health[key] = value
        if system.get("health") in ("ok","fault","degraded"):
            health["health"] = system["health"]
        try:
            health["timestamp"] = timestamp(system) if "timestamp" in system else max(n["timestamp"] or 0 for n in nodes)
        except INVALID:
            health.clear()
    return dict(nodes=nodes, system=health, inference=models is not None,
                installed=[key for key in REGISTRY if artifact(key).is_file()])


class DisplayHandler(BaseHTTPRequestHandler):
    def current(self):
        payload = json.loads(self.server.snapshot.read_text(encoding="utf-8-sig"))
        return snapshot(payload, self.server.models)

    def do_POST(self):
        # Only a local, explicitly configured controller can collect requests.
        outbox = self.server.commands
        origin = f"http://127.0.0.1:{self.server.server_port}"
        if (self.path != "/commands" or not outbox or self.headers.get("Origin") != origin
                or self.headers.get_content_type() != "application/json"):
            self.send_error(403)
            return
        try:
            length = int(self.headers["Content-Length"])
            if not 0 < length <= 4096:
                raise ValueError
            request = json.loads(self.rfile.read(length))
            command = {"action": request["action"], "id": uuid.uuid4().hex,
                       "created_ms": int(time.time()*1000)}
            if command["action"] == "calibrate":
                key = request["key"]
                node = next((n for n in self.current()["nodes"] if n["id"] == request["node"]), None)
                if not node or not node["timestamp"] or key not in CHANNELS or not numeric(node["readings"].get(key)):
                    raise ValueError
                command.update(tunnel_id=node["tunnel"], node_id=node["name"], key=key,
                               sample_ms=node["timestamp"], reading=node["readings"][key])
            elif command["action"] != "sos":
                raise ValueError
            target = outbox / (command["id"] + ".json")
            tmp = target.with_suffix(".tmp")
            with tmp.open("x", encoding="utf8") as handle:
                json.dump(command, handle, allow_nan=False)
                handle.flush()
                os.fsync(handle.fileno())
            tmp.replace(target)
        except INVALID:
            self.send_error(503, "Request was not queued")
            return
        self.send_json({"id": command["id"], "status":"queued"}, 202)

    def send_json(self, data, status=200):
        self.send_body(json.dumps(data, allow_nan=False).encode(), "application/json", status)

    def do_GET(self):
        name = urlsplit(self.path).path[1:] or "index.html"
        if name == "frame.json":
            try:
                data = self.current()
                data["controls"] = bool(self.server.commands)
                self.send_json(data)
            except INVALID:
                self.send_error(503, "No current snapshot")
        elif name.startswith("commands/") and self.server.commands:
            token = name.split("/", 1)[1]
            try:
                if uuid.UUID(token).hex != token:
                    raise ValueError
                result = self.server.commands / (token + ".result.json")
                if not result.exists():
                    self.send_json({"id":token,"status":"unconfirmed"})
                    return
                status = json.loads(result.read_text(encoding="utf8"))["status"]
                if status not in ("delivered", "completed", "failed"):
                    raise ValueError
                self.send_json({"id":token, "status":status})
            except INVALID:
                self.send_error(503)
        elif name in FILES:
            body = (HERE / name).read_bytes()
            if name == "index.html":
                body = body.replace(b'data-feed=""', b'data-feed="/frame.json"')
                if self.server.commands:
                    body = body.replace(b'<html ', b'<html data-commands ')
            self.send_body(body, FILES[name])
        else:
            self.send_error(404)

    def send_body(self, body, mime, status=200):
        self.send_response(status)
        self.send_header("Content-Type", mime + "; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path, help="One record, array, or nodes object")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--models", action="store_true", help="Score complete inputs with local gas models")
    parser.add_argument("--commands", type=Path, help="Existing private directory watched by the site controller")
    args = parser.parse_args()
    if args.commands and not args.commands.is_dir():
        parser.error("--commands must point to an existing directory")
    with ThreadingHTTPServer(("127.0.0.1", args.port), DisplayHandler) as server:
        server.snapshot = args.snapshot
        server.commands = args.commands
        server.models = GasModels(CATALOG["registry"]) if args.models else None
        print(f"Open http://127.0.0.1:{server.server_port}/")
        server.serve_forever()
