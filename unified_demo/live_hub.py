"""Jetson service for live Pi telemetry, prediction, and Qwen operator questions."""
import argparse
import hashlib
import hmac
import json
import logging
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from mine_display import telemetry as t
from mine_display.pi import normalize_row, unique_fields
from .live_models import LiveModels, ROOT

PROFILES = {"hmi": t.HMI, "industrial": t.INDUSTRIAL}
SUMMARY = "Summarize the current node readings, model findings and missing data."
MAX_NODES = 128


def encode(data):
    return json.dumps(data, allow_nan=False, separators=(",", ":")).encode()


def load_assistant(model_path, ekg=None):
    # Do not make an underground session depend on remote embedding downloads.
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    from jetson_preflight import live_model_path
    model_path = live_model_path(ROOT, model_path)
    if not model_path.is_file():
        raise FileNotFoundError(f"GGUF missing at {model_path}")
    from reasoning_core.chat_assistant import MineSafetyChatAssistant
    assistant = MineSafetyChatAssistant(str(ROOT), model_path=model_path, ekg_json_path=ekg)
    if not ekg:
        # The repository graph contains demo history. A live site must opt in.
        assistant.core.ekg_json_path = ""
    runner = assistant.llm_runner
    if not runner.ensure_loaded():
        raise RuntimeError(runner.health()["load_error"] or "GGUF missing")
    assistant.live_gguf = model_path.name
    return assistant


class LiveHub:
    """One inference writer. No GGUF or retrieval work under a telemetry lock."""
    def __init__(self, models, assistant_factory, ttl_ms=6000, profiles=None, interval=30):
        self.models = models
        self.factory = assistant_factory
        self.ttl = ttl_ms
        self.profiles = profiles or {}
        self.interval = interval
        self.writer = threading.Lock()
        self.condition = threading.Condition()
        self.records = {}
        self.system = {}
        self.frames = {name: [] for name in PROFILES}
        self.analysis = {"state": "waiting"}
        self.question = None
        self.previous = None
        self.stop = False
        self.worker = threading.Thread(target=self._reason, name="gguf", daemon=True)
        self.worker.start()

    def close(self):
        with self.condition:
            self.stop = True
            self.condition.notify_all()

    def fresh(self, stamp):
        return stamp is not None and 0 <= time.time() * 1000 - stamp < self.ttl

    def _score(self, row, key, stamp):
        from .calibration import convert
        # Never accept a Pi prediction as a Jetson result.
        source = {k: row[k] for k in ("node_id", "tunnel_id", "timestamp", "readings",
                                      "levels", "alerts") if k in row}
        if not isinstance(source.get("readings"), dict) or not source["readings"]:
            raise ValueError("Missing readings")
        source["readings"] = dict(source["readings"])
        raw = source["readings"]
        for name in raw:
            if (name in t.CATALOG["Models"] or name in t.CATALOG["registry"] or
                    name in ("inference", "predictions", "co2_environment_anomaly") or
                    t.CANONICAL.get(name, name) in ("predicted_ppv", "velocity", "acceleration",
                                                    "steering_decision", "air_quality_score", "humidex")):
                raise ValueError("Send raw channels only")
        pair = row["tunnel_id"], row["node_id"]
        refs = self.profiles.get(pair, {})
        valid = t.make_frame(source, required=(), ttl_ms=self.ttl)["readings"]
        faults = convert(valid, refs)
        for name in faults:
            raw[name] = None
        derived = [k for k in valid if k in t.CHANNELS and k not in raw]
        for name in derived:
            raw[name] = valid[name]
        if "air_quality_ppm" in valid:
            raw["air_quality_ppm"] = valid["air_quality_ppm"]
        try:
            predictions, ran, failed = self.models.predict(key, stamp, valid)
            encode(predictions)
        except Exception:
            logging.exception("Tier 1 inference failed")
            predictions, ran, failed = {}, [], ["runtime"]
        source["predictions"] = predictions
        if failed or faults:
            notices = source.get("alerts")
            source["alerts"] = list(notices) if isinstance(notices, list) else []
            source["alerts"].append(dict(key="inference", severity="fault",
                                         title="Check models or raw inputs"))
        return source, ran, failed + faults

    def ingest(self, payload):
        """A single row updates one stream. An array or nodes wrapper replaces the set."""
        batch = isinstance(payload, list) or isinstance(payload, dict) and "nodes" in payload
        if not isinstance(payload, (dict, list)):
            raise ValueError("Expected node or batch")
        rows = payload if isinstance(payload, list) else payload.get("nodes", [payload])
        if not isinstance(rows, list) or not 1 <= len(rows) <= MAX_NODES:
            raise ValueError("Invalid node count")
        with self.writer:
            retired = [key for key, (stamp, *_) in self.records.items() if not self.fresh(stamp)]
            for key in retired:
                self.models.forget(key)
                del self.records[key]
            selected, rejected = {}, 0
            for row in rows:
                try:
                    row = normalize_row(row)
                    key = t.identity(row)["id"]
                    stamp = t.timestamp(row)
                    if not self.fresh(stamp):
                        raise ValueError("Expected current raw row")
                    if key not in selected or stamp > selected[key][0]:
                        selected[key] = (stamp, row)
                except t.INVALID:
                    rejected += 1
            if not selected or (not batch and len(self.records.keys() | selected.keys()) > MAX_NODES):
                raise ValueError("No eligible current samples or too many nodes")
            accepted = 0
            for key, (stamp, row) in selected.items():
                previous = self.records.get(key)
                if previous and stamp <= previous[0]:
                    if stamp == previous[0] and previous[1] == row:
                        accepted += 1  # Retry after a lost HTTP response.
                    else:
                        rejected += 1
                    continue
                try:
                    scored = self._score(row, key, stamp)
                    self.records[key] = (stamp, row, *scored)
                    accepted += 1
                except t.INVALID:
                    rejected += 1
            if not accepted:
                raise ValueError("Invalid or out-of-order sample")
            if batch:
                for key in self.records.keys() - selected.keys():
                    self.models.forget(key)
                    del self.records[key]
            supplied = payload.get("system") if batch and isinstance(payload, dict) else None
            if not batch:
                supplied = next(iter(selected.values()))[1].get("system")
            system = dict(supplied) if isinstance(supplied, dict) else {}
            if system:
                system.setdefault("timestamp", max(x[0] for x in selected.values()))
            elif not batch:
                system = self.system
            snapshot = {"nodes": [record[2] for record in self.records.values()], "system": system}
            frames = {}
            for profile, required in PROFILES.items():
                frame = t.snapshot(snapshot, required=required, ttl_ms=self.ttl)
                for node in frame["nodes"]:
                    if node["timestamp"]:
                        _, _, _, ran, failed = self.records[node["id"]]
                        node.update(ran=ran, failed=failed)
                        node["disagreements"] = []
                        for gas, channel in t.LEVEL_KEYS.items():
                            level = node["predictions"].get(gas + "_severity")
                            alert = next((a for a in node["alerts"] if a["key"] == channel), None)
                            if alert and level in (0, 1) and alert["severity"] in (
                                    ("warning", "danger", "critical") if level == 0 else ("critical",)):
                                node["disagreements"].append(channel)
                frames[profile] = frame["nodes"]
            with self.condition:
                self.frames, self.system = frames, frame["system"]
                self.condition.notify_all()
            return dict(accepted=accepted, rejected=rejected)

    def _current(self, profile):
        if profile == "combined":
            # The automatic assessment is shared across both displays.
            combined = []
            for hmi, industrial in zip(self._current("hmi"), self._current("industrial"), strict=True):
                if not hmi["timestamp"] or not industrial["timestamp"]:
                    combined.append(t.offline(hmi))
                    continue
                missing = sorted(set(hmi["missing"] + industrial["missing"]))
                source = industrial if industrial["missing"] else hmi
                combined.append(dict(source, missing=missing))
            return combined
        return [node if self.fresh(node["timestamp"]) else t.offline(node)
                for node in self.frames[profile]]

    def frame(self, profile):
        with self.condition:
            nodes = self._current(profile)
            system = self.system if self.fresh(self.system.get("timestamp")) else {}
            return dict(nodes=nodes, system=system, ttl_ms=self.ttl, source="jetson",
                        inference=True, installed=self.models.installed, controls=False,
                        assistant=dict(self.analysis))

    def ask(self, question, profile):
        if not isinstance(question, str) or not 1 <= len(question.strip()) <= 360 or profile not in PROFILES:
            raise ValueError("Invalid question")
        with self.condition:
            if not any(n["timestamp"] for n in self._current(profile)):
                raise ValueError("No current nodes")
            if self.question or self.analysis.get("asking"):
                raise ValueError("A question is pending")
            self.question = question.strip(), profile
            self.previous = self.analysis.pop("answer", self.previous)
            self.analysis["asking"] = True
            self.condition.notify_all()

    def _reason(self):
        assistant, last, next_due = None, None, 0
        while True:
            with self.condition:
                if self.stop:
                    return
                question, profile = self.question or (SUMMARY, "combined")
                nodes = self._current(profile)
                live = [n for n in nodes if n["timestamp"]]
                signature = [(n["id"], bool(n["timestamp"]), n.get("missing"), n.get("disagreements"),
                              [(a["key"], a["severity"]) for a in n["alerts"]]) for n in nodes]
                if not live:
                    if self.question:
                        self.question = None
                        self.analysis.update(state="expired", asking=False)
                    self.condition.wait()
                    continue
                # A missing model must not cause expensive repeated loads on each alarm change.
                if not self.question and time.monotonic() < next_due and (
                        signature == last or self.analysis["state"] == "unavailable"):
                    self.condition.wait(timeout=max(.1, next_due - time.monotonic()))
                    continue
                manual = self.question is not None
                self.question = None
                self.analysis.update(state="generating" if assistant else "loading")
                if not manual:
                    last = signature
                previous = self.previous
            try:
                if assistant is None:
                    assistant = self.factory()
                # Model initialization can take longer than one sample lifetime.
                with self.condition:
                    nodes = self._current(profile)
                    live = [n for n in nodes if n["timestamp"]]
                    if not live:
                        self.analysis.update(state="expired", asking=False)
                        continue
                    self.analysis["state"] = "generating"
                previous_turn = ""
                if manual and previous:
                    previous_turn = "Previous question (historical): " + previous["question"] + " " + previous["text"][:240]
                started = time.monotonic()
                text = assistant.chat_live(question, nodes, previous_turn)
                elapsed_ms = round((time.monotonic()-started)*1000)
                model = getattr(assistant, "live_gguf", None)
                if not isinstance(model, str):
                    model = None
                result = dict(question=question, text=text, model=model, elapsed_ms=elapsed_ms,
                              timestamp=min(n["timestamp"] for n in live),
                              generated_ms=int(time.time()*1000), samples=[[n["id"], n["timestamp"]] for n in live])
                with self.condition:
                    self.analysis["answer" if manual else "summary"] = result
                    self.analysis["state"] = "ready" if model else "test"
            except Exception:
                logging.exception("Jetson GGUF unavailable")
                with self.condition:
                    self.analysis["state"] = "unavailable"
            finally:
                with self.condition:
                    if manual:
                        self.analysis["asking"] = False
                    next_due = time.monotonic() + self.interval


class Handler(BaseHTTPRequestHandler):
    timeout = 8

    def log_request(self, *args):
        pass

    def reply(self, status, value, conditional=False):
        body = encode(value)
        tag = '"' + hashlib.sha256(body).hexdigest() + '"'
        if conditional and self.headers.get("If-None-Match") == tag:
            status, body = 304, b""
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Cache-Control", "no-store")
        self.send_header("ETag", tag)
        if status != 304:
            self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        try:
            self.wfile.write(body)
        except ConnectionError:
            # The Pi can drop a timed-out poll while the next sample is scored.
            self.close_connection = True

    def authorized(self):
        return hmac.compare_digest(self.headers.get("Authorization", "").encode(),
                                   b"Bearer " + self.server.token.encode())

    def do_GET(self):
        if not self.authorized():
            return self.reply(401, {"error": "Authentication required"})
        for profile in PROFILES:
            if self.path == f"/{profile}/frame.json":
                return self.reply(200, self.server.hub.frame(profile), True)
        self.reply(404, {})

    def do_POST(self):
        if not self.authorized():
            return self.reply(401, {"error": "Authentication required"})
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 1048576 or self.headers.get_content_type() != "application/json":
                return self.reply(400, {"error": "Expected JSON up to 1 MiB"})
            payload = json.loads(self.rfile.read(length), object_pairs_hook=unique_fields)
            if self.path == "/ingest":
                return self.reply(200, self.server.hub.ingest(payload))
            if self.path == "/ask":
                self.server.hub.ask(payload["question"], payload["profile"])
                return self.reply(202, {"status": "queued"})
            self.reply(404, {})
        except t.INVALID:
            self.reply(422, {"error": "Invalid, busy, missing or expired input"})


def main():
    from .calibration import load_profiles
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--model", default=os.getenv("FIELDMIND_GGUF"))
    parser.add_argument("--ekg", help="Verified site history in mine_graph.json format")
    parser.add_argument("--calibration", help="JSON list of location-specific R0 references")
    parser.add_argument("--ttl", type=int, default=6, choices=range(2, 61), metavar="SECONDS")
    args = parser.parse_args()
    token = os.environ.get("FIELDMIND_TOKEN", "")
    if len(token) < 24 or not token.isascii() or not token.isprintable():
        parser.error("Set FIELDMIND_TOKEN to a private random token of at least 24 ASCII characters")
    if args.ekg and not os.path.isfile(args.ekg):
        parser.error("--ekg file missing")
    profiles = load_profiles(args.calibration)
    # Only advertise a listening socket after the sensor models are ready.
    models = LiveModels()
    with ThreadingHTTPServer((args.host, args.port), Handler) as server:
        server.token = token
        server.hub = LiveHub(models, lambda: load_assistant(args.model, args.ekg), args.ttl*1000, profiles)
        print(f"Jetson live API listening on {args.host}:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        finally:
            server.hub.close()


if __name__ == "__main__":
    main()
