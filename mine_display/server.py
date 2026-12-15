"""Loopback transport shared by the two mine displays."""
import argparse
import hashlib
import json
import os
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer as HTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from .gas_models import FEATURES, GasModels, artifact
from .telemetry import CATALOG, CHANNELS, INVALID, TTL_MS, numeric, offline, snapshot

HERE = Path(__file__).resolve().parent
FILES = {"index.html": "text/html", "display.css": "text/css",
         **{name + ".js": "text/javascript" for name in ("icons", "catalog", "display", "sources", "feed")}}


class ThreadingHTTPServer(HTTPServer):
    """Keep just the latest snapshot. Serialize inference across clients."""
    models = commands = None

    def __init__(self, *args, **kwargs):
        self.lock = threading.Lock()
        self.raw = None
        self.last_seen = {}
        super().__init__(*args, **kwargs)

    def current(self, required, commands):
        with self.lock:
            # Even same-size replacements on coarse filesystems must be detected.
            raw = self.snapshot.read_bytes()
            now = time.time() * 1000
            if raw == self.raw and self.created <= now < self.expires:
                return self.frame, self.body, self.tag
            frame = snapshot(json.loads(raw), self.models, required=required)
            frame["controls"] = bool(commands)
            # Recheck after potentially slow inference, including for calibration.
            now = time.time() * 1000
            self.last_seen = {k: v for k, v in self.last_seen.items() if now - v < TTL_MS}
            expires = float("inf")
            for i, node in enumerate(frame["nodes"]):
                stamp = node["timestamp"]
                if stamp is None:
                    continue
                if not 0 <= now - stamp < TTL_MS or stamp < self.last_seen.get(node["id"], 0):
                    frame["nodes"][i] = offline(node)
                    continue
                self.last_seen[node["id"]] = stamp
                expires = min(expires, stamp + TTL_MS)
            system = frame["system"]
            if not 0 <= now - system.get("timestamp", 0) < TTL_MS:
                system.clear()
            elif system:
                expires = min(expires, system["timestamp"] + TTL_MS)
            body = json.dumps(frame, allow_nan=False, separators=(",", ":")).encode()
            self.tag = '"' + hashlib.sha256(body).hexdigest() + '"'
            self.created, self.expires = now, expires
            self.raw, self.frame, self.body = raw, frame, body
            return frame, body, self.tag


class DisplayHandler(BaseHTTPRequestHandler):
    @property
    def commands(self):
        return self.server.commands if self.allow_commands else None

    def current(self):
        return self.server.current(self.required, self.commands)

    def log_request(self, code="-", size="-"):
        # Avoid continuous access-log writes on a kiosk.
        if self.path != "/frame.json":
            super().log_request(code, size)

    def do_POST(self):
        # Only a local, explicitly configured controller can collect requests.
        outbox = self.commands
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
                node = next((n for n in self.current()[0]["nodes"] if n["id"] == request["node"]), None)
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
                _, body, tag = self.current()
                if tag == self.headers.get("If-None-Match"):
                    self.send_response(304)
                    self.send_header("ETag", tag)
                    self.end_headers()
                else:
                    self.send_body(body, "application/json", tag=tag)
            except INVALID:
                self.send_json({"error": "No current snapshot"}, 503)
        elif name.startswith("commands/") and self.commands:
            token = name.split("/", 1)[1]
            try:
                if uuid.UUID(token).hex != token:
                    raise ValueError
                result = self.commands / (token + ".result.json")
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
            directory = HERE if name in ("catalog.js", "feed.js") else self.directory
            body = (directory / name).read_bytes()
            if name == "index.html":
                body = body.replace(b'data-feed=""', b'data-feed="/frame.json"')
                # Offline demos use sources.js. A served display never needs synthetic data.
                body = body.replace(b'  <script defer src="sources.js"></script>', b'')
                if self.commands:
                    body = body.replace(b'<html ', b'<html data-commands ')
            self.send_body(body, FILES[name])
        else:
            self.send_error(404)

    def send_body(self, body, mime, status=200, tag=None):
        self.send_response(status)
        if tag:
            self.send_header("ETag", tag)
        self.send_header("Content-Type", mime + "; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def main(handler):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path, help="One record, array, or nodes object")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--models", action="store_true", help="Score complete inputs with local gas models")
    parser.set_defaults(commands=None)
    if handler.allow_commands:
        parser.add_argument("--commands", type=Path, help="Existing private directory watched by the site controller")
    args = parser.parse_args()
    if args.commands and not args.commands.is_dir():
        parser.error("--commands must point to an existing directory")
    if args.models and not all(artifact(name).is_file() for name in FEATURES):
        parser.error("--models requires the full repository with the local gas model files")
    with ThreadingHTTPServer(("127.0.0.1", args.port), handler) as server:
        server.snapshot = args.snapshot
        server.commands = args.commands
        server.models = GasModels(CATALOG["registry"]) if args.models else None
        print(f"Open http://127.0.0.1:{server.server_port}/")
        server.serve_forever()
