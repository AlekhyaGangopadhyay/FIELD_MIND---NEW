"""Forward USB serial, newline JSON or atomic raw snapshots to unified_demo.live_hub."""
import argparse
import json
import logging
import math
import queue
import re
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from .jetson import Jetson

MAX_LINE = 65536
LABELS = {"h2": "MQ136_raw", "flame": "MQ7_raw", "flammable_gas": "flamable_gas"}
RADIO = ("battery_pct", "mesh_pct", "lora_rssi_dbm", "health")


def unique_fields(pairs):
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("Duplicate JSON field")
    return fields


def normalize_labels(raw):
    for alias, target in LABELS.items():
        if alias in raw:
            if target in raw:
                raise ValueError("Duplicate raw sensor field")
            raw[target] = raw.pop(alias)


def parse_line(line, tunnel=None, node=None, zone=None, received=None):
    """Parse one complete radio receiver line. Never refresh a transmitted timestamp."""
    line = line.strip()
    if not line or len(line) > MAX_LINE:
        raise ValueError("Empty or oversized record")
    if line.startswith("{"):
        fields = json.loads(line, object_pairs_hook=unique_fields)
        if not isinstance(fields, dict):
            raise ValueError("Expected JSON object")
    else:
        fields = {}
        if line.startswith("Data @"):
            stamp = re.match(r"Data @\s*(\d\d:\d\d:\d\d \d\d/\d\d/\d\d)\s*[,|\t]\s*", line)
            if not stamp or zone is None:
                raise ValueError("Expected Data @ HH:MM:SS DD/MM/YY and --timezone")
            fields["timestamp"] = datetime.strptime(stamp[1], "%H:%M:%S %d/%m/%y").replace(tzinfo=zone).isoformat()
            line = line[stamp.end():]
        for pair in re.split(r"[,|\t]", line):
            name, sep, value = pair.strip().partition(":")
            name, value = name.strip(), value.strip()
            if not sep or not value or not re.fullmatch(r"[\w.\[\]%]+", name) or name in fields:
                raise ValueError("Malformed or duplicate serial field")
            if name not in ("node_id", "tunnel_id", "segment_id", "name", "health", "timestamp"):
                value = float(value)
                if not math.isfinite(value):
                    raise ValueError("Non-finite serial field")
            elif name == "timestamp" and re.fullmatch(r"\d+(\.\d+)?", value):
                value = float(value)
            fields[name] = value
    fields.setdefault("timestamp", time.time() if received is None else received)
    return normalize_row(fields, tunnel, node)


def normalize_row(record, tunnel=None, node=None):
    """Accept either the multi-node demo or display envelope, without inventing time."""
    if not isinstance(record, dict) or "timestamp" not in record:
        raise ValueError("Missing acquisition timestamp")
    fields = dict(record)
    row = dict(timestamp=fields.pop("timestamp"))
    for key, alias, fallback in (("node_id", "name", node), ("tunnel_id", "segment_id", tunnel)):
        if key in fields and alias in fields and fields[key] != fields[alias]:
            raise ValueError("Conflicting location fields")
        row[key] = fields.pop(key, fields.pop(alias, fallback))
    if not all(isinstance(x, str) and x.strip() for x in (row["tunnel_id"], row["node_id"])):
        raise ValueError("Missing location, supply --tunnel and --node for an unlabelled receiver")
    system = fields.pop("system", {})
    if not isinstance(system, dict):
        raise ValueError("Expected system object")
    for key in RADIO:
        if key in fields:
            system[key] = fields.pop(key)
    for key in ("levels", "alerts"):
        if key in fields:
            row[key] = fields.pop(key)
    if "predictions" in fields or "inference" in fields:
        raise ValueError("Receiver must supply measurements only")
    raw = fields.pop("readings", fields)
    if raw is not fields and fields:
        raise ValueError("Place all sensor fields inside readings")
    if not isinstance(raw, dict) or not raw:
        raise ValueError("Missing readings")
    row["readings"] = dict(raw)
    normalize_labels(row["readings"])
    if system:
        row["system"] = system
    return row


def serial_port(device, baud):
    """Linux USB CDC or USB-to-UART, 8 data bits, no parity, one stop bit."""
    import termios
    if device == "auto":
        ports = sorted(Path("/dev").glob("ttyACM*")) + sorted(Path("/dev").glob("ttyUSB*"))
        if len(ports) != 1:
            raise OSError("Expected one ttyACM/ttyUSB receiver. Set --serial to its exact path")
        device = ports[0]
    speed = getattr(termios, f"B{baud}", None)
    if not speed:
        raise ValueError("Unsupported baud rate")
    stream = open(device, "rb", buffering=4096)
    try:
        attrs = termios.tcgetattr(stream)
        attrs[:6] = [0, 0, termios.CS8 | termios.CREAD | termios.CLOCAL, 0, speed, speed]
        attrs[6][termios.VMIN], attrs[6][termios.VTIME] = 1, 0
        termios.tcsetattr(stream, termios.TCSAFLUSH, attrs)
        return stream
    except termios.error as exc:
        stream.close()
        raise OSError("USB serial configuration failed") from exc
    except Exception:
        stream.close()
        raise


def forward_lines(client, args):
    import contextlib
    pending = queue.Queue(maxsize=64)

    def send():
        while True:
            item = pending.get()
            try:
                try:
                    client.submit(item)
                except OSError:
                    # Retry with the original timestamp only while no newer data is waiting.
                    if not pending.empty():
                        raise
                    time.sleep(.25)
                    client.submit(item)
            except (OSError, ValueError) as exc:
                logging.warning("Sample not acknowledged: %s", exc)
            finally:
                pending.task_done()

    threading.Thread(target=send, daemon=True).start()
    while True:
        try:
            source = serial_port(args.serial, args.baud) if args.serial else contextlib.nullcontext(sys.stdin.buffer)
            with source as lines:
                while True:
                    line = lines.readline(MAX_LINE + 1)
                    if not line:
                        if args.serial:
                            raise OSError("Receiver disconnected")
                        pending.join()
                        return
                    if len(line) > MAX_LINE:
                        while line and not line.endswith(b"\n"):
                            line = lines.readline(MAX_LINE + 1)
                        logging.warning("Discarded oversized packet")
                        continue
                    try:
                        row = parse_line(line.decode("utf8"), args.tunnel, args.node, args.timezone)
                        if pending.full():
                            try:
                                pending.get_nowait()
                                pending.task_done()
                                logging.warning("Backlog full, discarded oldest sample")
                            except queue.Empty:
                                pass
                        pending.put_nowait(row)
                    except (ValueError, RecursionError) as exc:
                        logging.warning("Invalid receiver record: %s", exc)
        except OSError as exc:
            if not args.serial:
                raise
            logging.warning("USB receiver: %s. Retrying in two seconds", exc)
            time.sleep(2)


def forward_file(client, path):
    last = None
    while True:
        try:
            with path.open("rb") as stream:
                raw = stream.read(1048577)
            if len(raw) > 1048576:
                raise ValueError("Snapshot exceeds 1 MiB")
            if raw != last:
                client.submit(json.loads(raw, object_pairs_hook=unique_fields))
                last = raw
            time.sleep(.2)
        except (OSError, ValueError, RecursionError) as exc:
            logging.warning("Snapshot not acknowledged: %s", exc)
            time.sleep(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jetson", required=True, help="Jetson API base URL")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--serial", help="Linux USB serial device or auto")
    source.add_argument("--stdin", action="store_true", help="Read one receiver record per line")
    source.add_argument("--file", type=Path, help="Watch an atomic JSON snapshot")
    parser.add_argument("--baud", type=int)
    parser.add_argument("--timezone", type=ZoneInfo, help="Device clock zone for Data @ records")
    parser.add_argument("--tunnel")
    parser.add_argument("--node")
    parser.add_argument("--display", choices=["hmi", "industrial", "none"], default="hmi")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    if args.serial and not args.baud:
        parser.error("--serial requires --baud from your receiver")
    client = Jetson(args.jetson)
    if args.display != "none":
        from .server import ThreadingHTTPServer
        if args.display == "hmi":
            from .hmi.serve import DisplayHandler
        else:
            from .industrial.serve import DisplayHandler
        server = ThreadingHTTPServer(("127.0.0.1", args.port), DisplayHandler)
        server.jetson = client
        threading.Thread(target=server.serve_forever, daemon=True).start()
        print(f"Open http://127.0.0.1:{server.server_port}/", flush=True)
    if args.file:
        forward_file(client, args.file)
    else:
        forward_lines(client, args)


if __name__ == "__main__":
    main()
