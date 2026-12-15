"""Watch the local Pi display API without submitting readings or interrupting chat."""
import argparse
import http.client
import json
import time


class Monitor:
    def __init__(self, require_complete=False):
        self.complete = require_complete
        self.started = int(time.time() * 1000)
        self.first = {}
        self.last = {}
        self.ran = set()
        self.missing = set()
        self.model = None
        self.generation_ms = None
        self.last_generated = 0
        self.state = None

    def observe(self, frame):
        if frame.get("source") != "jetson" or not frame.get("nodes"):
            raise ValueError("Waiting for Jetson nodes")
        ai = frame["assistant"]
        self.state = ai["state"]
        summary = ai.get("summary", {})
        now = time.time() * 1000
        seen = set()
        for node in frame["nodes"]:
            name, key, stamp = node["location"], node["id"], node["timestamp"]
            seen.add(key)
            if not stamp or not 0 <= now - stamp < frame["ttl_ms"]:
                raise ValueError(f"{name} stale, offline or clock mismatch")
            if stamp < self.last.get(key, 0):
                raise ValueError(f"{name} time moved backwards")
            self.first.setdefault(key, stamp)
            self.last[key] = stamp
            self.missing.update(node["missing"])
            if node["failed"] or not node["ran"]:
                raise ValueError(f"{name} failed models or insufficient inputs: {node['failed']}")
            if self.complete and node["missing"]:
                raise ValueError(f"{name} missing {node['missing']}")
            self.ran.update(node["ran"])
        generated = summary.get("generated_ms", 0)
        if (summary.get("text") and summary.get("model") and generated >= self.started
                and self.state != "test" and generated > self.last_generated):
            samples = dict(summary.get("samples", []))
            if samples.keys() == seen and all(
                    self.first[key] <= samples[key] <= self.last[key] for key in seen):
                self.model = summary["model"]
                self.generation_ms = summary["elapsed_ms"]
                self.last_generated = generated
        if self.first.keys() - seen:
            raise ValueError("A previously observed node disappeared")

    def result(self):
        if not self.first or any(self.last[key] <= start for key, start in self.first.items()):
            raise ValueError("Need at least two distinct timestamps per node")
        if not self.model or self.state in ("unavailable", "expired", "test"):
            raise ValueError(f"No new successful GGUF assessment during check, state={self.state}")
        if time.time() * 1000 - self.last_generated > 180000:
            raise ValueError("No successful GGUF assessment in the last three minutes")
        return (f"{len(self.first)} updating nodes, {self.model} assessment in "
                f"{self.generation_ms} ms, models={sorted(self.ran)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--seconds", type=int, default=120)
    parser.add_argument("--require-complete", action="store_true")
    args = parser.parse_args()
    if args.seconds < 2:
        parser.error("Use at least two seconds")
    monitor = Monitor(args.require_complete)
    deadline = time.monotonic() + args.seconds
    try:
        while time.monotonic() < deadline:
            conn = http.client.HTTPConnection("127.0.0.1", args.port, timeout=4)
            try:
                conn.request("GET", "/frame.json")
                response = conn.getresponse()
                if response.status != 200:
                    raise ValueError(f"Display HTTP {response.status}")
                monitor.observe(json.loads(response.read()))
            finally:
                conn.close()
            time.sleep(1)
        print(monitor.result())
    except (ValueError, OSError, KeyError, http.client.HTTPException) as exc:
        parser.exit(1, f"Check failed: {exc}\n")
    finally:
        if monitor.missing:
            print("Missing channels during check:", sorted(monitor.missing))


if __name__ == "__main__":
    main()
