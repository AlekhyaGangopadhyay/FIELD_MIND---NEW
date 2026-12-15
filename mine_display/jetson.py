"""Standard-library client shared by the Pi forwarder and the loopback displays."""
import http.client
import json
import logging
import os
from urllib.parse import urlsplit


class Jetson:
    def __init__(self, url, token=None):
        self.url = urlsplit(url)
        if (self.url.scheme not in ("http", "https") or not self.url.hostname
                or self.url.username or self.url.path not in ("", "/") or self.url.query or self.url.fragment):
            raise ValueError("Expected http(s)://host:port")
        self.token = token or os.environ.get("FIELDMIND_TOKEN")
        if not self.token:
            raise ValueError("Set FIELDMIND_TOKEN to the shared Jetson API token")

    def request(self, path, body=None, tag=None):
        cls = http.client.HTTPSConnection if self.url.scheme == "https" else http.client.HTTPConnection
        conn = cls(self.url.hostname, self.url.port, timeout=5 if path == "/ingest" else 2)
        headers = {"Authorization": "Bearer " + self.token, "Content-Type": "application/json"}
        if tag:
            headers["If-None-Match"] = tag
        try:
            conn.request("POST" if body is not None else "GET", path, body=body, headers=headers)
            res = conn.getresponse()
            return res.status, res.read(), res.getheader("ETag")
        except http.client.HTTPException as exc:
            raise OSError("Jetson connection interrupted") from exc
        finally:
            conn.close()

    def submit(self, payload):
        body = json.dumps(payload, allow_nan=False, separators=(",", ":")).encode()
        status, data, _ = self.request("/ingest", body)
        if status != 200:
            raise ValueError(f"Jetson HTTP {status}: {data[:160]!r}")
        result = json.loads(data)
        if result.get("rejected"):
            logging.warning("Jetson rejected %d rows from this snapshot", result["rejected"])
        return result
