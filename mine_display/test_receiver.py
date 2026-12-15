"""Exercise the real Pi entry point over a Linux pseudo-terminal and local HTTP."""
import json
import os
import queue
import subprocess
import sys
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class MonitorTest(unittest.TestCase):
    def test_requires_updates_and_new_generation(self):
        from .check_jetson import Monitor
        monitor = Monitor()
        node = dict(location="Test", id="A", timestamp=monitor.started-50, missing=["temp"],
                    failed=[], ran=["severity_co"])
        frame = dict(source="jetson", nodes=[node], assistant=dict(state="unavailable"), ttl_ms=6000)
        monitor.observe(frame)
        with self.assertRaisesRegex(ValueError, "two distinct"):
            monitor.result()
        node["timestamp"] += 10
        monitor.observe(frame)
        with self.assertRaisesRegex(ValueError, "GGUF"):
            monitor.result()
        frame["assistant"] = dict(state="ready", summary=dict(text="Test", generated_ms=monitor.started))
        monitor.observe(frame)
        with self.assertRaisesRegex(ValueError, "GGUF"):
            monitor.result()
        frame["assistant"]["summary"].update(model="test.gguf", elapsed_ms=400,
                                             samples=[["B", node["timestamp"]]])
        monitor.observe(frame)
        with self.assertRaisesRegex(ValueError, "GGUF"):
            monitor.result()
        frame["assistant"]["summary"]["samples"] = [["A", node["timestamp"]]]
        frame["assistant"]["state"] = "test"
        monitor.observe(frame)
        with self.assertRaisesRegex(ValueError, "GGUF"):
            monitor.result()
        frame["assistant"]["state"] = "ready"
        monitor.observe(frame)
        self.assertIn("test.gguf assessment in 400 ms", monitor.result())
        self.assertIn("severity_co", monitor.result())
        with self.assertRaisesRegex(ValueError, "missing"):
            Monitor(True).observe(frame)
        node["timestamp"] = None
        with self.assertRaisesRegex(ValueError, "stale"):
            monitor.observe(frame)


@unittest.skipUnless(sys.platform.startswith("linux"), "Linux tty required")
class USBTest(unittest.TestCase):
    def test_receiver_process(self):
        import pty
        import termios
        received = queue.Queue()
        token = "receiver-test-only"

        class Sink(BaseHTTPRequestHandler):
            def do_POST(self):
                data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                received.put((self.path, self.headers.get("Authorization"), data))
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b'{"accepted":1}')

        with ThreadingHTTPServer(("127.0.0.1",0), Sink) as server:
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            self.addCleanup(server.shutdown)
            master, slave = pty.openpty()
            self.addCleanup(os.close, master)
            self.addCleanup(os.close, slave)
            url = f"http://127.0.0.1:{server.server_port}"
            proc = subprocess.Popen([sys.executable, "-B", "-S", "-m", "mine_display.pi",
                                     "--jetson", url, "--display", "none", "--serial", os.ttyname(slave),
                                     "--baud", "115200", "--timezone", "Asia/Kolkata",
                                     "--tunnel", "East", "--node", "Test"],
                                    env=dict(os.environ, FIELDMIND_TOKEN=token))
            try:
                deadline = time.monotonic()+5
                while termios.tcgetattr(slave)[3] != 0:
                    self.assertIsNone(proc.poll())
                    self.assertLess(time.monotonic(), deadline)
                    time.sleep(.02)
                self.assertEqual(termios.tcgetattr(slave)[4], termios.B115200)
                os.write(master, b"bad packet\nData @ 16:55:46 20/03/23 | air_quality:160 | smoke:774 | ")
                os.write(master, b"alcohol:25 | flamable_gas:4062 | h2:4921 | flame:122 | t:27.1 | h:76.5\r\n")
                path, auth, row = received.get(timeout=4)
                self.assertEqual(path, "/ingest")
                self.assertEqual(auth, "Bearer " + token)
                self.assertEqual(row["timestamp"], "2023-03-20T16:55:46+05:30")
                self.assertEqual(row["readings"]["MQ136_raw"], 4921)
                self.assertNotIn("H2_ppm", row["readings"])
                before = time.time()
                os.write(master, b'{"node_id":"N2","readings":{"CH4_ppm":500},"lora_rssi_dbm":-71}\n')
                _, _, row = received.get(timeout=4)
                self.assertGreaterEqual(row["timestamp"], before)
                self.assertEqual(row["node_id"], "N2")
                self.assertEqual(row["system"]["lora_rssi_dbm"], -71)
            finally:
                proc.terminate()
                proc.wait(timeout=5)
                server.shutdown()
