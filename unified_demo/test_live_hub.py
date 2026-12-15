"""Pi wire format, Jetson processing, and both loopback display servers."""
import json
import os
import threading
import time
import unittest
from datetime import timezone
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
from unittest.mock import Mock, patch

from mine_display.hmi.serve import DisplayHandler as HMI
from mine_display.industrial.serve import DisplayHandler as Industrial
from mine_display.jetson import Jetson
from mine_display.pi import parse_line
from mine_display.server import ThreadingHTTPServer as DisplayServer
from .calibration import convert
from .live_hub import Handler, LiveHub, LiveModels, ROOT

TOKEN = "test-only-local-integration"
LINE = ("Data @ 16:55:46 20/03/23 | air_quality:160.00 | smoke:774.00 | alcohol:25.00 | "
        "flamable_gas:4062.00 | h2:4921.00 | flame:122.00 | t:27.10 | h:76.50")


def wait_for(test, timeout=4):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if test():
            return
        time.sleep(.02)
    raise AssertionError("Timed out waiting for " + repr(test))


def row(stamp=None, node="N"):
    readings = dict(temp=21, humidity=60, MQ4_CH4_ppm=6000, MQ7_CO_ppm=5, O2_pct=21,
                    air_velocity_mps=1.4, PM25_Dust_ugm3=3, vibration_pulses=1,
                    ultrasonic_distance=2, min_distance=2)
    return dict(timestamp=stamp or time.time(), node_id=node, tunnel_id="A", readings=readings)


class LiveTests(unittest.TestCase):
    def setUp(self):
        self.models = Mock(installed=["severity_ch4"])
        self.models.predict.return_value = ({"ch4_severity": 0}, ["severity_ch4"], [])
        self.assistant = Mock()
        self.assistant.chat_live.return_value = "Test response"
        self.hub = LiveHub(self.models, lambda: self.assistant)
        self.addCleanup(self.hub.close)

    def serve(self, server):
        threading.Thread(target=server.serve_forever, args=(.02,), daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        return "http://127.0.0.1:" + str(server.server_port)

    def test_receiver(self):
        node = parse_line(LINE, "A", "B", timezone.utc)
        self.assertEqual(node["timestamp"], "2023-03-20T16:55:46+00:00")
        self.assertEqual(node["readings"]["MQ136_raw"], 4921)
        self.assertEqual(node["readings"]["MQ7_raw"], 122)
        self.assertEqual(parse_line(LINE.replace(" | ", "\t"), "A", "B", timezone.utc), node)
        for bad in ('{"t":21,"t":22}', '{"readings":{"t":21},"h":45}', '{"t":21,"predictions":{}}'):
            with self.assertRaises(ValueError):
                parse_line(bad, "A", "B")
        with self.assertRaises(ValueError):
            self.hub.ingest(node)
        for text in (LINE + LINE, "t:1,t:2", "t:NaN", "x:broken", "t:3 | broken", "{}"):
            with self.subTest(line=text), self.assertRaises(ValueError):
                parse_line(text, "A", "B", timezone.utc)
        data = parse_line("t:22,h:56,node_id:12,lora_rssi_dbm:-74", "A")
        self.assertEqual(data["system"]["lora_rssi_dbm"], -74)
        self.assertEqual(parse_line(json.dumps(node)), node)
        self.hub.ingest(data)
        self.assertEqual(self.hub.frame("hmi")["nodes"][0]["readings"]["temp"], 22)

    def test_multi_node_demo_rows_keep_identity_on_every_transport(self):
        now = time.time()
        old = dict(segment_id="TUNNEL_A1", name="Node 1 (Working Face)", timestamp=now,
                   MQ4_CH4_ppm=12500, temp=28, humidity=65, dust_ug_m3=45)
        second = dict(old, segment_id="TUNNEL_B2", MQ4_CH4_ppm=450)
        line = parse_line(json.dumps(old), "fallback", "default")
        self.assertEqual(line["node_id"], old["name"])
        self.assertEqual(line["tunnel_id"], "TUNNEL_A1")
        self.hub.ingest(old)
        self.hub.ingest([line, second])
        self.assertEqual(self.models.predict.call_count, 2)
        a, b = self.hub.frame("industrial")["nodes"]
        self.assertEqual((a["tunnel"], b["tunnel"]), ("TUNNEL_A1", "TUNNEL_B2"))
        self.assertEqual(a["readings"]["PM25_Dust_ugm3"], 45)
        self.assertEqual(b["readings"]["MQ4_CH4_ppm"], 450)
        with self.assertRaises(ValueError):
            self.hub.ingest(dict(old, node_id="another"))
        with self.assertRaises(ValueError):
            self.hub.ingest(dict(old, predictions={"ch4_severity": 2}))
        with self.assertRaises(ValueError):
            self.hub.ingest(dict(name="no timestamp", segment_id="A", temp=30))

    def test_raw_file_aliases_and_corruption(self):
        raw = row()
        raw["readings"] = dict(t=210, h=75, h2=3700, flame=100, smoke=4500)
        self.hub.ingest({"nodes": [raw]})
        node = self.hub.frame("industrial")["nodes"][0]
        self.assertIn("temp", node["missing"])
        self.assertEqual(node["readings"]["MQ7_raw"], 100)
        self.assertEqual(node["readings"]["MQ136_raw"], 3700)
        self.assertCountEqual(node["failed"], ["t", "smoke"])
        self.assertNotIn("temp", self.models.predict.call_args.args[2])

    def test_calibration_must_be_explicit(self):
        raw = dict(temp=20, humidity=65, MQ7_raw=511.5)
        convert(raw, {})
        self.assertNotIn("MQ7_CO_ppm", raw)
        convert(raw, {"MQ7_raw": 10})
        self.assertAlmostEqual(raw["MQ7_CO_ppm"], 99.04)
        raw["MQ7_CO_ppm"] = 7
        convert(raw, {"MQ7_raw": 10})
        self.assertEqual(raw["MQ7_CO_ppm"], 7)

    def test_turns_are_independent_of_scoring(self):
        release = threading.Event()
        self.addCleanup(release.set)
        self.assistant.chat_live.side_effect = lambda *args: release.wait(5) and "Summary"
        now = time.time() - 1
        a, b = row(now), row(now, "B")
        self.hub.ingest([a,b])
        wait_for(lambda: self.assistant.chat_live.called)
        self.hub.ingest(a)
        self.assertEqual(self.models.predict.call_count, 2)
        newer = row(now + .1)
        newer["readings"]["temp"] = 24
        self.hub.ingest(newer)
        with self.assertRaises(ValueError):
            self.hub.ingest(a)
        frame = self.hub.frame("industrial")
        self.assertEqual(len(frame["nodes"]), 2)
        self.assertEqual(frame["nodes"][0]["readings"]["temp"], 24)
        release.set()
        wait_for(lambda: self.hub.analysis.get("summary"))
        self.hub.ingest([newer])
        self.assertEqual(len(self.hub.frame("hmi")["nodes"]), 1)
        with patch("time.time", return_value=now + 8):
            self.assertIsNone(self.hub.frame("hmi")["nodes"][0]["timestamp"])
            with self.assertRaises(ValueError):
                self.hub.ask("status","hmi")

    def test_model_selection_and_missing_model(self):
        import tempfile
        from pathlib import Path
        from jetson_preflight import live_model_path
        from .live_hub import load_assistant
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "models").mkdir()
            qwen = root / "models/qwen2.5-7b-instruct-q4_k_m.gguf"
            qwen.touch()
            with patch.dict(os.environ, FIELDMIND_GGUF=""):
                self.assertEqual(live_model_path(root), qwen)
            with patch.dict(os.environ, FIELDMIND_GGUF="site.gguf"):
                self.assertEqual(live_model_path(root), root / "site.gguf")
                self.assertEqual(live_model_path(root, "explicit.gguf"), root / "explicit.gguf")
            with self.assertRaises(FileNotFoundError):
                load_assistant(root / "missing.gguf")

    def test_failed_llm_keeps_telemetry(self):
        self.assistant.chat_live.side_effect = RuntimeError("load failure")
        with self.assertLogs(level="ERROR"):
            self.hub.ingest(row())
            wait_for(lambda: self.hub.analysis["state"]=="unavailable")
        frame = self.hub.frame("hmi")
        self.assertNotIn("summary", frame["assistant"])
        self.assertEqual(frame["nodes"][0]["alerts"][0]["severity"], "critical")

    def test_http_roundtrip(self):
        api = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        api.token, api.hub = TOKEN, self.hub
        base = self.serve(api)
        self.assertEqual(Jetson(base, "wrong").request("/hmi/frame.json")[0], 401)
        client = Jetson(base, TOKEN)
        sample = row()
        with self.assertRaises(ValueError):
            client.submit(dict(sample, predictions={"ch4_severity": 0}))
        client.submit(parse_line(json.dumps(sample)))
        wait_for(lambda: self.hub.analysis.get("summary"))
        for handler in (HMI, Industrial):
            server = DisplayServer(("127.0.0.1", 0), handler)
            server.jetson = client
            origin = self.serve(server)
            def request(path, body=None, **headers):
                conn = HTTPConnection(*server.server_address, timeout=3)
                try:
                    conn.request("GET" if body is None else "POST", path, body, headers)
                    res = conn.getresponse()
                    return res.status, res.read(), res.getheader("ETag")
                finally:
                    conn.close()
            html = request("/")[1]
            self.assertIn(b"data-jetson", html)
            self.assertNotIn(TOKEN.encode(), html)
            status, body, tag = request("/frame.json")
            self.assertEqual(status, 200)
            self.assertEqual(request("/frame.json", **{"If-None-Match":tag})[0], 304)
            frame = json.loads(body)
            self.assertEqual(frame["source"], "jetson")
            self.assertEqual(frame["nodes"][0]["disagreements"], ["MQ4_CH4_ppm"])
            self.assertEqual(frame["assistant"]["summary"]["text"], "Test response")
            self.assertEqual(frame["assistant"]["state"], "test")
            self.assertIsNone(frame["assistant"]["summary"]["model"])
            q = "What changed on " + handler.directory.name + "?"
            body = json.dumps({"question": q})
            self.assertEqual(request("/ask", body)[0], 403)
            self.assertEqual(request("/ask", body, Origin=origin, **{"Content-Type":"application/json"})[0], 202)
            wait_for(lambda: self.hub.analysis.get("answer",{}).get("question") == q)
            self.assertEqual(json.loads(request("/frame.json")[1])["assistant"]["answer"]["question"], q)

    @unittest.skipUnless(os.environ.get("FIELD_MIND_CHECK_MODELS") == "1", "Full Jetson dependencies")
    def test_real_models_and_per_node_history(self):
        hub = LiveHub(LiveModels(), lambda: self.assistant, ttl_ms=15000)
        self.addCleanup(hub.close)
        now = time.time() - 4
        for i in range(3):
            a, b = row(now + i), row(now + i, "B")
            a["readings"].update(ultrasonic_distance=[2, 1.99, 1.80][i], Light=5, HumidityRatio=.01,
                                 MG811_CO2_ppm=400, H2_ppm=2, MQ136_H2S_ppm=2,
                                 MQ135_NH3_ppm=3, MQ2_LPG_ppm=8, CNG_ppm=2,
                                 **{f"US{k}":2 for k in range(1,25)})
            hub.ingest([a,b])
        a, b = hub.frame("hmi")["nodes"]
        for name in ("multi_gas_detector", "severity_ch4", "env_iforest", "env_occupancy", "env_uci",
                     "ultra_24", "wall_motion", "shock"):
            self.assertIn(name, a["ran"])
        self.assertFalse(a["failed"])
        self.assertAlmostEqual(a["readings"]["velocity"], -.19)
        self.assertEqual(b["readings"]["velocity"], 0)
        self.assertNotIn("steering_decision", b["readings"])
        self.assertNotIn("occupancy_state", b["predictions"])
        packet = parse_line(LINE, "East", "T1", timezone.utc)
        packet["timestamp"] = time.time()
        hub.ingest([packet])
        node = hub.frame("hmi")["nodes"][0]
        self.assertFalse(node["failed"])
        for name in ("mine_baseline_iforest", "part1_warmup", "env_iforest"):
            self.assertIn(name, node["ran"])
        self.assertIn("MQ7_CO_ppm", node["missing"])
        self.assertNotIn("severity_co", node["ran"])
        for size in (2, 3, 4):
            packet = row(time.time(), str(size))
            packet["readings"].update({k: 1.5 for k in ("SD_front", "SD_left", "SD_right", "SD_back")[:size]})
            packet["readings"]["mq4_features"] = [0.1] * 128
            hub.ingest([packet])
            node = hub.frame("industrial")["nodes"][0]
            self.assertFalse(node["failed"])
            self.assertIn("mq4_gas_classification", node["ran"])
            self.assertEqual("ultra_2" in node["ran"], size == 2)
            self.assertEqual("ultra_4" in node["ran"], size == 4)

    @unittest.skipUnless(os.environ.get("FIELD_MIND_CHECK_MODELS") == "1", "Reasoning dependencies")
    def test_actual_assistant_prompt_without_gguf(self):
        from reasoning_core.chat_assistant import MineSafetyChatAssistant
        assistant = MineSafetyChatAssistant(str(ROOT))
        assistant.rag_retriever = None
        runner = assistant.llm_runner
        runner._initialized = True
        runner._llm = Mock(return_value={"choices": [{"text": "Test generation"}]})
        runner._llm.tokenize.side_effect = lambda content: content.split()
        self.hub.ingest([row(), row(node="B")])
        nodes = self.hub.frame("hmi")["nodes"]
        self.assertEqual(assistant.chat_live("status", nodes), "Test generation")
        prompt = runner._llm.call_args.args[0]
        for s in ("6000", "critical", "ch4_severity", "status", nodes[0]["location"], nodes[1]["location"]):
            self.assertIn(s, prompt)
        runner._llm.side_effect = RuntimeError("generation failed")
        with self.assertRaises(RuntimeError):
            assistant.chat_live("status", nodes)
