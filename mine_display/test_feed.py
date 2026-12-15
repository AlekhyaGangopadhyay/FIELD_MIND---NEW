"""Shared adapter and transport regressions. Run from the repository root."""
import json
import os
import tempfile
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPConnection
from pathlib import Path
from unittest.mock import Mock, patch

from .hmi import serve as hmi
from .industrial import serve as industrial
from .publish import agent_node, publish_snapshot
from .server import ThreadingHTTPServer
from .telemetry import HMI, snapshot


class FeedTests(unittest.TestCase):
    def setUp(self):
        self.now = int(time.time() * 1000)
        self.raw = dict(CH4_ppm=370, CO_ppm=2, oxygen_pct=20, air_speed_mps=1.2,
                        Temp_C=22, humidity=56, vibration_pulses=1, dust_ug_m3=8, min_distance=2)
        self.row = dict(timestamp=self.now, tunnel_id="A", node_id="B", readings=self.raw)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "nodes.json"

    def test_hub_and_epoch_formats(self):
        for display in (hmi, industrial):
            for stamp in (self.now, self.now / 1000):
                flat = dict(segment_id="A", name="B", timestamp=stamp, **self.raw)
                result = display.make_frame(flat)
                self.assertEqual(result["alerts"], [])
                self.assertEqual(result["readings"]["O2_pct"], 20)
                self.assertEqual(result["readings"]["PM25_Dust_ugm3"], 8)

    def test_distinct_profiles(self):
        del self.raw["oxygen_pct"]
        self.assertEqual(hmi.make_frame(self.row)["missing"], ["O2_pct"])
        self.assertFalse(industrial.make_frame(self.row)["missing"])
        del self.raw["humidity"]
        self.assertEqual(industrial.make_frame(self.row)["missing"], ["humidity"])

    def test_future_outlier_does_not_hide_valid_sample(self):
        future = dict(self.row, timestamp=self.now + 60000)
        rows = [self.row, future, dict(future, node_id="D"), None]
        good, bad, invalid = snapshot(rows)["nodes"]
        self.assertEqual(good["timestamp"], self.now)
        self.assertFalse(bad["readings"])
        self.assertFalse(invalid["timestamp"])

    def test_agent_outputs_and_raw_data_stay_separate(self):
        gas = dict(agent="gas", timestamp=self.now / 1000, action="ALERT:HIGH",
                   features={"MQ4_CH4_ppm": 0}, inference={"ch4_severity": 2})
        vibration = dict(timestamp=gas["timestamp"], inference={"velocity": -0.02,
                         "ultrasonic_distance": 2, "shock_alert": "false"})
        node = agent_node("A", "B", self.raw, gas, vibration)
        publish_snapshot(self.path, [node], {"battery_pct": 87})
        frame = snapshot(json.loads(self.path.read_bytes()))
        self.assertEqual(frame["system"]["battery_pct"], 87)
        n = frame["nodes"][0]
        self.assertEqual(n["readings"]["MQ4_CH4_ppm"], 370)
        self.assertNotIn("ultrasonic_distance", n["readings"])
        self.assertEqual([a["severity"] for a in n["alerts"]], ["critical","danger","warning"])
        with self.assertRaises(ValueError):
            agent_node("A", "B", self.raw, gas, dict(vibration, timestamp=self.now - 1))
        single = hmi.make_frame(dict(gas, tunnel_id="X", node_id="Y"))
        self.assertFalse(single["readings"])
        self.assertEqual(single["alerts"][0]["severity"], "critical")

    def test_wall_rate_and_false_flags(self):
        self.raw["ultrasonic_distance"] = 2
        pred = dict(velocity=-0.02, collapse_imminent="false", shock_alert="0")
        n = hmi.make_frame(dict(self.row, predictions=pred))
        self.assertEqual([(a["key"], a["severity"]) for a in n["alerts"]],
                         [("ultrasonic_distance", "warning")])

    def test_bad_optional_sections_cannot_erase_critical_readings(self):
        self.raw["CO_ppm"] = 60
        n = hmi.make_frame(dict(self.row, predictions=None, alerts=[None], levels=[]))
        self.assertEqual([a["severity"] for a in n["alerts"]], ["critical", "fault"])
        self.assertEqual(n["readings"]["MQ7_CO_ppm"], 60)

    def test_invalid_alias_no_bypass(self):
        self.raw["CH4_ppm"] = "7000"
        row = dict(self.row, predictions={"MQ4_CH4_ppm": 35}, MQ4_CH4_ppm=10)
        n = hmi.make_frame(row)
        self.assertEqual(n["missing"], ["MQ4_CH4_ppm"])
        for field in ("readings", "predictions", "extra"):
            self.assertNotIn("MQ4_CH4_ppm", n[field])
        self.assertEqual(n["alerts"][0]["severity"], "fault")

    def test_vectors_and_gaps(self):
        del self.raw["min_distance"]
        self.raw.update({f"US{i}": 1.5 for i in range(1,24)})
        self.assertIn("min_distance", industrial.make_frame(self.row)["missing"])
        self.raw.update(US24=0.2, mq4_features=list(range(128)), humidity=float("nan"))
        publish_snapshot(self.path, [self.row])
        n = industrial.snapshot(json.loads(self.path.read_bytes()))["nodes"][0]
        self.assertEqual(n["missing"], ["humidity"])
        self.assertEqual(n["readings"]["feature_128"], 127)
        self.assertNotIn("mq4_features[128]", n["readings"])
        self.assertEqual(n["alerts"][0]["key"], "min_distance")

    def test_system_health_expires_while_readings_are_current(self):
        server = self.server()
        system = dict(health="fault", timestamp=self.now - 5000)
        publish_snapshot(self.path, [self.row], system)
        with patch("time.time", return_value=self.now / 1000) as clock:
            frame, _, tag = server.current(HMI, None)
            self.assertEqual(frame["system"]["health"], "fault")
            clock.return_value += 1.1
            frame, _, changed = server.current(HMI, None)
            self.assertNotEqual(changed, tag)
            self.assertFalse(frame["system"])
            self.assertTrue(frame["nodes"][0]["timestamp"])

    def test_model_failure_retains_critical_alarm(self):
        self.raw["CH4_ppm"] = 6000
        model = Mock()
        model.predict.side_effect = RuntimeError()
        n = hmi.make_frame(self.row, model)
        self.assertEqual([a["severity"] for a in n["alerts"]], ["critical", "fault"])

    def server(self, display=hmi):
        server = ThreadingHTTPServer(("127.0.0.1", 0), display.DisplayHandler)
        server.snapshot = self.path
        self.addCleanup(server.server_close)
        return server

    def test_cache_concurrency_expiry_and_rollback(self):
        server = self.server()
        model = server.models = Mock()
        model.predict.return_value = ({}, [])
        earlier = dict(self.row, timestamp=self.now - 4000, node_id="C")
        publish_snapshot(self.path, [earlier, self.row])
        def read(_=None):
            return server.current(HMI, None)[0]["nodes"]
        with patch("time.time", return_value=self.now / 1000) as clock:
            with ThreadPoolExecutor(4) as pool:
                results = list(pool.map(read, range(12)))
            self.assertTrue(all(len(nodes) == 2 for nodes in results))
            self.assertEqual(model.predict.call_count, 2)
            clock.return_value += 2.1
            expired, live = read()
            self.assertFalse(expired["timestamp"])
            self.assertTrue(live["timestamp"])
            publish_snapshot(self.path, [dict(self.row, timestamp=self.now - 10)])
            self.assertFalse(read()[0]["timestamp"])
            publish_snapshot(self.path, [self.row])
            self.assertTrue(read()[0]["timestamp"])
            clock.return_value += 4
            self.assertFalse(read()[0]["timestamp"])

    def test_conditional_http_and_recovery(self):
        for display in (hmi, industrial):
            server = self.server(display)
            worker = threading.Thread(target=server.serve_forever, args=(0.02,), daemon=True)
            worker.start()
            self.addCleanup(server.shutdown)
            def get(tag=""):
                conn = HTTPConnection(*server.server_address, timeout=3)
                try:
                    conn.request("GET", "/frame.json", headers={"If-None-Match": tag})
                    res = conn.getresponse()
                    return res.status, res.getheader("ETag"), res.read()
                finally:
                    conn.close()
            publish_snapshot(self.path, [self.row])
            status, tag, body = get()
            self.assertEqual(status, 200)
            self.assertTrue(tag)
            self.assertEqual(get(tag), (304, tag, b""))
            self.path.write_bytes(b"{")
            self.assertEqual(get(tag)[0], 503)
            publish_snapshot(self.path, [self.row])
            self.assertEqual(get()[2], body)
            publish_snapshot(self.path, [dict(self.row, readings=dict(self.raw, CO_ppm=9))])
            self.assertNotEqual(get(tag)[1], tag)

    @unittest.skipUnless(os.environ.get("FIELD_MIND_CHECK_MODELS") == "1",
                         "Full sensor agent dependencies required")
    def test_agent_pipeline(self):
        from sensor_agents.agent_bus import AgentBus
        from sensor_agents.env_agent import EnvSensorAgent
        from sensor_agents.gas_agent import GasSensorAgent
        from sensor_agents.multi_gas_agent import MultiGasDetectorAgent
        from sensor_agents.ultrasonic_agent import UltrasonicSensorAgent
        from sensor_agents.vibration_agent import VibrationSensorAgent

        bus = AgentBus()
        root = str(Path(__file__).resolve().parents[1])
        agents = [cls(root, bus, verbose=False) for cls in (
            GasSensorAgent, MultiGasDetectorAgent, EnvSensorAgent, VibrationSensorAgent,
            UltrasonicSensorAgent)]
        acquired = time.time()
        raw = dict(MQ4_CH4_ppm=6000, MQ7_CO_ppm=3, MQ2_LPG_ppm=20, MG811_CO2_ppm=420,
                   H2_ppm=1, MQ136_H2S_ppm=1, MQ135_NH3_ppm=1, CNG_ppm=1,
                   PM25_Dust_ugm3=8, temp=22, humidity=60, O2_pct=20.7,
                   vibration_pulses=1, ultrasonic_distance=2, air_velocity_mps=1.3,
                   timestamp=acquired, **{f"US{i}": 1.2 for i in range(1, 25)})
        steps = [a.step(raw, timestamp=acquired) for a in agents]
        publish_snapshot(self.path, [agent_node("Tunnel", "Node", raw, *steps)])
        for display in (hmi, industrial):
            node = display.snapshot(json.loads(self.path.read_bytes()))["nodes"][0]
            self.assertFalse(node["missing"])
            self.assertEqual(node["readings"]["min_distance"], 1.2)
            self.assertEqual(node["readings"]["MQ4_CH4_ppm"], 6000)
            self.assertEqual(node["alerts"][0]["severity"], "critical")
            for key in ("multigas_Methane", "anomaly_detected", "shock_level", "ch4_severity"):
                self.assertIn(key, node["predictions"])
