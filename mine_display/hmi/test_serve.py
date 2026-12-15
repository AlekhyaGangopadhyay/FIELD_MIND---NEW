"""Run with python -m unittest mine_display.hmi.test_serve from the project root."""
import os
import unittest
from datetime import datetime, timedelta, timezone

from mine_display.hmi.gas_models import FEATURES, GASES, REGISTRY, GasModels, artifact
from mine_display.hmi.serve import CATALOG, HERE, make_frame, snapshot


class DisplayTests(unittest.TestCase):
    def setUp(self):
        self.now = datetime.now(timezone.utc)
        self.row = {
            "timestamp": self.now.isoformat(),
            "tunnel_id": "Tunnel 01",
            "node_id": "Node 02",
            "readings": {
                "MQ4_CH4_ppm": 350, "MQ7_CO_ppm": 6, "PM25_Dust_ugm3": 18,
                "temp": 22, "humidity": 48, "vibration_pulses": 0, "min_distance": 3,
                "O2_pct": 20.8, "air_velocity_mps": 1.9,
            },
        }

    def test_normal(self):
        frame = make_frame(self.row)
        self.assertEqual(frame["alerts"], [])
        self.assertEqual(frame["location"], "Tunnel 01 · Node 02")
        self.assertEqual(frame["readings"], self.row["readings"])

    def test_source_levels_and_status(self):
        readings = self.row["readings"]
        readings["oxygen_pct"] = readings.pop("O2_pct")
        readings["air_speed_mps"] = readings.pop("air_velocity_mps")
        self.row["levels"] = {"oxygen_pct":"critical", "air_speed_mps":"warning"}
        system = dict(battery_pct=87, mesh_pct=104, health="degraded", lora_rssi_dbm=-79)
        result = snapshot({"nodes":[self.row], "system":system})
        node = result["nodes"][0]
        self.assertEqual(node["missing"], [])
        self.assertEqual([a["key"] for a in node["alerts"]], ["O2_pct", "air_velocity_mps"])
        self.assertEqual(result["system"], dict(timestamp=node["timestamp"], battery_pct=87,
                                               health="degraded", lora_rssi_dbm=-79))

    def test_required_core(self):
        for key in ("O2_pct", "air_velocity_mps"):
            for value in (None, -5, "missing", False):
                with self.subTest(key=key, value=value):
                    frame = make_frame(dict(self.row, readings={**self.row["readings"],key:value}))
                    self.assertEqual(frame["missing"], [key])
                    self.assertNotIn(key, frame["readings"])
                    self.assertEqual(frame["alerts"][0]["severity"], "fault")

    def test_critical_before_warning_and_review(self):
        self.row["status"] = "REVIEW_MODEL_DISAGREEMENT"
        self.row["readings"].update(MQ7_CO_ppm=28, min_distance=0.2)
        alerts = make_frame(self.row)["alerts"]
        self.assertEqual([a["severity"] for a in alerts], ["critical", "warning", "review"])
        self.assertEqual(alerts[0]["key"], "min_distance")
        self.assertEqual(alerts[1]["key"], "MQ7_CO_ppm")

    def test_missing_channel_does_not_mask_alarm(self):
        self.row["readings"].update(MQ4_CH4_ppm=6100, humidity=None)
        frame = make_frame(self.row)
        self.assertNotIn("humidity", frame["readings"])
        self.assertEqual([a["severity"] for a in frame["alerts"]], ["critical", "fault"])

    def test_reject_bad_timestamps(self):
        for stamp in [self.now - timedelta(seconds=7), self.now + timedelta(seconds=60),
                      self.now.replace(tzinfo=None)]:
            with self.subTest(stamp=stamp), self.assertRaises(ValueError):
                make_frame(dict(self.row, timestamp=stamp.isoformat()))

    def test_invalid_measurements_do_not_show_as_zero(self):
        for value in [float("nan"), -1, 110, False, "80", None]:
            with self.subTest(value=value):
                self.row["readings"]["humidity"] = value
                frame = make_frame(self.row)
                self.assertNotIn("humidity", frame["readings"])
                self.assertIn("fault", [a["severity"] for a in frame["alerts"]])

    def test_structural_alarm_is_shown(self):
        self.row["predictions"] = {"shock_alert": 1, "shock_level": 2}
        self.row["readings"]["vibration_pulses"] = 60
        alert = make_frame(self.row)["alerts"][0]
        self.assertEqual(alert["severity"], "critical")
        self.assertEqual(alert["key"], "vibration_pulses")

    def test_latest_per_node_even_with_repeated_ids_and_missing_data(self):
        old = (self.now - timedelta(seconds=8)).isoformat()
        rows = [dict(self.row, timestamp=old), dict(self.row, node_id="East", timestamp=old),
                dict(self.row, tunnel_id="West", readings=dict(self.row["readings"], H2S_ppm=23)),
                self.row, dict(self.row, node_id="North", readings=None)]
        for payload in (rows, {"nodes": rows}):
            nodes = snapshot(payload)["nodes"]
            self.assertEqual(len({n["id"] for n in nodes}), 4)
            self.assertEqual(nodes[0]["alerts"], [])
            self.assertEqual(nodes[1]["alerts"][0]["severity"], "fault")
            self.assertEqual(nodes[2]["alerts"][0]["key"], "MQ136_H2S_ppm")
            self.assertEqual(nodes[2]["alerts"][0]["severity"], "critical")
            self.assertFalse(nodes[3]["readings"])

    def test_thresholds(self):
        cases = {"MQ4_CH4_ppm": (1001,5000), "MQ7_CO_ppm": (25,50),
                 "MG811_CO2_ppm": (1000,4000), "MQ136_H2S_ppm": (10,20),
                 "MQ2_LPG_ppm": (1001,21000), "H2_ppm": (4000,20000),
                 "MQ135_NOx_ppm": (3.1,5), "temp": (29,35), "humidity": (86,90),
                 "vibration_pulses": (10,50), "predicted_ppv": (1.1,25),
                 "min_distance": (0.99,0.3), "MQ135_NH3_ppm": (25,), "PM25_Dust_ugm3": (50,)}
        for key, values in cases.items():
            for value, expected in zip(values, ("warning", "critical")):
                with self.subTest(key=key,value=value):
                    row = dict(self.row, readings={**self.row["readings"], key:value})
                    a = make_frame(row)["alerts"][0]
                    self.assertEqual((a["key"],a["severity"]), (key,expected))

    def test_per_channel_and_agent_status(self):
        row = dict(self.row, levels={"CO_ppm":"DANGEROUS"},
                   alerts=[{"severity":4, "key":"temp"}],
                   predictions={"h2s_severity":2, "co2_severity":1, "Methane_active":1})
        result = make_frame(row)
        levels = {a["key"]:a["severity"] for a in result["alerts"]}
        self.assertEqual(levels, {"temp":"critical", "MQ136_H2S_ppm":"critical",
                                  "MQ7_CO_ppm":"danger", "MG811_CO2_ppm":"warning"})
        self.assertEqual(result["predictions"]["multigas_Methane"],1)

    def test_extra_channels_and_vectors(self):
        self.row["readings"].update(US24=2.5, field_temp=[1,2,3], SO2_ppm=9, H2_ppm=0)
        self.row.update(predictions={"custom": {"score": .4}}, coherence={"state":"IDLE"})
        result = make_frame(self.row)
        self.assertEqual(result["readings"]["field_temp[3]"],3)
        self.assertEqual(result["readings"]["US24"],2.5)
        self.assertEqual(result["predictions"]["custom.score"],.4)
        self.assertEqual(result["extra"]["coherence.state"],"IDLE")
        self.assertEqual(result["readings"]["SO2_ppm"],9)

    def test_registry_matches_disk(self):
        self.assertEqual(set(CATALOG["registry"]),set(REGISTRY))
        files = set((HERE.parents[1]/"gas_sensors"/"models").glob("*.joblib"))
        self.assertEqual({artifact(name) for name in FEATURES},files)

    def test_no_zero_filled_inference(self):
        class Predict:
            def predict(self, readings):
                self.data = readings
                return {"h2s_severity":2}, []
        model = Predict()
        self.row["predictions"] = {"h2s_severity":0}
        frame = make_frame(self.row, model)
        self.assertNotIn("H2_ppm", model.data)
        self.assertEqual(frame["alerts"][0]["severity"],"critical")
        self.assertEqual(frame["predictions"]["local.h2s_severity"],2)


@unittest.skipUnless(os.environ.get("FIELD_MIND_CHECK_MODELS") == "1",
                     "Set FIELD_MIND_CHECK_MODELS=1 to exercise the serialized models")
class InferenceTests(unittest.TestCase):
    def test_installed_models(self):
        models = GasModels(CATALOG["registry"])
        inputs = {k:1.0 for keys in FEATURES.values() for k in keys}
        output, failures = models.predict(inputs)
        self.assertEqual(failures, [])
        for name in FEATURES:
            self.assertIn(CATALOG["registry"][name],output)
        for gas in GASES:
            self.assertIn("multigas_" + gas,output)
            self.assertTrue(0 <= output[gas + "_prob"] <= 1)
        output, failures = models.predict({"MQ2_LPG_ppm":10})
        self.assertEqual((output,failures),({},[]))

