"""Reproduce software_checks.json from trusted local project files and cached MiniLM weights."""
import json
import os
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
os.environ["HF_HUB_OFFLINE"] = "1"

from unified_demo.live_models import LiveModels
from scisense_protocol.coherence import SciSenseCoherenceTracker
from reasoning_core.agent_loop import ScientificReasoningCore, MineKnowledgeGraph, get_segment_risk_profile


def check_models(live):
    gas = live.gas.models
    aux = live.monitor.models
    net = gas["multi_gas_detector"]
    report = {"loaded": live.installed,
              "multigas": dict(epochs=net.epochs, pos_weight=net.pos_weight, inputs=net.in_features,
                               outputs=net.out_features, batch=net.batch_size, learning_rate=net.lr)}
    gas_data = ROOT / "gas_sensors/data"
    df = pd.read_csv(gas_data / "mine_part1_clean.csv")
    baseline = gas["mine_baseline_iforest"]
    x = df.loc[~df.is_warmup, list(baseline.feature_names_in_)].interpolate(limit=3).dropna()
    report["baseline_normal"] = float((baseline.predict(x) == 1).mean())
    nh3 = pd.read_csv(gas_data / "nh3_hazard_balanced_cgan.csv")
    _, test = train_test_split(nh3, stratify=nh3.Hazard_Alert, random_state=42, test_size=.5)
    report["ammonia"] = accuracy_score(test.Hazard_Alert, gas["nh3_hazard"].predict(test[["MQ135_NH3_ppm"]]))
    from gas_sensors.data_loader import load_mq4_dataset
    _, x, _, y = load_mq4_dataset()
    report["gas_array"] = accuracy_score(y, gas["mq4_gas_classification"].predict(x))
    for size in (2, 4, 24):
        d = pd.read_csv(ROOT / f"ultrasonic_sensors/data/sensor_readings_{size}.csv")
        d.columns = d.columns.str.strip()
        y = LabelEncoder().fit_transform(d.pop("Class").str.strip())
        _, x, _, y = train_test_split(d, y, test_size=.2, random_state=42, stratify=y)
        m = aux[f"ultra_{size}"]["model"]
        report[f"ultra_{size}"] = dict(estimator=type(m).__name__, accuracy=m.score(x, y), rows=len(y))
    env = ROOT / "temperature_humidity"
    for suffix in ("test", "test2"):
        d = pd.read_csv(env / f"data/data_clean/uci_{suffix}_clean.csv")
        m = aux["env_occupancy"]
        columns = joblib.load(env / "models/random_forest_metadata.joblib")["features"]
        report["occupancy_"+suffix] = m.score(d[columns], d.Occupancy)
    for name, tmin, tmax, hmin, hmax in (("iot_telemetry",5,28,15,85), ("log_temp",19.5,22.5,18,35)):
        d = pd.read_csv(env / f"data/data_clean/{name}_clean.csv")
        m = aux["env_iforest"]
        columns = joblib.load(env / "models/isolation_forest_iot_metadata.joblib")["features"]
        prediction = m.predict(d[columns].fillna(0.0)) == -1
        label = (d.temp < tmin) | (d.temp > tmax) | (d.humidity < hmin) | (d.humidity > hmax)
        report[name] = dict(rows=len(d), agreement=accuracy_score(label,prediction),
                            anomaly_f1=f1_score(label,prediction), flagged=int(prediction.sum()))
    return report


def check_context():
    core = ScientificReasoningCore(str(ROOT))
    graph = MineKnowledgeGraph().load(core.ekg_json_path)
    counts = {}
    for item in sorted(graph.query_by_label("TunnelSegment"), key=lambda s: s["node_id"]):
        key = item["node_id"]
        profile = get_segment_risk_profile(graph, key)
        counts[key] = {k: profile[k] for k in ("gas_hazards", "vibration_hazards", "env_anomalies")}
    key = max(counts, key=lambda k: sum(counts[k].values()))
    history = core._node_ekg_retrieve({"segment_id":key})["ekg_history"]
    result = dict(segment=key, profile=counts[key], summary=history.splitlines()[:2])
    query = "methane gas sensor calibration"
    passages = core.rag_retriever.retrieve(query, top_k=2)
    result["retrieval"] = dict(query=query, sources=[p["source"] for p in passages])
    tracker = SciSenseCoherenceTracker()
    vector = {"gas": np.array([1.,0.]), "env": np.array([0.,1.])}
    result["baseline_updates_when_blocked"] = [
        tracker.update(vector, update_baseline=False)["baseline_updated"] for _ in range(2)]
    return result


if __name__ == "__main__":
    checks = check_models(LiveModels())
    checks["context"] = check_context()
    text = json.dumps(checks, indent=2, allow_nan=False)
    print(text)
    (HERE / "software_checks.json").write_text(text+"\n", encoding="utf8")
