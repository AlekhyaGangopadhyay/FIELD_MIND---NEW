"""Reproduce the paper tables from trusted FIELD-MIND artifacts. No retraining of saved models."""
from collections import Counter
from pathlib import Path
import json
import platform
import sys
import time
import argparse

import joblib
import numpy as np
import pandas as pd
import scipy
from scipy.stats import ks_2samp
import sklearn
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
GAS = ROOT / "gas_sensors"
sys.path.insert(0, str(GAS))
from retrain_severity_models import GAS_CONFIG
from train_multi_gas_detector import DATA_PATH, FEATURES, TARGETS
from dl_wrappers import PyTorchSeverityClassifier


def score(y, p):
    return dict(accuracy=float(np.mean(y == p)), macro_f1=float(f1_score(y, p, average="macro")),
                high_recall=float(np.mean(p[y == 2] == 2)),
                confusion=confusion_matrix(y, p, labels=[0, 1, 2]).tolist())


def evaluate_gas(gas, cuts, refit):
    data = GAS / "data"
    df = pd.read_csv(data / f"mine_part2_{gas}_balanced_cgan_corrected.csv")
    src = pd.read_csv(data / f"mine_part2_{gas}_bands.csv") if gas == "h2s" else (
        pd.read_csv(data / "mine_part2_bands.csv").query("gas == @name", local_dict={"name": gas.upper()}))
    n = len(src)
    assert n == 30000 and len(df) == 2*n
    np.testing.assert_allclose(src.ppm, df.ppm[:n])
    x = df.get("ppm_noisy", df.ppm).to_numpy()
    y = df.severity.to_numpy(int)
    assert np.array_equal(y, np.digitize(df.ppm, cuts))
    train, test = train_test_split(np.arange(len(y)), stratify=y, random_state=42, test_size=.25)
    mlp = joblib.load(GAS / "models" / f"severity_{gas}.joblib")
    c = df.ppm.to_numpy()
    stats = lambda a: [float(a[train].mean()), float(a[train].std())]
    stored = [float(mlp.scaler.mean_[0]), float(mlp.scaler.scale_[0])]
    np.testing.assert_allclose(stored, stats(c), rtol=1e-10)
    tree = DecisionTreeClassifier(max_leaf_nodes=3, random_state=42).fit(x[train, None], y[train])
    pred = mlp.predict(x[test, None])
    rule = np.digitize(x[test], cuts)
    tpred = tree.predict(x[test, None])
    out = dict(cuts=cuts, support=np.bincount(y).tolist(), test_n=len(test),
               scaler=dict(stored=stored, reference=stats(c), input=stats(x)),
               reference_mlp=score(y[test], mlp.predict(c[test,None])),
               changed_source_labels=int(np.sum(y[:n] != src.severity.to_numpy())),
               ks_ppm=float(ks_2samp(df.ppm[:n], df.ppm[n:], method="asymp").statistic),
               repeated_test_inputs=int(np.isin(x[test], x[train]).sum()),
               tree_cuts=sorted(tree.tree_.threshold[tree.tree_.feature >= 0].tolist()),
               mlp=score(y[test], pred), rule=score(y[test], rule), tree=score(y[test], tpred))
    for name, mask in [("source", test < n), ("generated", test >= n)]:
        out[name] = dict(n=int(mask.sum()), mlp=score(y[test][mask], pred[mask]),
                         rule=score(y[test][mask], rule[mask]), tree=score(y[test][mask], tpred[mask]))
    out["gain"] = {str(gain):score(y[test], mlp.predict(gain*x[test, None])) for gain in (.9, 1.1)}
    if refit:
        torch.manual_seed(42)
        fresh = PyTorchSeverityClassifier().fit(x[train, None], y[train])
        out["refit"] = score(y[test], fresh.predict(x[test, None]))
    print(gas, "reference", out["reference_mlp"], "refit", out.get("refit"), flush=True)
    return out


def multigas():
    df = pd.read_csv(DATA_PATH)
    _, x, _, y = train_test_split(df[FEATURES], df[TARGETS], test_size=.25, random_state=42)
    net = joblib.load(GAS / "models/multi_gas_detector.joblib")
    pred = net.predict(x)
    matches = pred == y.to_numpy()
    return dict(test_n=len(x), elementwise=float(matches.mean()), exact=float(matches.all(1).mean()),
                fuel_label_differences=int((df.target_LPG != df.target_CNG).sum()),
                negative_rows=int((df[FEATURES] < 0).any(axis=1).sum()),
                correct_bits=int(matches.sum()), exact_rows=int(matches.all(1).sum()),
                micro_f1=float(f1_score(y, pred, average="micro")),
                f1=dict(zip(TARGETS, f1_score(y, pred, average=None).tolist())),
                positives=y.sum().to_dict())


def methane_sweep():
    """Synthetic inputs to the real inference and display path with no LLM."""
    sys.path.insert(0, str(ROOT))
    from unified_demo.live_hub import LiveHub, LiveModels

    def unavailable():
        raise RuntimeError("Generation disabled for this test")

    hub = LiveHub(LiveModels(), unavailable, ttl_ms=15000)
    key = "MQ4_CH4_ppm"
    rows = []
    try:
        for ppm in range(0, 10001, 100):
            hub.ingest(dict(timestamp=time.time(), node_id=str(ppm), tunnel_id="bench",
                            readings={key: ppm}))
        for node in hub.frame("hmi")["nodes"]:
            assert "severity_ch4" in node["ran"] and not node["failed"]
            alert = next((a["severity"] for a in node["alerts"] if a["key"] == key), "none")
            rows.append((int(node["readings"][key]), int(node["predictions"]["ch4_severity"]),
                         alert, key in node["disagreements"]))
    finally:
        hub.close()
    return sorted(rows)


def main():
    args = argparse.ArgumentParser()
    args.add_argument("--refit", action="store_true", help="Also train five matched MLPs in memory")
    refit = args.parse_args().refit
    torch.set_num_threads(2)
    results = {"versions": {lib.__name__:lib.__version__ for lib in (sklearn, np, pd, scipy, torch, joblib)}}
    results["versions"]["python"] = platform.python_version()
    results["severity"] = {k:evaluate_gas(k, v[:2], refit) for k, v in GAS_CONFIG.items()}
    results["multigas"] = multigas()
    results["methane_sweep"] = methane_sweep()
    chunks = json.loads((ROOT / "faiss_rag/data/chunks_metadata.json").read_text(encoding="utf8"))
    graph = json.loads((ROOT / "expedition_knowledge_graph/data/mine_graph.json").read_text(encoding="utf8"))
    results["memory"] = dict(chunks=len(chunks), unique_text=len(set(c["text"] for c in chunks)),
                             sources=Counter(c["source"] for c in chunks),
                             nodes=len(graph["nodes"]), edges=len(graph["edges"]))
    results["simulations"] = {p.name:Counter(r["status"] for r in json.loads(p.read_text(encoding="utf8")))
                              for p in sorted((ROOT / "unified_demo/data").glob("simulation_history*.json"))}
    path = HERE / ("results.json" if refit else "replay.json")
    path.write_text(json.dumps(results, indent=2, allow_nan=False)+"\n", encoding="utf8")
    for gas, row in results["severity"].items():
        print(gas, row["support"], row["changed_source_labels"], row["repeated_test_inputs"],
              round(row["ks_ppm"], 3), row["tree_cuts"])
        for key in ("rule", "tree", "mlp"):
            print(key, *[round(row[key][s]*100, 3) for s in ("accuracy", "macro_f1", "high_recall")],
                  *[round(row[g][key]["accuracy"]*100, 3) for g in ("source", "generated")])
        print("shifted high recall", [round(v["high_recall"]*100, 3) for v in row["gain"].values()])
    print(results["multigas"])


if __name__ == "__main__":
    main()
