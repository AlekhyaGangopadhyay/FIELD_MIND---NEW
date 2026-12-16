"""Bundle live inference code and production artifacts for an existing Jetson runtime."""
import argparse
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from mine_display.gas_models import FEATURES, artifact

ROOT = Path(__file__).resolve().parents[1]


def build(target, update=False):
    groups = {
        "mine_display": "__init__.py gas_models.py telemetry.py catalog.js pi.py jetson.py server.py feed.js assistant.js assistant.css check_jetson.py",
        "unified_demo": "__init__.py live_hub.py live_models.py calibration.py test_live_hub.py",
        "gas_sensors": "dl_wrappers.py data/ingest_mine_part1.py models/model_registry.json",
        "temperature_humidity/models": "random_forest.joblib isolation_forest_iot.joblib isolation_forest_uci.joblib",
        "ultrasonic_sensors/models": "best_ultrasonic_2.joblib best_ultrasonic_4.joblib best_ultrasonic_24.joblib",
        "vibration": "__init__.py structural_monitor.py",
        "atr_activation": "detector_wrappers.py",
        "reasoning_core": "__init__.py state.py llm_runner.py agent_loop.py chat_assistant.py",
        "expedition_knowledge_graph": "graph_store.py query_api.py",
        "faiss_rag": ("__init__.py chunker.py embedder.py index_builder.py retriever.py safety_evaluator.py "
                      "data/faiss_index.bin data/chunks_metadata.json")
    }
    for variant in ("hmi", "industrial"):
        groups["mine_display/" + variant] = "__init__.py serve.py index.html display.css display.js sources.js icons.js"
    files = [ROOT / folder / name for folder, names in groups.items() for name in names.split()]
    files.extend(artifact(name) for name in FEATURES)
    for name in ("best_random_forest_classifier.joblib", "best_gradient_boosting_regressor.joblib"):
        path = ROOT / "vibration" / "models" / name
        if path.is_file():
            files.append(path)
    files.extend([ROOT / "requirements.txt", ROOT / "jetson_preflight.py"])
    for path in files:
        if not path.is_file():
            raise FileNotFoundError(path)
    with ZipFile(target, "x", compression=ZIP_DEFLATED, compresslevel=9) as archive:
        archive.write(ROOT / "mine_display" / "PI.md", "README.md")
        if update:
            archive.write(ROOT / "unified_demo/install_update.py", "__main__.py")
            archive.writestr("FILES.txt", "".join(path.relative_to(ROOT).as_posix() + "\n" for path in files))
        for path in files:
            archive.write(path, ("files/" if update else "") + path.relative_to(ROOT).as_posix())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--update", action="store_true", help="Build an executable in-place update ZIP")
    args = parser.parse_args()
    build(args.output, args.update)
    print(f"Created {args.output} ({args.output.stat().st_size:,} bytes)")
