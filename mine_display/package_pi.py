"""Build a standard-library-only archive of the two display clients and server."""
import argparse
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

HERE = Path(__file__).resolve().parent


def build(target):
    files = ["__init__.py", "catalog.js", "feed.js", "gas_models.py", "publish.py",
             "server.py", "telemetry.py", "test_feed.py", "pi.py", "jetson.py",
             "assistant.js", "assistant.css", "check_jetson.py", "test_receiver.py"]
    for display in ("hmi", "industrial"):
        files.extend(f"{display}/{name}" for name in (
            "__init__.py", "index.html", "display.css", "display.js", "icons.js", "sources.js", "serve.py"))
    with ZipFile(target, "x", compression=ZIP_DEFLATED, compresslevel=9) as archive:
        archive.write(HERE / "PI.md", "README.md")
        for name in files:
            archive.write(HERE / name, "mine_display/" + name)
        for name in ("faiss_rag/safety_evaluator.py", "gas_sensors/models/model_registry.json"):
            archive.write(HERE.parent / name, name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New ZIP file to create")
    args = parser.parse_args()
    build(args.output)
    print(f"Created {args.output} ({args.output.stat().st_size:,} bytes)")
