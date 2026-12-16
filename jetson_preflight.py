"""Preflight checks for FIELD-MIND deployment on Jetson Orin Nano.

Exit status is non-zero for a real deployment failure.  ``--allow-missing``
is provided only for development hosts that do not have JetPack or the GGUF.
"""

from __future__ import annotations

import argparse
import os
import platform
import shutil
import ast
import importlib
import sys
from pathlib import Path


def check(name: str, ok: bool, detail: str) -> bool:
    print(f"{'PASS' if ok else 'FAIL'} | {name}: {detail}")
    return ok


def live_model_path(root, model=None):
    """Use the same explicit path and documented Qwen locations as the live service."""
    model = model or os.environ.get("FIELDMIND_GGUF")
    if model:
        path = Path(model).expanduser()
        return (root / path).resolve()
    filename = "Qwen2.5-7B-Instruct-Q4_K_M.gguf"
    folders = (root / "reasoning_core", root / "reasoning_core/models",
               root / "gas_sensors/models", root / "models", Path("/home/jetson/models"))
    candidates = [d / name for d in folders for name in (filename, filename.lower())]
    return next((p for p in candidates if p.is_file()), candidates[0])


def live_checks(root, model):
    """Report independent problems even when a shared import is broken."""
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    sys.path.insert(0, str(root))
    problems = []

    def run(label, action):
        try:
            detail = action()
            check(label, True, str(detail or "OK"))
        except Exception as exc:
            problems.append(label)
            check(label, False, f"{type(exc).__name__}: {exc}")

    def method(filename, cls, name, parameter):
        path = root / filename
        tree = ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
        for node in tree.body:
            if isinstance(node, ast.ClassDef) and node.name == cls:
                for fn in node.body:
                    if isinstance(fn, ast.FunctionDef) and fn.name == name:
                        if not parameter or parameter in [a.arg for a in fn.args.args + fn.args.kwonlyargs]:
                            return str(path)
        raise ValueError(f"Update {filename} (missing {cls}.{name} or incompatible arguments)")

    for spec in [
        ("reasoning_core/chat_assistant.py", "MineSafetyChatAssistant", "chat_live", "previous"),
        ("reasoning_core/llm_runner.py", "OfflineLLMRunner", "live_completion", "details"),
        ("atr_activation/detector_wrappers.py", "Tier1Monitor", "__init__", "load_gas"),
    ]:
        run(spec[1] + "." + spec[2], lambda: method(*spec))

    for name in ("numpy", "pandas", "torch", "joblib", "sklearn", "networkx", "faiss",
                 "sentence_transformers", "langgraph.graph", "llama_cpp", "mine_display.pi",
                 "mine_display.telemetry", "unified_demo.calibration", "unified_demo.live_hub",
                 "reasoning_core.chat_assistant", "reasoning_core.llm_runner"):
        run(name, lambda: importlib.import_module(name).__file__)

    def sensor_models():
        from unified_demo.live_models import LiveModels
        from mine_display.gas_models import FEATURES
        models = LiveModels()
        missing = (set(FEATURES) | {"env_uci", "env_occupancy", "env_iforest",
                                   "ultra_2", "ultra_4", "ultra_24"}) - set(models.installed)
        if missing:
            raise RuntimeError("Unavailable models: " + ", ".join(sorted(missing)))
        return f"{len(models.installed)} sensor models and monitors available"

    def retrieve():
        from faiss_rag.retriever import RAGRetriever
        data = root / "faiss_rag/data"
        rag = RAGRetriever(str(data / "faiss_index.bin"), str(data / "chunks_metadata.json"))
        if not rag.retrieve("methane", top_k=1):
            raise RuntimeError("No local FAISS results")
        return "Local index and embedding query succeeded"

    def generate():
        from unified_demo.live_hub import load_assistant
        assistant = load_assistant(model)
        runner = assistant.llm_runner
        try:
            if not assistant.chat_live("Report whether any nodes are connected in this empty bench test.", []):
                raise RuntimeError("No GGUF response")
            if not runner.health()["loaded"]:
                raise RuntimeError("GGUF did not load")
            return model.name
        finally:
            runner.unload()

    run("Sensor model loading", sensor_models)
    for filename in ("faiss_index.bin", "chunks_metadata.json"):
        run(filename, lambda: (root / "faiss_rag/data" / filename).stat().st_size)
    run("Offline FAISS retrieval", retrieve)
    # Release the standalone model probes before loading the GGUF on an 8 GB Jetson.
    import gc
    gc.collect()
    if not model.is_file() or model.stat().st_size <= 100_000_000:
        check("GGUF file", False, f"Missing or undersized file at {model}")
        problems.append("GGUF file")
    else:
        check("GGUF file", True, str(model))
        run("Live GGUF generation", generate)
    token = os.environ.get("FIELDMIND_TOKEN", "")
    if len(token) < 24 or not token.isascii() or not token.isprintable():
        print("WARN | Set FIELDMIND_TOKEN before starting the hub (at least 24 printable ASCII characters)")
    if problems:
        print(f"Live checks failed ({len(problems)}): " + ", ".join(problems))
    return not problems


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parent
    parser.add_argument("--root", type=Path, default=root)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--require-gguf", action="store_true",
                        help="Require the GGUF, load it and run live retrieval and generation")
    parser.add_argument("--min-free-gb", type=float, default=20.0)
    parser.add_argument("--allow-missing", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve()
    if args.require_gguf and args.allow_missing:
        parser.error("--require-gguf cannot be combined with --allow-missing")
    model = live_model_path(root, args.model)
    failures = []
    is_jetson = platform.machine().lower() in {"aarch64", "arm64"} and (Path("/etc/nv_tegra_release").exists() or shutil.which("tegrastats"))
    failures.append(not check("Jetson/JetPack", bool(is_jetson), platform.platform()))
    failures.append(not check("Python", tuple(map(int, platform.python_version().split(".")[:2])) >= (3, 10), platform.python_version()))
    free_gb = shutil.disk_usage(root).free / 1e9
    failures.append(not check("Free storage", free_gb >= args.min_free_gb, f"{free_gb:.1f} GB free; need >= {args.min_free_gb:.1f} GB"))
    model_exists = model.is_file() and model.stat().st_size > 100_000_000
    if args.require_gguf:
        failures.append(not live_checks(root, model))
    else:
        print(f"INFO | GGUF file at {model}: {'present' if model_exists else 'missing or undersized'}")
    cuda_tool = shutil.which("tegrastats") or shutil.which("nvidia-smi")
    failures.append(not check("CUDA tooling", bool(cuda_tool), cuda_tool or "Neither tegrastats nor nvidia-smi found"))
    if Path("/proc/meminfo").exists():
        meminfo = Path("/proc/meminfo").read_text(encoding="ascii", errors="ignore")
        total_kb = next((int(line.split()[1]) for line in meminfo.splitlines() if line.startswith("MemTotal:")), 0)
        failures.append(not check("Unified memory", total_kb >= 7_000_000, f"{total_kb / 1e6:.2f} GB reported"))
    else:
        failures.append(not check("Unified memory", False, "/proc/meminfo unavailable"))
    if args.allow_missing:
        print("Development mode: missing hardware/artifacts are reported but do not fail this host check.")
        return 0
    return 1 if any(failures) else 0


if __name__ == "__main__":
    raise SystemExit(main())
