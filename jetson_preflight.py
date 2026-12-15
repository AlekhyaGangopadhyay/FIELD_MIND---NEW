"""Preflight checks for FIELD-MIND deployment on Jetson Orin Nano.

Exit status is non-zero for a real deployment failure.  ``--allow-missing``
is provided only for development hosts that do not have JetPack or the GGUF.
"""

from __future__ import annotations

import argparse
import os
import platform
import shutil
import subprocess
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


def check_live_model(model):
    """Exercise the production loader, offline FAISS and generation before starting the hub."""
    import time
    from unified_demo.live_hub import load_assistant
    started = time.monotonic()
    assistant = load_assistant(model)
    runner = assistant.llm_runner
    try:
        if not assistant.rag_retriever or not assistant.rag_retriever.retrieve("methane", top_k=1):
            raise RuntimeError("No local FAISS results")
        answer = assistant.chat_live("Report whether any live nodes are connected in this empty bench test.", [])
        if not answer or not runner.health()["loaded"]:
            raise RuntimeError("No GGUF response")
        return f"{model.name} loaded, retrieval and generation completed in {time.monotonic()-started:.1f}s"
    finally:
        runner.unload()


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
        ok = False
        detail = f"Missing or undersized file at {model}"
        if model_exists:
            try:
                detail = check_live_model(model)
                ok = True
            except Exception as exc:
                detail = f"{type(exc).__name__}: {exc}"
        failures.append(not check("Live GGUF and FAISS", ok, detail))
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
