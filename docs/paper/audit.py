"""Audit evidence used in the manuscript without loading or updating any model."""
from collections import Counter
import hashlib
import json
from pathlib import Path
from struct import unpack
import subprocess

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
GAS = ROOT / "gas_sensors"
DATA = GAS / "data"


def checksum(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(2**20), b""):
            digest.update(block)
    return digest.hexdigest()


def audit():
    p1 = pd.read_csv(DATA / "mine_part1_clean.csv", parse_dates=["timestamp"])
    gaps = p1.timestamp.diff().dt.total_seconds().dropna()
    assert p1.timestamp.is_unique and (gaps > 0).all()
    assert ((p1.elapsed_s < 600) == p1.is_warmup).all()
    raw = ["air_quality", "smoke", "alcohol", "flamable_gas", "MQ136_raw", "MQ7_raw", "t", "h"]
    baseline = p1.loc[~p1.is_warmup, raw]
    part1 = dict(rows=len(p1), start=str(p1.timestamp.min()), end=str(p1.timestamp.max()),
                 warmup=int(p1.is_warmup.sum()), steady=len(baseline),
                 steady_complete=len(baseline.dropna()),
                 steady_interpolated=len(baseline.interpolate(limit=3).dropna()),
                 missing=p1[raw].isna().sum().to_dict(),
                 interval_seconds=Counter(map(int, gaps)), elapsed_seconds=int(gaps.sum()),
                 mean_seconds=float(gaps.mean()), gap_analysis={})
    for ttl in (6, 7, 10, 15):
        stale = (gaps-ttl).clip(lower=0)
        part1["gap_analysis"][ttl] = dict(positive_gaps=int((stale > 0).sum()),
                                         seconds=int(stale.sum()), fraction=float(stale.sum()/gaps.sum()))
    bands = pd.read_csv(DATA / "mine_part2_bands.csv")
    group_sizes = bands.groupby(["gas", "level"]).size()
    assert len(group_sizes) == 12 and (group_sizes == 10000).all()
    with (ROOT / "faiss_rag/data/faiss_index.bin").open("rb") as fh:
        magic, dim, count = unpack("<4siq", fh.read(16))
    chunks = json.loads((ROOT / "faiss_rag/data/chunks_metadata.json").read_text(encoding="utf8"))
    assert magic == b"IxFI" and count == len(chunks)
    paths = [DATA / name for name in ("mine_part1_clean.csv", "mine_part2_bands.csv",
             "mine_part2_h2s_bands.csv", "multi_gas_detector_real_v2.csv")]
    paths.extend(DATA.glob("*_cgan_corrected.csv"))
    paths.extend((GAS / "models").glob("*.joblib"))
    paths.extend((ROOT / "faiss_rag/data").glob("*"))
    paths.append(ROOT / "expedition_knowledge_graph/data/mine_graph.json")
    artifacts = {p.relative_to(ROOT).as_posix():checksum(p) for p in sorted(paths)}
    # Identify the audited commit, independent of later edits to the paper folder.
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    return dict(head_at_audit=revision, part1=part1,
                part2={f"{g}/{l}":int(n) for (g,l),n in group_sizes.items()},
                index=dict(dim=dim, count=count, unique_text=len(set(c["text"] for c in chunks))),
                sha256=artifacts)


if __name__ == "__main__":
    report = audit()
    print(json.dumps(report["part1"], indent=2))
    (HERE / "audit.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf8")
