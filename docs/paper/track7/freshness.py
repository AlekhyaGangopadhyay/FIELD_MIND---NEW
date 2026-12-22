"""Exact expected stale time under independent additional packet drops on the old ESP32 trace."""
import csv
from collections import Counter
from datetime import datetime
from pathlib import Path
import json
import math

HERE=Path(__file__).resolve().parent
with (HERE.parents[2]/"gas_sensors/data/mine_part1_clean.csv").open(encoding="utf8",newline="") as file:
    timestamps=[datetime.fromisoformat(r["timestamp"]) for r in csv.DictReader(file)]
assert all(t.microsecond==0 for t in timestamps)
points=[int((v-timestamps[0]).total_seconds()) for v in timestamps]
assert points==sorted(set(points)) and len(points)==1815 and points[-1]==11843
sends=set(points)
result={}
for lifetime in [6,7,10,15]:
    # One-second bins are exact because sample and expiry times lie on integer seconds.
    counts=Counter()
    active=0
    for t in range(points[-1]):
        active+=int(t in sends)-int(t-lifetime in sends)
        counts[active]+=1
    assert counts[0]==sum(max(0,b-a-lifetime) for a,b in zip(points,points[1:]))
    probs={}
    for p in (0.,.01,.05,.10,1.):
        # Includes the initial sample. p**0 is one even when p=0.
        expected=math.fsum(duration*(p**n) for n,duration in counts.items())
        probs[p]=dict(seconds=expected,percent=100*expected/points[-1])
    assert probs[1.]["seconds"]==points[-1]
    result[lifetime]=dict(seconds_by_candidate_count=dict(counts),expected_stale=probs)
    print(lifetime,dict(counts),[round(x["percent"],3) for x in probs.values()])
(HERE/"freshness.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
