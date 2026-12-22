"""Check all five Track 7 tables and key text results against the experiment files."""
from pathlib import Path
import json
import re
import math

here=Path(__file__).resolve().parent
def load(filename):
    return json.loads((here/filename).read_text(encoding="utf8"))

tex=(here.parent/"Track7-review.tex").read_text(encoding="utf8")
old=load("../results.json")["severity"]
assert len(old)==5
def rows(key):
    t=tex.split("\\label{tab:"+key+"}",1)[1].split("\\midrule",1)[1].split("\\bottomrule",1)[0]
    return [[v.strip() for v in r.strip().rstrip("\\").split("&")] for r in t.strip().splitlines()]
def numeric(row):
    return [float(v.replace(",","")) for v in row[1:]]
def percent(v):
    return round(100*v,2)

assert len(rows("counts"))==len(rows("acc"))==5
for i,k in enumerate(("ch4","co","co2","h2","h2s")):
    m=old[k]
    row=rows("counts")[i]
    assert [float(x.replace(",","")) for x in row[1].split("/")] == m["cuts"]
    assert numeric(row[1:]) == m["support"]+[round(m["ks_ppm"],3)]
    assert numeric(rows("acc")[i]) == [percent(m[a]["accuracy"]) for a in ("reference_mlp","rule","tree","mlp","refit")]

paired=load("paired_co.json")
assert len(rows("paired"))==4
for r,key in zip(rows("paired"),["rule","tree","mlp","max"]):
    cm=(old["co"]["tree"] if key=="tree" else paired[key])["confusion"]
    fp=cm[0][2]+cm[1][2]
    tp=cm[2][2]
    assert numeric(r)==[sum(cm[2][:2]),fp,percent(tp/sum(cm[2])),percent(tp/(fp+tp))]
assert paired["rule"]["missed_high"]-paired["max"]["missed_high"]==258
assert paired["max"]["false_high"]-paired["rule"]["false_high"]==648
assert paired["rule_by_mlp"]==[[2466,800,0],[0,4859,906],[0,0,5969]]
folds=load("augmentation.json")["folds"]
assert [f["seed"] for f in folds]==[17,42,73]
assert len(rows("ablation"))==3
for f,r in zip(folds,rows("ablation")):
    assert f["test_groups"]==344 and f["train_groups"]==1032
    assert f["test_rows"]+f["train_rows"]==30000 and f["train_rows"]==f["generated_rows"]
    assert int(r[0])==f["seed"]
    assert numeric(r)==[f["test_rows"]]+[percent(f["scores"][k]["accuracy"]) for k in ("rule","source","bootstrap","cgan")]
run=load("replay.json")["gas"]
assert len(rows("timing"))==3
for row,k in zip(rows("timing"),("rules","full","waiting")):
    actual=[]
    for gas in ("ch4","co"):
        trial=run[gas]["modes"][k]
        ns=sorted(trial["ns"])
        assert len(ns)==trial["n"]==505 and min(ns)>0
        assert math.isclose(ns[252]/1e6,trial["median_ms"])
        assert math.isclose((.2*ns[478]+.8*ns[479])/1e6,trial["p95_ms"])
        actual.extend(round(trial[v],2) for v in ["median_ms","p95_ms"])
    assert numeric(row)==actual
for gas in ("ch4","co"):
    m=run[gas]["modes"]
    assert m["full"]["rows"]==m["waiting"]["rows"]
    assert sum(int(r[-1]) for r in m["full"]["rows"])==(90 if gas=="ch4" else 0)
    if gas=="co":
        assert [r[0] for r,s in zip(m["full"]["rows"],m["rules"]["rows"]) if r[2]!=s[2]]==[19,20,21,22,23,24,47,48,49]
fresh=load("freshness.json")
assert [round(fresh[str(t)]["expected_stale"]["0.05"]["percent"],2) for t in [6,7,10,15]]==[12.69,5.90,3.08,.27]
assert len(re.findall(r"\\includegraphics",tex))==4
cited=[k for group in re.findall(r"\\cite\{(.*?)\}",tex) for k in group.split(",")]
assert list(dict.fromkeys(cited))==re.findall(r"\\bibitem\{(.*?)\}",tex) and len(set(cited))==20
print("Verified all five tables, replay and freshness checks, four figure calls and 20 references.")
