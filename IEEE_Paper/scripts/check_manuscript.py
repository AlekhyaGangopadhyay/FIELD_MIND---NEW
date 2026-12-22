"""Check the manuscript against the archived experiments in this checkout."""
from pathlib import Path
import json
import re
import math

paper = Path(__file__).resolve().parents[1]
here = paper.parent / "docs/paper/track7"
def load(filename):
    return json.loads((here/filename).read_text(encoding="utf8"))

tex = (paper/"main.tex").read_text(encoding="utf8")
tex = re.sub(r"\\textbf\{([^{}]*)\}", r"\1", tex)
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

assert sum(old[g]["changed_source_labels"] for g in ("ch4","co","co2","h2")) == 41369
assert [f["generated_exact_test_ppm"] for f in folds] == [19,24,0]
assert [(f["scores"]["source"]["missed_high"], f["scores"]["cgan"]["missed_high"])
        for f in folds] == [(8,6),(3,7),(13,14)]
assert [round((f["scores"]["cgan"]["accuracy"]-f["scores"]["source"]["accuracy"])*f["test_rows"])
        for f in folds] == [1,3,12]

loaded = load("../software_checks.json")["loaded"]
assert len(set(loaded)) == 20 and loaded[-2:] == ["shock","wall_motion"]
inventory = tex.split(r"\label{tab:models}")[1].split(r"\bottomrule")[0]
model_counts = [int(value) for value in re.findall(r"& (\d+)\\\\", inventory)]
assert model_counts.pop(-2) == 18
assert model_counts == [5,1,2,1,1,1,1,2,1,2,1,2]
assert sum(model_counts[:-1]) == len(loaded)-2
for term in ["AgentBus", "SciSense", "ATR", "LangGraph", "VoI", "CMCR", "FAISS", "GGUF", "EKG"]:
    assert term in tex
assert len(re.findall(r"\\includegraphics",tex)) == 6
assert len(re.findall(r"\\begin\{table\*?\}",tex)) == 7
cited = [k for group in re.findall(r"\\cite\{(.*?)\}",tex) for k in group.split(",")]
bib = (paper/"references.bib").read_text(encoding="utf8")
keys = re.findall(r"^@\w+\{([^,]+),",bib,flags=re.M)
assert set(cited) == set(keys) and len(set(keys)) == len(keys) == 20
assert (paper/"bib.txt").read_text(encoding="utf8") == bib
for name in ("main","with-disclosure"):
    bbl = paper / (name+".bbl")
    if bbl.exists():
        assert re.findall(r"\\bibitem\{(.*?)\}",bbl.read_text()) == list(dict.fromkeys(cited))
print("Verified model inventory, pipeline terms, five numeric tables, augmentation, "
      "replay, freshness, six figures, seven tables and 20 bibliography entries.")
