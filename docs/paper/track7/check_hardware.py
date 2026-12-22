"""Check the documented receiver examples and the hardware range of saved service inputs.
Does not open a serial port, connect to the Jetson, or modify the hardware reference.
"""
from pathlib import Path
from collections import Counter
import hashlib
import json
import re
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
from mine_display.pi import parse_line

source = ROOT / "docs/FIELD_MIND_HARDWARE_REFERENCE.md"
doc = source.read_text(encoding="utf8")
report = dict(reference_sha256=hashlib.sha256(source.read_bytes()).hexdigest())
assert len(re.findall(r"^## \d+\.", doc, re.M)) == 17
examples = doc.split("### 9.3 Packet formats")[1].split("### 9.4")[0]
raw = re.search(r"^1,12045,.*$", examples, re.M).group()
tag = re.search(r"V,1,12,EVT,37,3912\|-71", examples).group()
packets = {"fixed_before_rssi": raw, "fixed_with_example_rssi": raw+"|-71",
           "tag_with_rssi": tag, "named_control": "MQ4_CH4_ppm:6000"}
report["pi_forwarder"] = {}
for name, line in packets.items():
    try:
        parsed = parse_line(line, tunnel="lab", node="1", received=1700000000)
    except ValueError as exc:
        assert name!="named_control"
        report["pi_forwarder"][name]=str(exc)
    else:
        assert name=="named_control" and parsed["readings"]["MQ4_CH4_ppm"]==6000
        report["pi_forwarder"][name]="accepted"
report["example_mq4_volts"]=round(float(raw.split(",")[3])*4.096/32768*2,8)
assert report["example_mq4_volts"]==3.8

data=json.loads((HERE/"replay.json").read_text())["gas"]
report["grids"]={}
for key,sensor in [("ch4","MQ-4"),("co","MQ-7")]:
    line=next(t for t in doc.splitlines() if t.startswith("| "+sensor+" |"))
    fields=[s.strip() for s in line.split("|")]
    lo,hi=map(int,re.findall(r"\d+",fields[3].replace(",","")))
    pi_bands=[int(s.replace(",","").split()[0]) for s in fields[4:6]]
    modes=data[key]["modes"]
    full=modes["full"]["rows"]
    assert full==modes["waiting"]["rows"]
    rules={r[0]:r[2] for r in modes["rules"]["rows"]}
    assert len(full)==len(rules)==101
    rank={"none":0,"warning":1,"critical":2}
    part={}
    for name,rows in [("complete",full),("within_documented_range",[r for r in full if lo<=r[0]<=hi])]:
        part[name]=dict(points=len(rows),display=Counter(r[2] for r in rows),
            flags=sum(r[3] for r in rows),model_higher_ppm=[r[0] for r in rows if r[1]>rank[rules[r[0]]]])
    report["grids"][key]=dict(documented_ppm=[lo,hi],pi_starting_values_ppm=pi_bands,
        service_first_warning_and_critical_grid_points=[min(x for x in rules if rules[x]==s)
                                                       for s in ("warning","critical")],
        excluded_below_ppm=[r[0] for r in full if r[0]<lo],**part)
ch4,co=(report["grids"][k]["within_documented_range"] for k in ("ch4","co"))
assert ch4["points"]==99 and ch4["flags"]==90
assert ch4["display"]=={"none":9,"warning":39,"critical":51}
assert co["points"]==81 and co["model_higher_ppm"]==[20,21,22,23,24,47,48,49]
print(json.dumps(report,indent=2))
(HERE/"hardware_checks.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf8")
