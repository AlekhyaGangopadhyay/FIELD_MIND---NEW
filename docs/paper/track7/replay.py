"""Time the actual local service under two deterministic language-worker conditions."""
import json
import os
import platform
from pathlib import Path
import sys
import threading
import time
from collections import Counter
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[2]))
os.environ["HF_HUB_OFFLINE"]="1"
from unified_demo.live_hub import LiveHub,LiveModels

class Rules:
    installed=[]
    def forget(self,key):
        pass
    def predict(self,*args):
        return {},[],[]

class Blocked:
    def __init__(self):
        self.enter=threading.Event()
        self.release=threading.Event()
    def chat_live(self,*args):
        self.enter.set()
        if not self.release.wait(120):
            raise TimeoutError()
        return "test"

def absent():
    raise RuntimeError("No language model for this trial")

def run(models,mode,gas,channel,step):
    waiting=Blocked()
    hub=LiveHub(models,(lambda:waiting) if mode=="waiting" else absent)
    measured=[]
    status=[]
    last=0
    try:
        for repeat in range(6):
            for i in range(101):
                stamp=time.time_ns()//1_000_000
                while stamp<=last:
                    time.sleep(.001)
                    stamp=time.time_ns()//1_000_000
                last=stamp
                row=dict(timestamp=stamp,node_id="test",tunnel_id="lab",readings={channel:i*step})
                start=time.perf_counter_ns()
                receipt=hub.ingest(row)
                frame=hub.frame("hmi")
                delta=time.perf_counter_ns()-start
                if repeat==0 and i==0:
                    if mode=="waiting":
                        assert waiting.enter.wait(10)
                    else:
                        with hub.condition:
                            assert hub.condition.wait_for(lambda:hub.analysis["state"]=="unavailable",10)
                if repeat:
                    assert frame["assistant"]["state"]==("generating" if mode=="waiting" else "unavailable")
                    measured.append(delta)
                assert receipt["accepted"]==1
                node,=frame["nodes"]
                assert node["timestamp"]==stamp and not node["failed"]
                value=node["predictions"].get(gas+"_severity")
                if mode!="rules":
                    assert "severity_"+gas in node["ran"] and value in (0,1,2)
                else:
                    assert value is None
                current=next((a["severity"] for a in node["alerts"] if a["key"]==channel),"none")
                detail=[i*step,value,current,channel in node["disagreements"]]
                if not repeat:
                    status.append(detail)
                else:
                    assert detail==status[i]
    finally:
        hub.close()
        waiting.release.set()
        hub.worker.join(timeout=5)
    return dict(rows=status,ns=measured,n=len(measured),
                median_ms=float(np.median(measured)/1e6),p95_ms=float(np.percentile(measured,95)/1e6))

def main():
    models=LiveModels()
    o=dict(platform=platform.system(),python=platform.python_version(),gas={})
    if os.name=="nt":
        import winreg
        key=winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
        o["cpu"]=winreg.QueryValueEx(key,"ProcessorNameString")[0].strip()
    for gas,channel,step in [("ch4","MQ4_CH4_ppm",100),("co","MQ7_CO_ppm",1)]:
        by_mode={}
        for mode in ("rules","full","waiting"):
            m=Rules() if mode=="rules" else models
            data=run(m,mode,gas,channel,step)
            by_mode[mode]=data
            print(gas,mode,data["median_ms"],data["p95_ms"],flush=True)
        assert by_mode["full"]["rows"]==by_mode["waiting"]["rows"]
        if gas=="ch4":
            assert by_mode["full"]["rows"]==json.loads((HERE.parent/"results.json").read_text())["methane_sweep"]
        rank=["none","warning","critical"]
        counts=Counter()
        for (_,_,rule,_),(ppm,y,display,flag) in zip(by_mode["rules"]["rows"],by_mode["full"]["rows"]):
            r=rank.index(rule)
            assert max(r,y)==rank.index(display)
            counts[(rule,rank[y],display,flag)]+=1
        combos=[[*k,v] for k,v in counts.items()]
        print(combos,flush=True)
        o["gas"][gas]=dict(modes=by_mode,rule_model_display_disagreement_n=combos)
    (HERE/"replay.json").write_text(json.dumps(o,indent=2,allow_nan=False)+"\n",encoding="utf8")

if __name__=="__main__":
    main()
