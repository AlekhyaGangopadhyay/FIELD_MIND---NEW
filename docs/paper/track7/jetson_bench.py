"""Optional offline Jetson bench. Uses the local GGUF and synthetic packets in process.
No network listeners, display updates, or changes to power settings.
"""
import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import threading
import time

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
sys.path.insert(0,str(ROOT))
os.environ["HF_HUB_OFFLINE"]="1"

def parse_stats(line):
    ram=re.search(r"\bRAM\s+(\d+)/(\d+)MB",line)
    power=re.search(r"\bVDD_IN\s+(\d+)mW/",line)
    return {"system_ram_mb":int(ram[1]) if ram else None,
            "vdd_in_mw":int(power[1]) if power else None}

@contextmanager
def sample_hardware(output,state):
    exe=shutil.which("tegrastats")
    if not exe:
        output["telemetry_status"]="tegrastats unavailable"
        yield
        return
    samples=output["samples"]=[]
    proc=subprocess.Popen([exe,"--interval","200"],stdout=subprocess.PIPE,text=True,errors="replace")
    def reader():
        for line in proc.stdout:
            samples.append(dict(phase=state[0],wall_ns=time.time_ns(),**parse_stats(line)))
    thread=threading.Thread(target=reader,daemon=True)
    thread.start()
    try:
        yield
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        thread.join(timeout=2)
        output["telemetry_status"]="sampled" if samples else "no samples"
        output["by_phase"]={}
        for phase in sorted({s["phase"] for s in samples}):
            rows=[s for s in samples if s["phase"]==phase]
            ram=[s["system_ram_mb"] for s in rows if s["system_ram_mb"] is not None]
            power=[s["vdd_in_mw"] for s in rows if s["vdd_in_mw"] is not None]
            output["by_phase"][phase]=dict(peak_system_ram_mb=max(ram,default=None),
                  mean_vdd_in_mw=sum(power)/len(power) if power else None, power_samples=len(power))

def generate(runner,trial):
    llm=runner._llm
    prompt=runner.format_chat_prompt("Report only the supplied simulated readings and their units.",
        f"Test {trial}. Node 02, methane 6000 ppm, CO 9 ppm. Repeat both measurements and list missing information.")
    tokens=llm.tokenize(prompt.encode("utf8"))
    llm.reset()
    times=[]
    start=time.perf_counter()
    stream=llm.generate(tokens,temp=0.15,top_p=.9,reset=True)
    try:
        for token in stream:
            t=time.perf_counter()
            if token==llm.token_eos():
                break
            times.append(t)
            if len(times)>=64:
                break
    finally:
        stream.close()
    if not times:
        raise RuntimeError("No generated tokens")
    return dict(input_tokens=len(tokens),output_tokens=len(times),first_token_ms=(times[0]-start)*1000,
                tokens_per_second=(len(times)-1)/(times[-1]-times[0]) if len(times)>1 else None)

def run(model,output):
    from jetson_preflight import live_model_path
    path=live_model_path(ROOT,model)
    if not path.is_file():
        raise FileNotFoundError("Supply the installed GGUF using --model or FIELDMIND_GGUF")
    board=Path("/proc/device-tree/model")
    if not board.is_file() or "jetson" not in board.read_text().lower():
        raise RuntimeError("Use the physical Jetson for this test")
    from reasoning_core.llm_runner import OfflineLLMRunner
    from unified_demo.live_hub import LiveModels,LiveHub
    import llama_cpp
    if output.exists():
        raise FileExistsError("Choose a new --output path for this run")
    report=dict(board=board.read_text().strip("\0"),platform=platform.platform(),
                model=path.name,file_bytes=path.stat().st_size,llama_cpp=llama_cpp.__version__)
    phase=["idle"]
    with sample_hardware(report,phase):
        time.sleep(10)
        phase[0]="sensor_load"
        models=LiveModels()
        hold=threading.Event()
        class Waiter:
            def chat_live(self,*args):
                hold.wait()
                return "bench"
        hub=LiveHub(models,Waiter)
        runner=OfflineLLMRunner(model_path=str(path),workspace_root=ROOT,lazy_load=True)
        records=report["alarms"]=[]
        stop=threading.Event()
        failures=[]
        def packets():
            try:
                while not stop.is_set():
                    current=phase[0]
                    stamp=time.time_ns()//1_000_000
                    row=dict(timestamp=stamp,node_id="bench",tunnel_id="test",readings={"MQ4_CH4_ppm":6000})
                    start=time.perf_counter_ns()
                    hub.ingest(row)
                    frame=hub.frame("hmi")
                    elapsed=time.perf_counter_ns()-start
                    node,=frame["nodes"]
                    if node["failed"] or node["timestamp"]!=stamp or "severity_ch4" not in node["ran"]:
                        raise RuntimeError("Measurement or inference failed")
                    if not any(x["key"]=="MQ4_CH4_ppm" and x["severity"]=="critical" for x in node["alerts"]):
                        raise RuntimeError("Lost the methane alert")
                    records.append(dict(phase=current,time_ms=stamp,latency_ms=elapsed/1e6))
                    stop.wait(.1)
            except Exception as exc:
                failures.append(repr(exc))
        phase[0]="sensor_only"
        worker=threading.Thread(target=packets,daemon=True)
        worker.start()
        try:
            time.sleep(10)
            phase[0]="gguf_load"
            start=time.perf_counter()
            if not runner.ensure_loaded():
                raise RuntimeError(runner.health()["load_error"])
            report.update(load_seconds=time.perf_counter()-start,context=runner.n_ctx,
                          requested_gpu_layers=runner.n_gpu_layers,threads=runner.n_threads)
            phase[0]="warmup"
            report["warmup"]=generate(runner,0)
            phase[0]="concurrent"
            report["generation"]=[generate(runner,i+1) for i in range(5)]
        finally:
            stop.set()
            worker.join(timeout=10)
            hub.close()
            hold.set()
            hub.worker.join(timeout=5)
            runner.unload()
        if failures or worker.is_alive():
            raise RuntimeError(failures or "Alarm test did not stop")
    for key in ("sensor_only","concurrent"):
        ms=sorted(r["latency_ms"] for r in records if r["phase"]==key)
        if not ms:
            raise RuntimeError("No samples in "+key)
        report[key+"_latency"]=dict(n=len(ms),p95_ms=ms[(95*len(ms)-1)//100])
    with output.open("x",encoding="utf8") as f:
        json.dump(report,f,allow_nan=False,indent=2)
    print(output)

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model",help="GGUF path, otherwise use live service discovery")
    parser.add_argument("--output",type=Path,default=HERE/"jetson-results.json")
    args=parser.parse_args()
    run(args.model,args.output)
