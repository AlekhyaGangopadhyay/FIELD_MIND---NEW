"""Optional integration check. Run with python -m mine_display.hmi.check_touch /path/to/chrome."""
import base64
import json
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

from websockets.sync.client import connect

from .serve import HERE, DisplayHandler, ThreadingHTTPServer


def exercise(ws, directory, port):
    def call(name, **args):
        ws.send(json.dumps(dict(method=name, params=args, id=1)))
        while True:
            msg = json.loads(ws.recv(timeout=10))
            if msg.get("method") == "Runtime.exceptionThrown":
                raise RuntimeError(msg["params"])
            if msg.get("id") == 1:
                return msg["result"]

    def js(code):
        res = call("Runtime.evaluate", expression=code, returnByValue=True)
        if "exceptionDetails" in res:
            raise RuntimeError(res)
        return res["result"].get("value")

    def tap(selector, index=0):
        x, y = js(f"""(()=>{{let el=document.querySelectorAll('{selector}')[{index}];
            el.scrollIntoView({{block:'nearest'}});
            let r=el.getBoundingClientRect();return [r.x+r.width/2,r.y+r.height/2]}})()""")
        call("Input.dispatchTouchEvent", type="touchStart", touchPoints=[dict(x=x, y=y)])
        call("Input.dispatchTouchEvent", type="touchEnd", touchPoints=[])
        time.sleep(.08)

    def shot(name):
        time.sleep(.08)
        problems = js("""[...document.querySelectorAll('body,header,#banner,main,button,section,nav')].
          filter(e=>e.scrollHeight>e.clientHeight+1||e.scrollWidth>e.clientWidth+1).map(e=>e.outerHTML.slice(0,100))""")
        if len(sys.argv) > 2:
            out = Path(sys.argv[2]) / (name + ".png")
            out.write_bytes(base64.b64decode(call("Page.captureScreenshot", format="png")["data"]))
        print(name, problems, flush=True)
        assert not problems, problems
        assert js("""[...document.querySelectorAll('button')].every(b=>{
          const r=b.getBoundingClientRect()
          return r.width>=112 && r.height>=112 && r.bottom<=480 && r.right<=800
        })""")
        assert js("!document.querySelector('body').innerHTML.includes('>undefined</svg>')")

    call("Runtime.enable")
    call("Emulation.setTouchEmulationEnabled", enabled=True)
    call("Emulation.setDeviceMetricsOverride", width=800, height=480, deviceScaleFactor=1, mobile=False)
    call("Page.navigate", url=(HERE / "index.html").as_uri())
    time.sleep(.55)
    def key(name):
        js(f"document.dispatchEvent(new KeyboardEvent('keydown',{{key:'{name}'}}))")

    assert js("document.querySelectorAll('.metric .trace').length") == 5
    assert js("[...document.querySelectorAll('.trace path')].every(p=>p.getTotalLength()>90)")
    assert js("document.querySelector('#banner').className") == "warning"
    assert js("!document.getAnimations().length")
    shot("overview")
    tap(".metric")
    shot("detail")
    tap("[data-action=window]")
    assert js("minutes===30 && document.querySelector('.plot').innerText.includes('30 min')")
    tap("[data-action=compare]")
    shot("compare")
    tap(".metric",2)
    assert "Node 03" in js("document.querySelector('.plot').innerText")
    key("F3")
    shot("alarms")
    tap("[data-action=review]")
    shot("review")
    tap("[data-action=ack]")
    assert js("acknowledged.size===1 && alarms.length===1 && view.name==='home'")
    key("F6")
    assert js("locked && content.inert")
    shot("locked")
    key("F4")
    shot("sos")
    assert js("document.activeElement.dataset.action==='back'")
    tap("[data-action=send]")
    assert js("request.action==='sos' && request.status==='Demo'")
    key("F6")
    tap("[data-action=unlock-now]")
    assert js("!locked && !content.inert")
    key("F5")
    tap("[data-action=cal-node]")
    tap("[data-action=cal-confirm]")
    shot("calibrate")
    tap("[data-action=send]")
    assert js("request.action==='calibrate' && request.status==='Demo'")
    key("F1")
    key("F2")
    shot("menu")
    key("ArrowRight")
    key("Enter")
    shot("browse")
    assert js("view.name==='browse'")
    key("Escape")
    tap("[data-action=safety]")
    tap("[data-action=check]")
    assert js("completed.size===1")
    shot("checks")
    tap("[data-action=reset]")
    assert js("!completed.size")
    key("F2")
    tap("main [data-action=nodes]")
    shot("nodes")
    tap("[data-action=node]",1)
    shot("node")
    for group in ["Gases","Mine","Models","Registry","Raw"]:
        tap(f'[data-arg="{group}"]')
        pages = 0
        while True:
            pages += 1
            shot(f"{group}{pages}")
            if js("!document.querySelector('.next:enabled')"):
                break
            tap(".next")
        assert pages >= 4
        key("F1")
    for i,level in [(2,"normal"),(3,"fault"),(4,"danger"),(0,"critical")]:
        key("F2")
        tap("[data-action=settings]")
        tap("[data-action=scenes]")
        tap("[data-action=scene]",i)
        shot(level)
        assert js("document.querySelector('#banner').className")==level
        assert js("document.getAnimations().length")==int(i==0)
    call("Emulation.setEmulatedMedia", features=[{"name":"prefers-reduced-motion","value":"reduce"}])
    assert js("!document.getAnimations().length")
    assert js("document.querySelector('#severity').innerText") == "CRITICAL"
    call("Emulation.setEmulatedMedia", features=[])
    key("F3")
    tap("[data-action=review]")
    tap("[data-action=ack]")
    assert js("alarms[0].severity==='critical' && !document.getAnimations().length")
    js("scene=2;demoUpdate();scene=0;demoUpdate()")
    assert js("!acknowledged.size && document.getAnimations().length===1")
    js("scene=2;receive(demoSnapshot(0,Date.now()),{system:{timestamp:Date.now(),health:'fault'}})")
    assert js("alarms[0].key==='health' && $('banner').className==='fault'")

    def update(drop=False):
        rows = []
        now = datetime.now(timezone.utc).isoformat()
        for i in range(1, 7 if not drop else 6):
            readings = dict(MQ4_CH4_ppm=300, MQ7_CO_ppm=8, PM25_Dust_ugm3=12, temp=21,
                            O2_pct=20.7, air_velocity_mps=1.8, humidity=58, vibration_pulses=2, min_distance=1.2, H2S_ppm=22 if i == 6 else 1)
            rows.append(dict(timestamp=now, node_id=f"NODE_{i}", tunnel_id="East", readings=readings))
        data = dict(nodes=rows, system=dict(battery_pct=53, mesh_pct=82, health="ok"))
        (directory / "nodes.json").write_text(json.dumps(data), encoding="utf8")

    update()
    call("Page.navigate", url=f"http://127.0.0.1:{port}/")
    time.sleep(.7)
    shot("feed")
    assert js("typeof demoSnapshot==='undefined'")
    # An unchanged snapshot must not replace the node array or render a new trend.
    js("window.beforePoll=nodes")
    time.sleep(1.15)
    assert js("nodes===window.beforePoll && nodes[0].timestamp!==null")
    # Force an incomplete write, then restore exactly the same bytes (same ETag).
    path = directory / "nodes.json"
    original = path.read_bytes()
    path.write_text("{", encoding="utf8")
    time.sleep(1.2)
    assert js("nodes.every(n=>!n.timestamp && !Object.keys(n.readings).length)")
    path.write_bytes(original)
    time.sleep(1.2)
    assert js("nodes.every(n=>n.timestamp)")
    update()
    assert js("$('battery').innerText==='53%' && $('signal').innerText.includes('82%')")
    assert "Node 6" in js("document.querySelector('#cause').innerText")
    assert "Hydrogen sulfide" in js("document.querySelector('#cause').innerText")
    key("F4")
    tap("[data-action=send]")
    time.sleep(.3)
    assert js("request.status==='Queued'")
    token=js("request.id")
    assert json.loads((directory / (token+".json")).read_text())["action"]=="sos"
    (directory / (token+".result.json")).write_text('{"status":"delivered"}')
    tap("[data-action=refresh]")
    assert js("request.status==='Delivered'")
    update()
    key("F5")
    tap("[data-action=cal-node]")
    tap("[data-action=cal-confirm]")
    tap("[data-action=send]")
    time.sleep(.3)
    token=js("request.id")
    command=json.loads((directory / (token+".json")).read_text())
    assert command["node_id"]=="NODE_1" and command["key"]=="MQ4_CH4_ppm"
    key("F1")
    update(True)
    time.sleep(1.4)
    shot("loss")
    assert js("alarms[0].last && nodes.length===6 && !nodes[5].timestamp")
    update()
    time.sleep(1.5)
    assert js("!alarms[0].last && nodes[5].timestamp")
    # The independent watchdog must expire readings even if fetch never completes.
    js("window.fetch=()=>new Promise(()=>{})")
    time.sleep(5)
    assert js("[...document.querySelectorAll('.metric b')].every(e=>e.innerText==='—')")
    assert js("$('battery').innerText==='—'")
    shot("stale")
    key("F5")
    assert js("!document.querySelector('[data-action=cal-node]:enabled')")
    key("F4")
    assert js("document.querySelector('[data-action=send]:enabled')!==null")
    stale = dict(action="calibrate", key="MQ4_CH4_ppm", node=json.dumps(["East","NODE_1"]))
    url = f"http://127.0.0.1:{port}"
    post = urllib.request.Request(url+"/commands", data=json.dumps(stale).encode(),
                                  headers={"Content-Type":"application/json","Origin":url})
    try:
        urllib.request.urlopen(post)
    except urllib.error.HTTPError as exc:
        assert exc.code == 503
    else:
        raise AssertionError("Stale calibration was accepted")


def main():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as temp:
        directory = Path(temp)
        with ThreadingHTTPServer(("127.0.0.1", 0), DisplayHandler) as server:
            server.snapshot = directory / "nodes.json"
            server.models = None
            server.commands = directory
            threading.Thread(target=server.serve_forever, daemon=True).start()
            proc = subprocess.Popen([sys.argv[1], "--headless=new", "--disable-gpu",
                "--disable-background-networking", "--no-first-run", "--no-default-browser-check",
                "--remote-debugging-port=0", "--user-data-dir="+temp, "about:blank"],
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            try:
                port = directory / "DevToolsActivePort"
                for _ in range(100):
                    if port.exists():
                        break
                    time.sleep(.1)
                endpoint = port.read_text().splitlines()[0]
                target = json.load(urllib.request.urlopen("http://127.0.0.1:"+endpoint+"/json/list"))[0]
                with connect(target["webSocketDebuggerUrl"], max_size=None) as ws:
                    exercise(ws, directory, server.server_port)
            finally:
                server.shutdown()
                proc.terminate()
                proc.wait(timeout=20)


if __name__ == "__main__":
    main()
