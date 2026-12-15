"""Optional integration check. Run with python -m mine_display.industrial.check_touch /path/to/chrome."""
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
        problems = js("""[...document.querySelectorAll('header,#banner,#cause b,.matrix,.column,.metric,.cell,.cell b,nav,.node,.menu,.heading')].
          filter(e=>e.scrollHeight>e.clientHeight+1||e.scrollWidth>e.clientWidth+1).map(e=>e.outerHTML.slice(0,100))""")
        if len(sys.argv) > 2:
            out = Path(sys.argv[2]) / (name + ".png")
            out.write_bytes(base64.b64decode(call("Page.captureScreenshot", format="png")["data"]))
        print(name, problems, flush=True)
        assert not problems, problems

    call("Runtime.enable")
    call("Emulation.setTouchEmulationEnabled", enabled=True)
    call("Emulation.setDeviceMetricsOverride", width=800, height=480, deviceScaleFactor=1, mobile=False)
    call("Page.navigate", url=(HERE / "index.html").as_uri())
    time.sleep(.55)
    assert js("document.querySelectorAll('.node').length") == 3
    assert js("getComputedStyle(document.querySelector('.lamp')).animationName") == "beacon"
    assert js("""(()=>{let a=document.querySelector('.lamp').getAnimations()[0];
      let t=a.effect.getTiming().duration;
      a.pause();a.currentTime=0;let first=getComputedStyle(a.effect.target).filter;
      a.currentTime=t*.6;let dim=getComputedStyle(a.effect.target).filter;a.currentTime=0;a.play();
      return t>=1000 && first!==dim})()""")
    shot("overview")
    assert js("document.querySelectorAll('.cell.critical').length") == 1
    for width, height in [(1280,768), (390,844), (320,640)]:
        call("Emulation.setDeviceMetricsOverride", width=width, height=height, deviceScaleFactor=1, mobile=False)
        shot(f"screen{width}")
        tap(".cell.critical")
        shot(f"detail{width}")
        tap("nav button", 3)
        tap("[data-action=next]")
        assert js("page === 1")
        shot(f"models{width}")
        tap("[data-action=prev]")
        assert js("page === 0")
        tap(".brand")
    call("Emulation.setDeviceMetricsOverride", width=800, height=480, deviceScaleFactor=1, mobile=False)
    call("Emulation.setEmulatedMedia", features=[{"name":"prefers-reduced-motion","value":"reduce"}])
    assert js("getComputedStyle(document.querySelector('.lamp')).animationName") == "none"
    assert js("document.querySelector('#severity').innerText") == "CRITICAL"
    call("Emulation.setEmulatedMedia", features=[])
    tap("[data-action=summary]")
    shot("summary")
    assert "Node 02" in js("document.querySelector('.menu').innerText")
    tap(".brand")
    tap("#banner")
    shot("alerts")
    assert js("document.querySelectorAll('.menu').length") == 2
    tap(".menu", 0)
    shot("detail")
    tap(".heading button", 1)
    shot("compare")
    tap(".brand")
    tap("#scope")
    tap("[data-action=fields]")
    assert js("document.querySelectorAll('.menu').length") == 65
    tap(".menu", 2)
    assert js("document.querySelectorAll('.menu').length") == 3
    tap(".brand")
    for i in range(3):
        tap(".node", i)
        assert js("document.querySelector('h1').innerText").endswith(str(i+1))
        shot("node")
        tap("[data-action=raw]")
        assert js("document.querySelectorAll('.menu').length") == 30
        tap(".heading button")
        tap("[data-action=select]")
        assert js("document.querySelectorAll('.node').length") == 1
        assert js("document.querySelector('#banner').className") == "critical"
        tap(".brand")
    for tab, pages in [(1,4),(2,4),(3,7)]:
        tap("nav button", tab)
        for p in range(pages):
            shot(f"tab{tab}_{p}")
            tap("[data-action=next]")
    tap("[data-action=groups]")
    tap("[data-action=registry-list]")
    tap(".menu")
    shot("registry")
    assert js("document.querySelectorAll('.menu').length") == 22
    tap("[data-action=multi]")
    shot("presence")
    assert js("document.querySelectorAll('.menu').length") == 8
    tap("nav button", 4)
    tap("[data-action=check]")
    shot("safety")
    assert "1 / 3" in js("document.querySelector('h1').innerText")
    for i in (1,2,3,4):
        tap("#mode")
        shot("settings")
        tap("[data-action=scene]", i)
        shot("scene"+str(i))
        assert js("getComputedStyle(document.querySelector('.lamp')).animationName") == "none"
        assert js("document.querySelector('#banner').className") == ["", "warning", "normal", "fault", "danger"][i]

    def update(drop=False, fault=False):
        rows = []
        now = datetime.now(timezone.utc).isoformat()
        for i in range(1, 7 if not drop else 6):
            readings = dict(MQ4_CH4_ppm=300, MQ7_CO_ppm=8, PM25_Dust_ugm3=12, temp=21,
                            humidity=58, vibration_pulses=2, min_distance=1.2, H2S_ppm=22 if i == 6 and not fault else 1)
            rows.append(dict(timestamp=now, node_id=f"NODE_{i}", tunnel_id="East", readings=readings))
        payload = {"nodes": rows, "system": {"health": "fault"}} if fault else rows
        (directory / "nodes.json").write_text(json.dumps(payload), encoding="utf8")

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
    assert "Node 6" in js("document.querySelector('#cause').innerText")
    assert "Hydrogen sulfide" in js("document.querySelector('.matrix').innerText")
    tap("[data-action=next-block]")
    tap("nav button", 1)
    shot("feed_gases")
    assert js("document.querySelector('.cell.critical b').innerText") == "22"
    update(True)
    time.sleep(1.4)
    shot("loss")
    assert js("document.querySelectorAll('.node')[2].innerText.includes('Signal lost')")
    assert js("document.querySelector('#banner').className") == "critical"
    update()
    time.sleep(1.5)
    assert js("document.querySelector('.cell.critical b').innerText") == "22"
    update(fault=True)
    time.sleep(1.3)
    assert js("alerts[0].key==='health' && document.querySelector('#banner').className==='fault'")
    tap("#banner")
    tap(".menu", 0)
    assert js("overlay==='settings'")
    tap(".brand")
    # The independent watchdog must expire readings even if fetch never completes.
    js("window.fetch=()=>new Promise(()=>{})")
    time.sleep(5)
    assert js("[...document.querySelectorAll('.cell b')].every(e=>e.innerText==='—')")
    shot("stale")


def main():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as temp:
        directory = Path(temp)
        with ThreadingHTTPServer(("127.0.0.1", 0), DisplayHandler) as server:
            server.snapshot = directory / "nodes.json"
            server.models = None
            threading.Thread(target=server.serve_forever, daemon=True).start()
            proc = subprocess.Popen([sys.argv[1], "--headless=new", "--disable-gpu",
                "--disable-background-networking", "--no-first-run", "--no-default-browser-check",
                "--remote-debugging-port=0", "--user-data-dir="+temp, "about:blank"],
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            try:
                port = directory / "DevToolsActivePort"
                for _ in range(100):
                    try:
                        endpoint = port.read_text().splitlines()[0]
                        break
                    except (FileNotFoundError, PermissionError, IndexError):
                        time.sleep(.1)
                else:
                    raise TimeoutError("Chrome did not open its debugging port")
                target = json.load(urllib.request.urlopen("http://127.0.0.1:"+endpoint+"/json/list"))[0]
                with connect(target["webSocketDebuggerUrl"], max_size=None) as ws:
                    exercise(ws, directory, server.server_port)
            finally:
                server.shutdown()
                proc.terminate()
                proc.wait(timeout=20)


if __name__ == "__main__":
    main()
