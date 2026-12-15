"""Local bench test using simulated receiver lines, real Tier-1 models and both browsers."""
import argparse
import json
import secrets
import threading
import time
from contextlib import ExitStack
from http.server import ThreadingHTTPServer
from pathlib import Path

from playwright.sync_api import sync_playwright

from mine_display.hmi.serve import DisplayHandler as HMI
from mine_display.industrial.serve import DisplayHandler as Industrial
from mine_display.jetson import Jetson
from mine_display.pi import parse_line
from mine_display.server import ThreadingHTTPServer as DisplayServer
from .live_hub import Handler, LiveHub, LiveModels, load_assistant


class TestAssistant:
    def chat_live(self, question, nodes, previous):
        return "TEST ONLY <b>text</b> " + question + " " + nodes[0]["location"]


def run(args):
    with ExitStack() as stack:
        def serve(server):
            stack.enter_context(server)
            threading.Thread(target=server.serve_forever, daemon=True).start()
            stack.callback(server.shutdown)
            return "http://127.0.0.1:" + str(server.server_port)

        api = ThreadingHTTPServer(("127.0.0.1",0), Handler)
        api.token = secrets.token_urlsafe(32)
        factory = TestAssistant if args.test_double else lambda: load_assistant(args.model)
        api.hub = LiveHub(LiveModels(), factory, interval=180)
        stack.callback(api.hub.close)
        client = Jetson(serve(api), api.token)
        stop = threading.Event()

        def produce():
            seq = 0
            while not stop.is_set():
                packet = dict(node_id="NODE_01", tunnel_id="Test", temp=22, humidity=60,
                              O2_pct=20.7, air_velocity_mps=1.5, CH4_ppm=6000 + seq,
                              CO_ppm=5, PM25_Dust_ugm3=12, vibration_pulses=2,
                              min_distance=2, ultrasonic_distance=2, **{f"US{i}": 2 for i in range(1,25)})
                client.submit(parse_line(json.dumps(packet)))
                seq += 1
                stop.wait(.75)

        thread = threading.Thread(target=produce, daemon=True)
        thread.start()
        stack.callback(thread.join, 6)
        stack.callback(stop.set)
        pw = stack.enter_context(sync_playwright())
        browser = pw.chromium.launch(headless=True, executable_path=args.chrome)
        stack.callback(browser.close)
        for variant in (HMI, Industrial):
            display = DisplayServer(("127.0.0.1",0), variant)
            display.jetson = client
            page = browser.new_page(viewport={"width":800,"height":480},has_touch=True)
            errors = []
            page.on("pageerror", lambda err: errors.append(str(err)))
            page.goto(serve(display))
            page.wait_for_function("nodes[0]?.timestamp && nodes[0].predictions.ch4_severity!=null")
            assert "critical" in page.locator("#banner").get_attribute("class")
            page.locator('[data-action="menu"]' if variant == HMI else "#mode").tap()
            page.locator('[data-action="assistant"]').tap()
            page.locator('[data-tab="models"]').tap()
            page.locator("#ai-text").wait_for()
            assert "severity_ch4" in page.locator("#ai-text").inner_text()
            assert "ultra_24" in page.locator("#ai-text").inner_text()
            page.locator('[data-tab="summary"]').tap()
            expected = "Test assistant" if args.test_double else "GGUF ready"
            page.wait_for_function("label=>document.querySelector('#ai-state').textContent.includes(label)",
                                   arg=expected, timeout=180000)
            if args.test_double:
                assert "GGUF ready" not in page.locator("#ai-state").inner_text()
            assert not page.locator("#ai-text b").count()
            page.locator('[data-tab="answer"]').tap()
            text = "Explain the methane reading for " + variant.directory.name
            page.locator("#jetson-panel input").fill(text)
            stamp = page.evaluate("nodes[0].timestamp")
            page.wait_for_function("s=>nodes[0].timestamp>s", arg=stamp)
            assert page.locator("#jetson-panel input").input_value() == text
            page.locator('#jetson-panel button[type="submit"]').tap()
            page.wait_for_function("q=>document.querySelector('#ai-text').textContent.startsWith(q)", arg=text, timeout=180000)
            assert not page.locator("#ai-text b").count()
            assert page.evaluate("document.documentElement.scrollHeight<=480 && document.documentElement.scrollWidth<=800")
            assert page.locator("#banner").is_visible()
            if args.output:
                page.screenshot(path=str(args.output / (variant.directory.name + ".png")))
            page.locator("#ai-close").tap()
            assert page.locator("main").is_visible()
            assert not errors, errors
            print(variant.directory.name, "OK", "test double" if args.test_double else "actual GGUF", flush=True)
            page.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chrome", required=True)
    parser.add_argument("--output", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--test-double", action="store_true")
    mode.add_argument("--model", help="Local GGUF path")
    run(parser.parse_args())
