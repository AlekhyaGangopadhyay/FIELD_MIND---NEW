# FIELD-MIND · underground display

Use the [Pi to Jetson deployment guide](../PI.md) for live USB ingestion, sensor inference and GGUF chat on both displays.

See the [Raspberry Pi guide](../PI.md) for the lightweight deployment, sensor agent connection and supported timestamps.

Open [index.html](index.html) locally to run the offline **DEMO**. Choose **Menu → Display → Full screen**. The startup example shows a rising methane reading on Node 02. Use **Menu → Display → Demo scenarios** to try a critical event, warning, normal readings, signal loss or a clearance alert.

![Simulated 5-inch display](preview.png)

This is an interface prototype for site review. Use approved instruments and emergency procedures. The demo cannot dispatch help or calibrate equipment. Site validation of alarms, hardware and the controller is outstanding.

## Operation

The top row shows the data mode, system health or reporting node count, LoRa or mesh reception, battery and the local clock. A dash means the reading is unavailable. The banner prioritizes critical alarms across every node, including while inspecting other locations.

- A reading tile shows one source at a time. The most severe reported channel wins. Ties use the lowest oxygen and air velocity, and the highest methane, CO and temperature. Tap a tile for its location, range, trend and available project rule. **All nodes** in the detail view compares that channel across nodes.
- Trends use the latest value in each ten-second interval for the last 15 or 30 minutes. Each line has its own vertical scale. A small change may look large. Missing data breaks the line. Live history builds from the time the page is opened.
- **All nodes** on the overview lists every known node. Select one for core values, gases, environment, models, raw inputs and the gas registry. **Menu → Compare** includes extra producer fields. **Shift checks** are session reminders only. **Listen** uses an installed local English voice if available.
- Gray indicates no reported alarm. Amber triangles mark cautions, a broken signal marks a fault and a magnifier marks a review. A diamond marks danger. The critical banner reverses to black on red with an octagon. Only the unacknowledged critical icon flashes, once every 1.25 seconds. Reduced motion keeps it steady.
- **Acknowledge → select alarm → Acknowledge** records local review. The condition stays visible. A severity change, lost signal or a recurrence after clearing requires fresh review. Reloading resets local history, acknowledgements and shift checks.

## Touchscreen and physical keys

Use 800 × 480 landscape, full screen, 100% scaling. At 5 inches diagonal and square pixels, 112 pixels measure about 15.2 mm. At this resolution the dock buttons measure 124 × 112 pixels and reading tiles measure 256 × 115 pixels, separated by 8 pixels. Measure the active area on the installed panel and verify alignment, glove operation, glare and vibration.

| Input | Action |
| --- | --- |
| F1 | Home or back one screen |
| F2 | Menu |
| F3 | Alarm list and review |
| F4 | SOS request and confirmation, also available while locked |
| F5 | Choose a node and sensor, then confirm a calibration request |
| F6 | Lock or open the unlock confirmation |
| Arrow keys, Enter, Escape | Move focus, select, return |

Map the six soft keys and encoder to keyboard events using the host's input driver. Map encoder turns to left/right and the push switch to Enter. Check that the host kiosk delivers these keys to the page. This package does not include GPIO firmware.

## Connect the local feed

Run from the repository root. Open [the local HMI](http://127.0.0.1:8765/) and check for **FEED** in the status row.

```sh
python mine_display/hmi/serve.py path/to/nodes.json
```

The server binds to loopback. Replace the snapshot atomically, ideally every two seconds. Supply one record, an array, or a wrapper like the example below. Replace the sample timestamp with the actual timezone-aware acquisition time. Each tunnel and node pair identifies a separate stream.

```json
{
  "system": {"battery_pct":86, "lora_rssi_dbm":-76, "health":"ok"},
  "nodes": [{
    "timestamp":"2026-12-15T07:00:00Z",
    "tunnel_id":"Tunnel 01",
    "node_id":"NODE_02",
    "readings":{
      "MQ4_CH4_ppm":350, "MQ7_CO_ppm":6, "O2_pct":20.8,
      "temp":24.1, "air_velocity_mps":1.62
    },
    "levels":{"O2_pct":"normal", "air_velocity_mps":"normal"}
  }]
}
```

- Units are ppm, percent oxygen, °C and m/s. Use acquisition timestamps with synchronized clocks. Six seconds without current data expires a node. Missing nodes, future timestamps and invalid samples never select demo values. On disconnection the display removes live values and marks prior alarms as last reported.
- Optional system inputs include `mesh_pct`, `lora_rssi_dbm`, `battery_pct`, `health` (`ok`, `degraded` or `fault`) and `timestamp`. The latest node time is used if system time is omitted.
- Provide source assessments via `levels`, such as `warning`, `critical` or `fault`, or supply `alerts` entries with `key`, `severity` and `title`. Oxygen and air velocity are display-only without source assessment. The other alarm rules come from the [project evaluator](../../faiss_rag/safety_evaluator.py) and [display adapter](../telemetry.py). Confirm all limits with the mine's safety team.
- Optional `predictions` can include model outputs. Add `--models` for local inference with project ML dependencies. The [registry](../../gas_sensors/models/model_registry.json) lists 22 models. Twelve have local artifacts. Incomplete vectors are skipped. Other outputs require upstream results. Some artifacts saved with scikit-learn 1.6.0 emit compatibility warnings on 1.9.0. Match and validate the deployment environment before interpreting results.

## Optional local controller

With a feed, requests are disabled by default. To enable handoff, supply an existing private directory watched by a separately implemented site controller.

```sh
python mine_display/hmi/serve.py path/to/nodes.json --commands path/to/outbox
```

After operator confirmation the server writes an atomic `<id>.json` containing `id`, `created_ms` and `action` (`sos` or `calibrate`). Calibration also includes `tunnel_id`, `node_id`, `key`, `sample_ms` and `reading`. The server rejects calibration if the current sample is unavailable. SOS remains independent of sensor freshness.

The controller must perform its own authorization, freshness, deduplication and equipment checks. It reports the outcome in `<id>.result.json` with a `status` of `delivered`, `completed` or `failed`. **Queued** means only that a local file exists. Delivery remains unconfirmed until a result is received. The HMI polls the latest request in the current session. **Menu → Display → Last request** reopens it. The site controller owns durable tracking, actual beacon delivery and instrument calibration.

## Design and verification

The design draws on [ISA's HMI usability guide](https://www.isa.org/standard/isa-tr101-02), [high-performance HMI examples](https://www.isa.org/getmedia/06130a38-f7af-4b35-8c9c-2c34f25c1977/The-High-Performance-HMI-Overview-v2-01.pdf#page=7) and [EEMUA 201](https://www.eemua.org/products/publications/print/eemua-publication-201). The custom palette and controls follow the project brief. No certification is claimed.

```sh
python -m unittest mine_display.hmi.test_serve
python -m mine_display.hmi.check_touch /path/to/chrome
```

Set `FIELD_MIND_CHECK_MODELS=1` to include installed model execution. The browser test uses Python's `websockets` package, a temporary local feed and a simulated controller. Supply an existing output directory as the second argument to save screenshots.
