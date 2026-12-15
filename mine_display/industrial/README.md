# FIELD-MIND mine display

Use the [Pi to Jetson deployment guide](../PI.md) for live USB ingestion, sensor inference and GGUF chat on both displays.

See the [Raspberry Pi guide](../PI.md) for the lightweight deployment, sensor agent connection and supported timestamps.

Open [index.html](index.html) directly in a current browser. Select **Display settings → Full screen** for the 5-inch 800 × 480 HDMI touchscreen. The offline demo starts with three simulated nodes, a critical methane alarm on Node 02 and a carbon monoxide warning on Node 03. Tap **DEMO** to switch scenarios.

![Three nodes on the 800 × 480 display](preview.png)

## Reading the screen

- The top strip always shows the most urgent alert across **all** nodes, even when viewing one node. Tap the strip for every affected location, value and status. Tap **Listen** to hear alerts, checklists or a reading detail if the browser has an offline English voice.
- **Overview** compares three nodes at a time. The default rows show methane, carbon monoxide, fine dust, temperature and vibration. Other alarming readings can replace default rows. For more nodes, tap the node range above the row labels or use **All nodes** to jump to any group.
- **Site summary** shows the most urgent node for each numeric channel. Ties use the highest reading, except for oxygen, air velocity, clearance and wall speed where they use the lowest. Missing samples do not contribute to the calculation. Tap any row label to compare a single measurement across all nodes.
- Tap a **node header** for all readings, model outputs, gas models and other fields. **Only this node** keeps that node selected across tabs. The FIELD-MIND logo returns to all nodes. **All nodes → Compare any value** includes additional fields and individual elements of sensor arrays.
- Tap a **value** for its exact input, available project rule and recent range. Each trend is scaled independently over up to 32 samples. Small changes may look large. The display can convert temperature to °F. Rule text keeps the original °C units.
- **Gases**, **Mine** and **Models** have page arrows and a page picker. **Safety** has three shift reminders. Check marks last until reset or reload.

| Indicator | Meaning |
| --- | --- |
| Red octagon and red lamp | Critical or emergency. The small lamp pulses every 1.25 seconds. With reduced motion enabled it stays lit. |
| Orange triangle | Danger reported by the source |
| Amber triangle | Warning, or a model result requiring review |
| Purple signal symbol | Sensor or feed fault |
| Green check | No active alarm reported for that node or reading |
| Dash | No usable sample or result |
| Reading only | No severity rule assigned to this channel |

A missing feed clears the readings. Previous alarms stay marked as last reported until new data arrives. A green check cannot confirm that a location is safe.

## Connect local telemetry

From the repository root, run one of the following commands and open [the local display](http://127.0.0.1:8765/). The first command uses incoming predictions and project rules. The second also loads the installed gas models with the project’s Python ML dependencies.

```sh
python mine_display/industrial/serve.py path/to/nodes.json
python mine_display/industrial/serve.py path/to/nodes.json --models
```

The server listens only on loopback. The producer should atomically replace the file with one current record per node, ideally every two seconds. A single observation, a JSON array, or an object containing a `nodes` array is supported. Use the timezone-aware acquisition time. Dates in the example are illustrative and will expire.

```json
{
  "nodes": [
    {
      "timestamp": "2026-12-15T07:00:00+00:00",
      "tunnel_id": "Tunnel 01",
      "node_id": "Node 01",
      "readings": {
        "MQ4_CH4_ppm": 342, "MQ7_CO_ppm": 7, "MG811_CO2_ppm": 460,
        "H2_ppm": 5, "MQ136_H2S_ppm": 1, "MQ135_NH3_ppm": 3,
        "MQ2_LPG_ppm": 20, "CNG_ppm": 4, "MQ135_NOx_ppm": 1,
        "MQ3_Benzene_ppm": 0.2, "PM25_Dust_ugm3": 18,
        "temp": 24, "humidity": 64, "vibration_pulses": 2, "min_distance": 2.7
      },
      "predictions": {"shock_level": 0, "co_severity": 0}
    },
    {
      "timestamp": "2026-12-15T07:00:00+00:00",
      "tunnel_id": "Tunnel 01",
      "node_id": "Node 02",
      "readings": {
        "MQ4_CH4_ppm": 6200, "MQ7_CO_ppm": 8, "PM25_Dust_ugm3": 20,
        "temp": 23, "humidity": 55, "vibration_pulses": 3, "min_distance": 2.1
      },
      "levels": {"MQ4_CH4_ppm": "critical"},
      "status": "CRITICAL"
    }
  ]
}
```

The adapter uses the newest record for each tunnel and node pair. It expects the seven core channels shown for Node 02. Other channels are optional. The [catalog](../catalog.js) gives units and display names. The adapter also accepts the [simulator](../../unified_demo/streaming_safety_simulation.py) record format, optional `levels` keyed by reading, and `alerts` containing `key`, `severity` and an optional `title`. A saved simulation history is not current telemetry.

The browser polls once per second and expires each sample after six seconds, a prototype setting for two-second updates. Omitted nodes remain visible with signal loss during the session. A full reload starts discovery again. The browser does not fall back to simulated measurements on feed failure.

## Models and interpretation

The [registry](../../gas_sensors/models/model_registry.json) contains 22 entries. The 12 included files cover the eight-gas detector, five severity models, ammonia and CO₂ hazards, smoke and heat, the clean-air baseline, sensor warm-up and the MQ4 classifier. The two older combined hazard models and eight tournament variants have registry entries without local files. Their incoming results can still be displayed. A missing result is distinct from a negative result.

[Local inference](../gas_models.py) skips incomplete input vectors. The baseline and warm-up require all eight raw features from the baseline registry entry. MQ4 classification needs the 128 feature values or a `mq4_features` array. The eight-gas detector requires all eight concentrations. Detection probabilities describe presence, not severity. Upstream predictions are retained alongside conflicting local outputs under `local.*`. The most urgent alarm takes precedence.

The display combines the [repository evaluator](../../faiss_rag/safety_evaluator.py), [gas model bands](../../gas_sensors/models/model_registry.json), [multi-node demo](../../unified_demo/multi_node_safety_hub.py), [shock monitor](../../vibration/structural_monitor.py) and source alerts. These are project settings, not validated site limits. The rules and models can disagree. Some scikit-learn artifacts were saved with 1.6.0 and produced version warnings under 1.9.0. Validate the deployment environment and model accuracy before relying on results.

This prototype has no external alarm relay, distress call, machinery control or entry authorization. Use approved instruments and site procedures. The [emergency training guide](https://arlweb.msha.gov/REGS/complian/guides/ig-110.pdf) informed the reminders. The lamp uses a small, slow pulse in line with [W3C flashing guidance](https://www.w3.org/WAI/WCAG22/Understanding/three-flashes-or-below-threshold.html). Check the actual touchscreen, readability, touch calibration, audio and alert procedures with site personnel before underground use.

## Verification

```sh
python -m unittest mine_display.industrial.test_serve -v
python -m mine_display.industrial.check_touch /path/to/chrome
```

Set the environment variable `FIELD_MIND_CHECK_MODELS=1` for the model inference test. The optional browser test requires Chrome and Python’s `websockets` package. Pass an existing output directory as its second argument to save screenshots.
