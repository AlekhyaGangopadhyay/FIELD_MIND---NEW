# FIELD-MIND on Raspberry Pi

Use Python 3.10 or newer and a recent Chromium browser. Extract the whole ZIP into an empty directory. Run commands from the directory containing this guide in the archive, or from the repository root in a checkout. The browser and Python interpreter are installed separately. The server uses the standard library, the project evaluator and the registry metadata. No pip install, network connection, model weights or build step is needed on the Pi.

## Start one display

For the dark HMI, run the following command with your producer's snapshot path.

```sh
python3 mine_display/hmi/serve.py /dev/shm/fieldmind-nodes.json
```

For the comparison matrix, use this command instead.

```sh
python3 mine_display/industrial/serve.py /dev/shm/fieldmind-nodes.json
```

Open [the local display](http://127.0.0.1:8765/) in one tab. For a dedicated 800 x 480 panel, you can run `chromium --kiosk http://127.0.0.1:8765/` in a separate terminal in the graphical session. The servers listen on loopback. Use `--port 8766` on a second server if both must run at once. Keep one browser open for the lowest overhead. Directly opening either index.html runs a simulated **DEMO**.

Use a private, writable runtime directory for the producer if available. The example uses Linux shared memory to reduce SD card writes. Files there disappear on reboot. Start the producer again after restart. A missing file displays a fault and the server keeps polling. The display does not connect to serial, radio or GPIO devices by itself.

## Connect a producer

Write one snapshot of all active nodes about every two seconds. Use one writer, stable string locations and the actual measurement time. The display reads a single JSON object, an array of rows, or an object with a `nodes` array and optional `system`. Do not feed an accumulating log or change the timestamps on old samples. Clocks must agree. Timestamps may be timezone-aware ISO 8601 or Unix seconds or milliseconds. Future and six-second-old samples are unavailable. Omitted nodes show signal loss. A new session starts discovery again.

This function can run in the acquisition process. Supply the raw sensor dictionary and model output dictionary from the same measurement. Pass all nodes to a single call to `publish_snapshot` when monitoring multiple locations.

```python
from mine_display.publish import publish_snapshot

def publish_one(acquired_at, raw, predictions):
    row = dict(tunnel_id="East", node_id="NODE_01", timestamp=acquired_at,
               readings=raw, predictions=predictions)
    publish_snapshot("/dev/shm/fieldmind-nodes.json", [row])
```

For the project sensor agents, use the same acquisition time for all calls for a node. The helper preserves the raw readings separately from the agent features, which may include defaults or clamped values. Put the helper on the producer's Python path.

```python
from mine_display.publish import agent_node, publish_snapshot

def publish_agents(acquired_at, raw, agents):
    steps = [agent.step(raw, timestamp=acquired_at) for agent in agents]
    node = agent_node("East", "NODE_01", raw, *steps)
    publish_snapshot("/dev/shm/fieldmind-nodes.json", [node])
```

| Required by | Raw channels and units |
| --- | --- |
| Both | `MQ4_CH4_ppm` and `MQ7_CO_ppm` in ppm, `temp` in degrees C |
| HMI | `O2_pct` in percent and `air_velocity_mps` in m/s |
| Industrial | `PM25_Dust_ugm3` in micrograms per cubic metre, `humidity` in percent, `vibration_pulses` in pulses/s and `min_distance` in metres |

Use JSON numbers for measurements. Missing values must stay absent or null. A complete set of `US1` through `US24` in metres can supply minimum clearance. Flat hub rows with `segment_id`, `name` and an acquisition timestamp are accepted. Publish one row per location and acquisition. Multiple rows for the same location are treated as history. Only the newest eligible row is used.

Oxygen and airflow require upstream assessment for alarms. Supply `levels` keyed by channel with values such as `normal`, `warning`, `critical` or `fault`, or `alerts` with a key, severity and title. Optional system fields include `timestamp`, `battery_pct`, `mesh_pct`, `lora_rssi_dbm` and `health` (`ok`, `degraded`, `fault`). The default system timestamp comes from the newest node.

## Verify the installation

1. Run `python3 -S -m unittest mine_display.test_feed`. The full agent test is skipped without the ML environment.
2. Check [frame.json](http://127.0.0.1:8765/frame.json) and compare each node, value, unit and alarm with the producer. A 503 response means no readable snapshot is available.
3. During a bench test, pause the producer for over six seconds and verify that readings disappear. Resume with new timestamps and confirm recovery. Check the real touch panel, hardware keys and memory use under expected load.

This package is a display prototype. Project alarm rules require site validation. Use approved instruments and site procedures. The portable ZIP omits the optional ML dependencies and weights. Run without `--models`. SOS and calibration require a separate controller and are disabled by default.
