# FIELD-MIND live display

The receiver sends measurements to the Raspberry Pi over USB serial. The Pi forwards records to the Jetson and serves a local Chromium screen. The Jetson runs the sensor models, evaluates project alarms and runs Qwen on a separate worker. The two displays consume the same results. A failed language model leaves readings and deterministic alarms available.

Use Python 3.10 or newer. Run each command from the root of the corresponding extracted archive or the repository root. Extract each archive into its own empty directory. The Pi needs a recent Chromium, system timezone data and the Python standard library. The Jetson needs the existing FIELD-MIND ML environment, the GGUF file and its local embedding cache.

## 1. Start the Jetson

Use the environment that ran unified_demo. Check requirements.txt against the installed Jetson builds of PyTorch, NumPy, scikit-learn, FAISS, sentence-transformers and LangGraph. The GGUF path also requires llama-cpp-python with the appropriate Jetson acceleration. Keep all-MiniLM-L6-v2 cached for offline FAISS retrieval. Verify the serialized models against the deployed library versions before use.

Generate a private token once, store it outside the repository and put the same value in FIELDMIND_TOKEN on both machines. For example, in Bash on the Jetson run the following once, then transfer the file privately to the same path on the Pi. Preserve an existing token file.

```sh
umask 077
python3 -c 'from pathlib import Path; import secrets; (Path.home()/".fieldmind-token").open("x").write(secrets.token_urlsafe(32))'
```

Set FIELDMIND_GGUF to the actual file. The example is one of the repository's documented paths. Omitting the variable enables automatic search under the project and /home/jetson/models.

```sh
export FIELDMIND_TOKEN="$(cat "$HOME/.fieldmind-token")"
export FIELDMIND_GGUF=/home/jetson/models/qwen2.5-7b-instruct-q4_k_m.gguf
export FIELDMIND_LLM_CONTEXT=1024
export HF_HUB_OFFLINE=1
python3 jetson_preflight.py --require-gguf
python3 -m unified_demo.live_hub --ttl 15
```

Run the strict preflight before starting the hub to avoid loading the model twice into unified memory. It checks Jetson identity, storage, memory, CUDA tools and the configured GGUF. It exercises local FAISS retrieval and one real generation on an empty bench snapshot. A nonzero exit means the full deployment is unverified. Sensor-only operation remains available even when the GGUF is missing. The live hub and preflight share the Qwen path search. An explicit missing path is reported without substituting another model.

Use `--model PATH` to override the environment. Use `--ekg PATH` only with a verified site graph. The demo graph is excluded from live reasoning by default. Use `--calibration PATH` for verified per-node gas references as described below. The server defaults to 127.0.0.1:8766. The model loads on the first usable sample. Keep clocks synchronized across the receiver, Pi and Jetson. The default lifetime is six seconds for two-second streams. The example uses 15 seconds because the Part 1 logs include six to seven seconds between samples. Set a site-appropriate lifetime between 2 and 60 seconds.

## 2. Connect the Pi

In a separate Pi terminal set JETSON_SSH to the actual SSH alias or user@host, then keep this tunnel running. HTTP carries a bearer token. Keep it inside the tunnel or use an authenticated HTTPS reverse proxy.

```sh
ssh -NT -o ExitOnForwardFailure=yes -o ServerAliveInterval=15 -L 127.0.0.1:8766:127.0.0.1:8766 "$JETSON_SSH"
```

Use the baud rate configured on the USB receiver. The documentation identifies ESP32 serial fields and LoRa telemetry, but does not specify the installed receiver's baud rate, device path, binary framing or network address. The USB-C connector alone cannot establish them. This adapter expects decoded UTF-8 records ending in a newline, with 8 data bits, no parity and 1 stop bit. A receiver emitting binary LoRa frames needs its firmware decoder upstream.

```sh
export FIELDMIND_TOKEN="$(cat "$HOME/.fieldmind-token")"
ls -l /dev/serial/by-id/
read -rp "Receiver baud rate: " BAUD
python3 -m mine_display.pi --jetson http://127.0.0.1:8766 \
  --serial auto --baud "$BAUD" --timezone Asia/Kolkata \
  --tunnel East --node NODE_01 --display hmi
```

Replace the example location and device timezone. `auto` selects exactly one ttyACM or ttyUSB port. Prefer a persistent /dev/serial/by-id/ path with multiple devices. Ensure the Pi account has permission to read the device. Use `--display industrial` for the matrix. Use `--display none` to forward only. A second display can use `python3 mine_display/industrial/serve.py --jetson http://127.0.0.1:8766 --port 8767` with the same environment. Only one forwarder should read the receiver.

Open [the display](http://127.0.0.1:8765/) on the Pi or run `chromium --kiosk http://127.0.0.1:8765/`. Opening index.html directly starts a simulated DEMO. In live mode use **Menu → Jetson AI** on the HMI or **Settings → Jetson AI** on the industrial display. **Predictions** lists models run, missing fields, failures and rule disagreements. **Assessment** shows a snapshot on startup, alarm changes and periodically after generation. **Ask Jetson** shares the most recent question and answer across connected screens. Answers become historical when their source readings change. No readings are fabricated if the link drops. SOS and hardware calibration commands are disabled in Jetson mode.

## 3. Check the receiver format

The adapter accepts comma, tab or pipe separated name:value fields and the Part 1 prefix `Data @ HH:MM:SS DD/MM/YY |`. The historical channel order is `air_quality, smoke, alcohol, flamable_gas, h2, flame, t, h`. The last two readings are temperature in °C and relative humidity in percent. The project maps the misleading labels h2 and flame to MQ136_raw and MQ7_raw. They are electrical measurements. Raw baseline, warm-up and environmental models can run without ppm conversion. A missing calibration leaves the corresponding concentration unavailable.

For ADC conversion provide a JSON list of objects with tunnel_id, node_id and r0_kohm. The last field is a dictionary of positive measured reference resistances in kΩ keyed by air_quality, smoke, alcohol, flamable_gas, MQ136_raw or MQ7_raw. Supply only verified channels. The converter uses the Part 1 voltage assumptions and curves in gas_sensors/data/ingest_mine_part1.py, including measured temperature and humidity correction. Validate sensor identities, voltage ranges, reference resistances and units on the installed board. A directly measured concentration takes precedence.

For a decoding program use `--stdin` in place of the serial arguments. Each line is one node. JSON may have flat fields or a readings object. The multi-node unified_demo names segment_id and name map to tunnel_id and node_id across serial, stdin, file and HTTP. Conflicting identifiers are rejected. On the live route always add acquisition time to file and HTTP rows, and send only measured fields from the demo format. A complete record per node is required for each acquisition. Separate partial packets from the same node do not inherit values from earlier timestamps. Without a transmitted timestamp the Pi stamps the incoming line once. Use stable string tunnel_id and node_id on every packet from a multiplexed receiver. An example of the structure for a decoder follows.

```python
import json
def forward_line(tunnel, node, acquired_at, measured):
    print(json.dumps(dict(tunnel_id=tunnel, node_id=node, timestamp=acquired_at,
                          readings=measured), allow_nan=False), flush=True)
```

For an existing atomic producer use `--file /dev/shm/fieldmind-raw.json`. Each node requires an acquisition timestamp, tunnel_id, node_id and readings. Send a single node to update it, or a complete array or `{"nodes":[...],"system":{...}}` to replace the current set. Use timezone-aware ISO 8601 or Unix seconds or milliseconds. Omit predictions and inference. Keep a record below 64 KiB for serial or stdin and a snapshot below 1 MiB and at most 128 nodes. Backlog is limited to 64 packets. The forwarder logs rejected records, discards the oldest backlog on overflow and reconnects after USB failure. Stale, future and out-of-order records cannot refresh the display.

Both display profiles use the channel names in the table below. Supply measured O₂ and airflow assessments via levels or alerts. Additional predictions require matching inputs, including the complete eight-gas vector for multigas, mq4_features with 128 values for gas classification, Light and HumidityRatio with CO₂ for occupancy, vibration_pulses for shock and successive ultrasonic_distance values in metres for wall movement. Steering uses US1 through US24 or SD_front and SD_left with optional SD_right and SD_back. Optional blast models require the two vibration/models joblib files and the feature sets in unified_demo/live_models.py. These artifacts are absent from this checkout. Check installed and nodes[].ran in frame.json for the actual deployment.

## 4. Verify before field use

Run these checks while real samples are arriving. The monitor reads the same local feed as the display and never submits a sample or question.

```sh
python3 -S -m unittest mine_display.test_feed mine_display.test_receiver
python3 -S -m mine_display.check_jetson --seconds 120
python3 -S -m mine_display.check_jetson --seconds 1800 --require-complete
```

The first command is for the Pi archive. The monitor requires advancing timestamps per node, successful predictions and a new GGUF summary during the observation period. The checker verifies the model filename and sample timestamps for the observed nodes, rejects test-assistant output and reports generation time. It also fails if the most recent successful assessment is over three minutes old at the end of the run. The strict run also requires all primary channels. Compare [frame.json](http://127.0.0.1:8765/frame.json) against the original serial packets and reference instruments. Ask a location-specific question, verify the timestamp and compare the answer with the raw values. On a bench, interrupt and restore the feed, check expiry and recovery, test the actual touchscreen and measure Pi and Jetson resource use under load. Check the server console for missing GGUF, retrieval or model errors. Project thresholds and trained classes can disagree. The display preserves the stronger alert. Site validation is outstanding. Use approved instruments and site procedures.

---

## Separate file-only display mode

The remaining instructions are for existing producers that already supply predictions. This mode bypasses the Jetson connection. On the Pi use the standard-library server with the evaluator and registry metadata supplied in the archive.

### Start one display

For the dark HMI, run the following command with your producer's snapshot path.

```sh
python3 mine_display/hmi/serve.py /dev/shm/fieldmind-nodes.json
```

For the comparison matrix, use this command instead.

```sh
python3 mine_display/industrial/serve.py /dev/shm/fieldmind-nodes.json
```

Open [the local display](http://127.0.0.1:8765/) in one tab. For a dedicated 800 x 480 panel, you can run `chromium --kiosk http://127.0.0.1:8765/` in a separate terminal in the graphical session. The servers listen on loopback. Use `--port 8767` on a second server if both must run at once. Keep one browser open for the lowest overhead. Directly opening either index.html runs a simulated **DEMO**.

Use a private, writable runtime directory for the producer if available. The example uses Linux shared memory to reduce SD card writes. Files there disappear on reboot. Start the producer again after restart. A missing file displays a fault and the server keeps polling. The display does not connect to serial, radio or GPIO devices by itself.

### Connect a producer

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

### Verify the installation

1. Run `python3 -S -m unittest mine_display.test_feed`. The full agent test is skipped without the ML environment.
2. Check [frame.json](http://127.0.0.1:8765/frame.json) and compare each node, value, unit and alarm with the producer. A 503 response means no readable snapshot is available.
3. During a bench test, pause the producer for over six seconds and verify that readings disappear. Resume with new timestamps and confirm recovery. Check the real touch panel, hardware keys and memory use under expected load.

This package is a display prototype. Project alarm rules require site validation. Use approved instruments and site procedures. The portable ZIP omits the optional ML dependencies and weights. Run without `--models`. SOS and calibration require a separate controller and are disabled by default.
