# FIELD-MIND restart guide

Working setup recorded on 16 December 2026. Start here after a reboot. Use Bash and keep **three terminals** open. The Jetson runs the models, the first Pi terminal carries the SSH connection and the second serves the display.

If only Chromium was closed, go straight to [step 4](#4-open-chromium-on-the-pi). If the Jetson API is already listening, skip step 1. Do not start a second copy of a running service.

## 1. Jetson Orin Nano · terminal 1

Log in as `sishir`. Connect both devices to the same network. Run these commands in the Python environment that passed preflight.

```bash
hostname -I
cd ~/FIELD_MIND---NEW
export PYTHONPATH="$PWD"
export FIELDMIND_GGUF="$PWD/reasoning_core/Qwen2.5-7B-Instruct-Q4_K_M.gguf"
export FIELDMIND_LLM_CONTEXT=1024
export HF_HUB_OFFLINE=1
export FIELDMIND_TOKEN="$(<"$HOME/.fieldmind-token")"
echo "${#FIELDMIND_TOKEN}"
```

The working Jetson address was **192.168.3.77**. If it changes, substitute the new address reachable from the Pi in the SSH and SCP commands below. The token length was **43**. If it is zero, see [token setup](#token-setup).

For a full check after changes or troubleshooting, run this before starting the API. It loads the GGUF and tests generation, FAISS retrieval and the sensor models. Skip this check for a routine restart of the unchanged working setup.

```bash
set -o pipefail
python3 -u jetson_preflight.py --require-gguf 2>&1 | tee preflight_report.txt
```

Review any FAIL lines in `~/FIELD_MIND---NEW/preflight_report.txt`. Once ready, start the backend in **the same terminal**.

```bash
python3 -m unified_demo.live_hub --ttl 15
```

Wait for `Jetson live API listening on 127.0.0.1:8766`. Leave it running. Readings expire after 15 seconds without a fresh sample.

## 2. Raspberry Pi · terminal 1

Log in as `fieldmind` on `fieldedge`. Run the following command and enter the Jetson password when asked.

```bash
ssh -NT -L 8766:127.0.0.1:8766 sishir@192.168.3.77
```

**A blank terminal after login is expected. Leave it open and go immediately to step 3.** SSH keeps the tunnel open without launching a shell or browser. The next step verifies the connection.

## 3. Raspberry Pi · terminal 2

Open a new terminal with Ctrl+Alt+T. Environment variables are local to each shell, so load the token here.

```bash
cd ~/fieldmind/FieldMind-Pi-Live
export FIELDMIND_TOKEN="$(<"$HOME/.fieldmind-token")"
echo "${#FIELDMIND_TOKEN}"
curl --max-time 5 -H "Authorization: Bearer $FIELDMIND_TOKEN" http://127.0.0.1:8766/hmi/frame.json
echo
```

Expect length **43** and JSON with `"source":"jetson"`. An empty `"nodes":[]` means the API is reachable and there are no nodes in the current snapshot.

Start the HMI in this same terminal.

```bash
python3 mine_display/hmi/serve.py --jetson http://127.0.0.1:8766
```

Leave this terminal open when it prints `Open http://127.0.0.1:8765/`.

## 4. Open Chromium on the Pi

Open **[http://127.0.0.1:8765/](http://127.0.0.1:8765/)**. Port **8765** serves the dashboard. Port **8766** connects to the Jetson API. Opening index.html directly starts the demo.

Use **Menu → Jetson AI** for Assessment, Predictions and Ask Jetson. The display-only command above does not read the USB receiver. The interface can open with **No data** or **Signal lost** until fresh measurements arrive.

## Stop and restart

Close Chromium. Press Ctrl+C in Pi terminal 2, then Pi terminal 1, then the Jetson terminal. On the next boot follow steps 1–4. Keep the token files and model files in place.

## Troubleshooting

| Symptom | What to do |
|---|---|
| SSH is blank | Leave it open. Run the five-second curl check in Pi terminal 2. |
| SSH refuses the connection | Confirm the Jetson IP with `hostname -I`. On the Jetson check `systemctl status ssh.socket ssh.service`. An active socket can start SSH on demand. If both are inactive, run `sudo systemctl start ssh`. |
| curl times out or reports connection refused | Check that the Jetson API is listening and the Pi tunnel is running. Restart the tunnel if the network changed. |
| Authentication required | Reload the token in Pi terminal 2. If the files differ, copy the Jetson token again and restart the display. |
| Address already in use | Check existing terminals. Reuse the running service or stop the previous instance before restarting it. |
| Missing GGUF | On the Jetson run `ls -lh "$FIELDMIND_GGUF"` after step 1. The working path begins with `/home/sishir/FIELD_MIND---NEW/`. |
| Sensor model errors after restoring older files | Keep the compatible MQ4 and 24-sensor models together with `fieldmind_ultra.py` in the Jetson project root. Run the full preflight before changing Python packages. |

## Token setup

**One time only.** Skip this section if both devices already have the working token. Never paste the token into chat or store it in this guide.

Only if the Jetson token is missing, create it on the Jetson. The command refuses to overwrite an existing file.

```bash
umask 077
python3 -c 'from pathlib import Path; import secrets; (Path.home()/".fieldmind-token").open("x").write(secrets.token_urlsafe(32))'
```

On the Pi, copy the same file from the Jetson. This replaces the Pi token if one exists. Do not generate a separate Pi token.

```bash
umask 077
scp sishir@192.168.3.77:~/.fieldmind-token ~/
chmod 600 ~/.fieldmind-token
```

Reload the token in each service terminal before restarting. If the Jetson token changed, restart the API too.

## USB receiver · separate from the verified display startup

To identify the connected receiver on the Pi, run the following in a spare terminal.

```bash
ls -l /dev/serial/by-id/
ls /dev/ttyUSB* /dev/ttyACM*
lsusb
```

The receiver's baud rate and live packet format still need confirmation. See the [Pi receiver guide](mine_display/PI.md) for the combined forwarder and display command. Stop the display-only server in Pi terminal 2 before using the combined command on port 8765.
