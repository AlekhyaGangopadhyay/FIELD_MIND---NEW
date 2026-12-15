# FIELD-MIND · 5-inch mine displays

Use the [Pi to Jetson deployment guide](PI.md) for live USB ingestion, sensor inference and GGUF chat on both displays.

## Raspberry Pi

See the [Pi deployment and producer guide](PI.md). Both screens share one Python adapter, channel catalog and browser feed. Use the standard-library server with upstream predictions for the smallest deployment. Unchanged polls reuse the frame until expiry. Each browser retains local trends and handles expiry independently of the HTTP request.

Build a fresh portable ZIP from the repository root with `python mine_display/package_pi.py fieldmind-pi.zip`. Keep the shared files and both display directories together. Run the server tests with `python -m unittest discover -s mine_display -t .`. Set `FIELD_MIND_CHECK_MODELS=1` in a full ML checkout to include agent and artifact tests.

## Interfaces

| Version | Offline demo | Integration guide |
| --- | --- | --- |
| Dark HMI with 15 or 30 minute trends, alarm review and soft keys | [Open HMI](hmi/index.html) | [Connect the HMI](hmi/README.md) |
| Previous industrial interface with the multi-node comparison matrix | [Open original](industrial/index.html) | [Connect the original](industrial/README.md) |

Both demos use simulated data. Run each version's own server for local telemetry. The old display location, [index.html](index.html), opens the new demo.

![800 × 480 HMI preview](hmi/preview.png)
