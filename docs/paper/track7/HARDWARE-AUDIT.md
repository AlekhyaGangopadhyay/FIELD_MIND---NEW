# Hardware coverage of the Track 7 paper

[Updated six-page paper](../Track7-hardware.pdf) · [Original Track 7 review](../Track7-review.pdf) · [Hardware reference](../../FIELD_MIND_HARDWARE_REFERENCE.md) · [Hardware figure](hardware.pdf) · [Check results](hardware_checks.json)

**Finding.** The original paper covered the main system but omitted several details that affect reproducibility and interpretation. The revised manuscript covers the working signal path, separates the hardware and software settings, and quantifies which results fall within the documented instrument ranges. It remains a six-page research paper. The full hardware reference remains the build record.

The comparison uses the reference dated 17 December 2026 at revision `a04a41d`. Its SHA-256 is recorded with the checks. The reference describes hardware tests and firmware outside this checkout. The verification here compares text, checks local code and exercises example records. It does not independently certify installation, calibration or measured performance.

## Decisions that affect interpretation

| Quantity | Hardware reference | What the experiment actually uses |
|---|---|---|
| Methane | MQ-4 approximate 200–10,000 ppm. Pi starting values 5,000 / 10,000 ppm (warning / danger). | Replay warns above 1,000 and becomes critical at 5,000 ppm. The training labels change at 10,000 and 15,000 ppm. The 6,000 ppm example is a software result. |
| CO | MQ-7 approximate 20–2,000 ppm. Pi starting values 35 / 100 ppm. Continuously heated, used for trends. | Replay and reference classes change at 25 / 50 ppm. The CO grid stops at 100 ppm. |
| Sample age | Pi terminal refreshes every second, marks stale after 12 s and offline after 30 s. | The separate service has a default 6 s lifetime. The cadence analysis applies it to an older ESP32 log. |
| Data link | Positional fixed-node data with a signal-strength suffix. Tag packets have a separate schema. | The local [forwarder](../../../mine_display/pi.py#L37) expects named pairs or JSON. The [calibration routine](../../../unified_demo/calibration.py) handles an older set of raw units. A radio packet cannot simply be relabelled as calibrated ppm. |
| AI computer | Sections 7 and 13 preserve conflicting earlier hardware and model plans. | The owner confirms that a Qwen 7B Q4 GGUF file is on the Jetson. The exact board, GGUF variant and model execution on that board remain unverified. The Orin Nano and Qwen2.5-7B-Instruct Q4_K_M describe the deployment profile. |

These thresholds are prototype settings. No site-specific operating limits were verified. The classifications and timing table retain the original service configuration.

## All 17 sections compared

| Reference section | Original review | Revised location and treatment |
|---|---|---|
| [1. System](../../FIELD_MIND_HARDWARE_REFERENCE.md#L43) | Main path shown. The board label suggested a specific Jetson. | II-A, II-D and Fig. 1 separate the functioning Pi path, untested tag link and pending Jetson integration. |
| [2. Inventory](../../FIELD_MIND_HARDWARE_REFERENCE.md#L83) | Boards and sensor families summarized. | II-A and Fig. 1 name all ten sensors and major power and radio parts. Spare parts, cables and unrelated accessories stay in the reference. |
| [3. Fixed node](../../FIELD_MIND_HARDWARE_REFERENCE.md#L160) | Omitted divider scaling, converter order, perfboard and supply detail. | II-A and Fig. 1 add the 16-bit ADC map, resistor values, conversion example, clean-air baseline, power estimate and sensor limitations. GPIO, dust pulse timing, detailed wiring and calibration curves remain in the build record. |
| [4. Gateway](../../FIELD_MIND_HARDWARE_REFERENCE.md#L302) | Main radio and USB path covered. | II-A and Fig. 1 cover the second Heltec, received signal strength and serial parameters. Port names and OLED diagnostics stay in the reference. |
| [5. Raspberry Pi](../../FIELD_MIND_HARDWARE_REFERENCE.md#L320) | SQLite shown. Local and service display timers could be confused. | II-A/B and Fig. 1 separate the timers and explain tag storage. The Pi model remains unresolved. Terminal setup, table columns and keyboard controls stay in the reference. |
| [6. Vibration tag](../../FIELD_MIND_HARDWARE_REFERENCE.md#L355) | Described intended interrupt operation without the current test-mode setting. | II-A and Fig. 1 identify the tag controller, radio, battery, timing, test mode and simulated receiver checks. It counts pulses only. Pinout, charging and flashing instructions remain outside the paper. |
| [7. Jetson](../../FIELD_MIND_HARDWARE_REFERENCE.md#L466) | Qwen file presence and proposed deployment explained, but historical UDP path missing. | II-A/D and Figs. 1–2 separate the early directly wired UDP prototype, the HTTP service, and planned MQTT. The sleep/wake plan and purchases are unvalidated. |
| [8. Thermal and Wi-Fi devices](../../FIELD_MIND_HARDWARE_REFERENCE.md#L539) | Absent. | VI-B records the two team-reported devices and excludes them from experimental evidence. No integration, image classification or radio survey is claimed. |
| [9. Links and formats](../../FIELD_MIND_HARDWARE_REFERENCE.md#L572) | Partial LoRa parameters. No parser exercise. | II-A and Fig. 1 give link settings and packet contents. The supplied examples fail the separate forwarder parser. Earlier formats and full byte-level examples remain in the reference. |
| [10. PCB](../../FIELD_MIND_HARDWARE_REFERENCE.md#L637) | Absent. | Fig. 1 and VI-B distinguish the proposed board from the perfboard. Seven of eight ADC positions differ, including MQ-4 at address 0x48 moving from A2 to A1. Only 0x49 A1 remains unchanged. Layout and production checks remain in the reference. |
| [11. Enclosures](../../FIELD_MIND_HARDWARE_REFERENCE.md#L681) | Absent. | VI-B identifies the chimney and dome designs. Fabrication and in-case calibration remain unverified. CAD dimensions remain in the reference. |
| [12. Prior builds](../../FIELD_MIND_HARDWARE_REFERENCE.md#L704) | Early sensor log separated from current hardware. | II-A and III-A identify the earlier directly wired Pi prototype and ESP32 session. Prior Arduino, Wokwi and diagnostic sketches remain historical context. |
| [13. AI and results](../../FIELD_MIND_HARDWARE_REFERENCE.md#L738) | Paper follows the current software and gas replay. | II-D, IV and V retain the actual workflow and owner-confirmed GGUF. The earlier Qwen 0.5B, proposed Llama 3B, experimental wake gate and separate seismic-bumps task do not substantiate the reported gas decisions. |
| [14. Costs](../../FIELD_MIND_HARDWARE_REFERENCE.md#L770) | Omitted. | Deliberately retained in the hardware reference. Proposed purchases and the upgrade budget do not establish deployed equipment or measured cost. |
| [15. Troubleshooting](../../FIELD_MIND_HARDWARE_REFERENCE.md#L804) | Repetition of event messages mentioned. | II-A covers sensor voltage scaling, power supply and duplicate handling. Historical repairs and diagnostics stay in the build record. |
| [16. Limitations](../../FIELD_MIND_HARDWARE_REFERENCE.md#L819) | Included some major caveats. | II-A, IV-C, V-C and VI-B now distinguish sensor limits, missing sequence numbers, physical validation, unmeasured endurance and the absence of certification. |
| [17. Outstanding details](../../FIELD_MIND_HARDWARE_REFERENCE.md#L831) | Some uncertainty omitted. | The owner resolves Jetson file presence. The board revisions, tag trial, cell brand, print status, auxiliary module wiring and accessory roles remain unresolved. No substitutions were assumed. |

## Reproducible checks

From the repository root run `python -B docs/paper/track7/check_hardware.py`. It reads the reference, the current forwarder and the saved Track 7 replay. The named control succeeds. Both positional packet types fail with a malformed-field error. The fixed-node example was also tested with an illustrative RSSI suffix. This check concerns the separate forwarder and says nothing about the original Pi logger's ability to receive packets.

| Replay subset | Inputs | Result |
|---|---:|---|
| Methane, entire grid | 101 | 11 no-alert, 39 warning, 51 critical |
| Methane, 200–10,000 ppm | 99 | 9 no-alert, 39 warning, 51 critical. The excluded 0 and 100 ppm points carried no alerts. |
| CO, entire grid | 101 | Six model additions and three upgrades relative to rules |
| CO, 20–100 ppm | 81 | Five additions at 20–24 ppm and three upgrades at 47–49 ppm. The 19 ppm addition falls outside the nominal range. |

The range checks use the same saved decisions and do not replace the original 3,030 timing trials. Instrument range alone is insufficient to establish calibrated accuracy. The packet example's 15,200 raw counts give 3.80 V under the documented divider model. Gas concentration still needs a valid calibration.

For the standalone TeX build, use [the hardware revision source ZIP](../Track7-hardware-source.zip). The original [Track 7 paper](../Track7-review.pdf) and earlier editions are preserved. This audit is a project-facing record, separate from the anonymous paper.
