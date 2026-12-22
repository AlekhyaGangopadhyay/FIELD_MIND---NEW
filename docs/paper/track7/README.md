# Track 7 review manuscript

[Anonymous PDF](../Track7-review.pdf) · [TeX manuscript](../Track7-review.tex) · [Overleaf source](../Track7-review-source.zip)

This six-page review edition focuses on the decision shown to the operator when a learned severity differs from a concentration rule. The original project paper and the eight-page illustrated version remain separate. The project name and byline are omitted from the review copy. The paper includes an AI-use acknowledgment. The authors should review every interpretation and disclosure before submission.

## Files for the authors

The [conference track list](https://www.ne-iecce2027.org/tracks) describes T7 as Industrial Automation & Digitisation. The [review instructions](https://www.ne-iecce2027.org/for-authors/approved-special-sessions) describe double-blind review. The [IEEE Author Center](https://conferences.ieeeauthorcenter.ieee.org/author-ethics/guidelines-and-policies/submission-policies/) explains disclosure of AI-generated content.

The review PDF contains four figures, five tables and 20 references. The source ZIP includes the four vector figures, IEEEtran class and a single TeX entry point. To build locally, run pdfLaTeX on Track7-review.tex until references stabilize. The separate experiment files below are for project use and may identify the repository. No submission has been made.

## Evidence and reproduction

Use the original project at revision `a04a41d` with its actual data and trusted serialized models. Keep these scripts under `docs/paper/track7`. The [earlier notes](../README.md) describe the source audit, software checks and archived splits. The measured reports here are from the Windows CPU host. These commands run from the repository root.

| Evidence | Command | Interpretation |
|---|---|---|
| Tables I and II | `python -B docs/paper/evaluate.py --refit` | The saved [results](../results.json) already include the refits. The archived row partitions were formed after synthesis. |
| Table III | `python -B docs/paper/track7/paired_co.py` | [Matched CO decisions](paired_co.json) use the same 15,000 cases as Table II. The maximum policy is computed on the two labels. The separate live grid verifies the display implementation. |
| Table IV | `python -B docs/paper/track7/augmentation.py` | [Three seeded methane tests](augmentation.json) use 344 held-out ppm groups per run. Only original training rows enter each CGAN. Reported differences are paired within splits. |
| Table V and Fig. 4 | `python -B docs/paper/track7/replay.py` | [Raw timings and decisions](replay.json) exclude the first sweep in each condition. Expected exceptions from the deliberately unavailable worker are logged. Each measured frame must have the submitted timestamp and match the corresponding warm-up decision. |
| Section VI | `python -B docs/paper/track7/freshness.py` | [Stale-time calculation](freshness.json) uses the older ESP32 timestamps under assumed independent losses. These are hypothetical packet drops. |
| Manuscript consistency | `python -B docs/paper/track7/check_tables.py` | Checks the table cells, key counts, citations and figure count against the saved reports. Run this before regenerating the reports. |

The scripts overwrite their own JSON reports. Use a separate copy for new runs. Timing depends on system load and library versions. Preserve the original reports to check the exact published values. Table V uses the replay after model training ended. For each gas, the rules-only case leaves prediction outputs empty. The unavailable case runs the normal predictors with a failing assistant factory. The waiting case holds a substitute assistant inside a pending call. Only one channel is supplied per packet, and other channels may independently show missing-input faults.

## Device measurements still open

The team confirms the Qwen 7B Q4 GGUF file is present on the Jetson. This checkout had no connected Jetson, radio test rig, calibrated environmental references or physical photographs. The hardware figure is a schematic. The paper makes no field-performance, power-saving or certification claim.

The optional [Jetson bench](jetson_bench.py) uses the project model discovery paths or an explicit GGUF location. Run only on an isolated bench with the project environment and models in place. The command below runs offline and does not start a listener.

```sh
python3 -B docs/paper/track7/jetson_bench.py --output jetson-run-01.json
```

The bench samples system RAM and VDD_IN when available from tegrastats, measures model initialization, and submits synthetic methane packets during five short decoding trials following warm-up. Token timing uses the low-level generator with a fixed task and different trial identifiers. It excludes retrieval, prompt tokenization and network transport. Alarm latency spans local ingestion to the in-memory display frame. The generator runs concurrently with the sensor service while its usual assistant is held in a waiting state. This is a resource-contention test, separate from answering a live user question. Board input power includes the rest of the system. Missing readings remain unavailable. Record JetPack version, power mode, thermal conditions, GGUF identity and run order alongside the trial output. The parser and token counter received local fixture checks. Device execution remains unverified.

For link tests, capture sender and receiver records with node, boot and sequence identifiers, synchronized timestamps, location, distance, signal strength and battery state. Count each event once after removing duplicate transmissions. Report received unique events divided by transmitted unique events, delay distributions for matched packets, and recovery after interruption. The present fixed-node logs lack the sender counts needed for this calculation.
