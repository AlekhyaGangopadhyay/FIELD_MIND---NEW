# FIELD-MIND conference paper and reproducibility notes

[Read the paper](FIELD-MIND.pdf) · [Edit the LaTeX](FIELD-MIND.tex) · [Model results](results.json) · [Data audit](audit.json) · [Software checks](software_checks.json)

The manuscript uses IEEEtran 1.8b in conference mode on US letter paper. Its diagrams and references are embedded in the LaTeX source. The byline follows the four students in the project proposal. Authorship, order, affiliation, corresponding author, acknowledgment of supervisors, and any venue-specific disclosure or anonymization requirements remain for the research team to confirm. No conference or acceptance is implied.

## Build and reproduce

From this directory, run pdfLaTeX twice. The source includes its own bibliography. A standard TeX installation needs IEEEtran, AMS math, booktabs, PGF/TikZ and url. The unmodified class came from [CTAN](https://ctan.org/pkg/ieeetran).

```sh
pdflatex -halt-on-error FIELD-MIND.tex
pdflatex -halt-on-error FIELD-MIND.tex
```

The experiments use the existing repository at revision `a04a41d38eae7032c0b778e41012cbf43010c0e9`. Run the following from the repository root with the project dependencies and actual Git LFS files in place. Load joblib objects only from a trusted checkout. The commands write reports under this directory and leave the application, model weights, registry, and datasets unchanged.

```sh
python -B docs/paper/audit.py
python -B -X utf8 docs/paper/verify_software.py
python -B docs/paper/evaluate.py
python -B docs/paper/evaluate.py --refit
```

* `audit.py` records input hashes, timing and completeness of the older node log, band sizes, and FAISS header counts in `audit.json`.
* `verify_software.py` writes `software_checks.json`. It loads the live model inventory, reads the saved multigas settings, repeats the auxiliary evaluations with reconstructible inputs, tests the first two coherence updates and checks graph lookup and offline FAISS retrieval. The semantic check requires locally cached `all-MiniLM-L6-v2` weights. The script records observed values, including defects.
* `evaluate.py` writes `replay.json` for a quick run. It reconstructs the row splits, checks concentration labels and training scaler statistics, evaluates the stored networks, fits three-leaf trees, and tests the actual methane display logic. It also counts graph entries, retrieval metadata, and the status labels in each archived simulation.
* `--refit` additionally trains a fresh severity MLP for each gas, in memory. This longer run writes `results.json`. The random state for each split and tree is 42. The PyTorch seed resets to 42 for each refit. Two CPU threads are used for training. Single-seed scores can vary with software and hardware. The training and replay environment versions appear in the output.
* `results.json` contains confusion matrices with true classes in rows and predicted classes in columns, ordered low, middle, high. Metrics are fractions before rounding. The methane sweep stores the input in ppm, predicted class, methane-specific display level and disagreement flag. Each input has a distinct node identifier. A missing channel can still generate a separate fault.

### Integration checks

The run used the following PowerShell commands. Of 57 tests covering the display, receiver, live service and utility gate, 56 passed. The skipped receiver process case needs a Linux terminal. No external Jetson or physical USB device was connected for these tests. Some serialized estimators emitted scikit-learn version warnings when loaded with 1.9.0 instead of 1.6.0. A passing test does not resolve numerical compatibility across builds.

```powershell
$env:HF_HUB_OFFLINE = "1"
$env:FIELD_MIND_CHECK_MODELS = "1"
python -B -X utf8 -m unittest -v mine_display.test_feed mine_display.test_receiver mine_display.hmi.test_serve mine_display.industrial.test_serve unified_demo.test_live_hub sensor_agents.test_voi_gate
python -B -X utf8 gas_sensors/test_validation_faults.py
python -B -X utf8 gas_sensors/test_agent_h2s_nh3.py
python -B -X utf8 gas_sensors/test_agent_smoke_co2.py
```

The standalone [fault checks](../../gas_sensors/test_validation_faults.py) passed separately. The two gas-agent demonstrations print predictions without checking expected classifications. Their nominal examples omit `MQ2_Smoke_ppm`. The [experimental agent](../../sensor_agents/gas_agent.py#L171) supplies zero, and the [validator](../../sensor_agents/input_validator.py) flags that value as a dead channel. Both nominal examples yielded `sensor_fault=1`. The live model loader checks for complete inputs separately.

The methane test intentionally makes generation unavailable. The assistant tests substitute a response or a runner to exercise prompt construction and failure handling. These tests supply no evidence on generation speed or quality. Set the offline environment variable to prevent dependency downloads during local tests.

### Software findings at the audited revision

* The [live loader](../../unified_demo/live_models.py) exposed 18 saved predictors and two deterministic monitors. A successful load does not establish that any one physical node supplies all required features. The occupancy model accepts a full vector of 23 features or derives it from temperature, humidity, CO2, light, humidity ratio, time and rolling statistics. No fitted PPV or blast model loaded.
* The multigas estimator records 50 epochs, batch size 256, learning rate 0.002 and `pos_weight=None`. The [current trainer](../../gas_sensors/train_multi_gas_detector.py) defaults to 40 epochs with positive-class weighting. Settings stored on an estimator do not recover the training history. [Binary CO2 and smoke training](../../gas_sensors/train_new_dl_models.py) adds random noise before the seeded split, so the exact historical inputs cannot be recovered from the split seed alone.
* The [environment evaluation](../../temperature_humidity/src/evaluate.py) uses separate heuristic ranges for IoT (5 to 28 degrees C, 15 to 85% RH) and Pi (19.5 to 22.5 degrees C, 18 to 35% RH). Table V reports agreement with those rules. Positive-class F1 was 57.56% and 80.64%, respectively. The detector flagged 40,449 of 405,184 IoT rows and all 336 Pi rows. On the Pi, any always-positive classifier would achieve the same scores.
* The [graph query](../../expedition_knowledge_graph/query_api.py#L112) returns `gas_hazards`, `vibration_hazards` and `env_anomalies`. The [reasoning helper](../../reasoning_core/agent_loop.py#L140) reads `hazard_count`, `gas_anomalies_count` and `vibration_events_count` with defaults of zero. In the demonstration graph, `seg_gas_main` returned 500 historical gas hazards and the summary showed zero. The [live assistant](../../reasoning_core/chat_assistant.py#L94) can pass that summary into optional prompt context. The default live configuration excludes the demonstration graph. The mismatch remains in application code. Validate the field mapping and how to aggregate historical counts before using this context.
* The offline query `methane gas sensor calibration` returned `gas_safety.md` and `sensor_diagnostics.md`. This checks one retrieval path. It does not measure retrieval quality across questions or test generation. Query caching in the retriever is separate from chat response caching.
* The [utility gate](../../sensor_agents/mine_orchestrator_agent.py) emits changes in state. It can evaluate a score after an incoming alert or clearance, so five evaluations need not span five sampling intervals. The [cross-modal experiment](../../atr_activation/orchestrator.py) simulates model switching. Its [coherence tracker](../../scisense_protocol/coherence.py) initialized the baseline on the first blocked frame and left it unchanged on the second. The [live worker](../../unified_demo/live_hub.py) follows its own schedule. The [browser](../../mine_display/assistant.js) checks which sample an answer refers to.

## Evidence map

| Manuscript topic | Primary project evidence | How to interpret it |
| --- | --- | --- |
| Instrument and telemetry | [Hardware reference](../FIELD_MIND_HARDWARE_REFERENCE.md), [Pi interface](../../mine_display/PI.md), [serial adapter](../../mine_display/pi.py), [calibration](../../unified_demo/calibration.py) | The recorded fixed instrument reaches the Pi logger. The named-record interface and live inference service exist separately. The latest wiring and positional serial format require a verified adapter. |
| Alarms and display | [Service](../../unified_demo/live_hub.py), [inference](../../unified_demo/live_models.py), [display reconciliation](../../mine_display/telemetry.py), [rule evaluator](../../faiss_rag/safety_evaluator.py) | The strongest applicable channel alert is retained. Missing values, inference failures, stale records, and rule conflicts have separate meanings. |
| Hardware log and bands | [Data guide](../REAL_MINE_DATA_RETRAINING.md), [Part 1 parser](../../gas_sensors/data/ingest_mine_part1.py), [Part 2 loader](../../gas_sensors/data/ingest_mine_part2.py) | Different layouts and acquisition units. No paired concentration, timestamp, and voltage ground truth is supplied. |
| Simulated streams | [Physics generator](../../gas_sensors/generate_dataset.py), [composite replay](../../gas_sensors/data/make_agent_replay_from_real.py), [sensor perturbations](../../gas_sensors/data/augment_part2_realistic.py) | A one-second physics simulator, shuffled source replay, and independent row perturbations answer different questions. |
| Conditional generators | [Generator summary](../MASTER_CGAN_SYNTHETIC_EVALUATION.md), [methane example](../../gas_sensors/data/gan_generate_ch4.py), [CO example](../../gas_sensors/data/gan_generate_co.py), [additional sources](../../gas_sensors/data/prepare_new_datasets.py) | Source rows are prepended to generated rows. Separate the two before comparing distributions. Current labels follow concentration cuts. |
| Gas networks | [Training configuration](../../gas_sensors/retrain_severity_models.py), [neural wrappers](../../gas_sensors/dl_wrappers.py), [multilabel trainer](../../gas_sensors/train_multi_gas_detector.py), [live features](../../mine_display/gas_models.py) | The saved models and current training recipe use different feature distributions. See the reference and observation columns in Table III. |
| Auxiliary results | [Gas evaluation](../../gas_sensors/Evaluation.md), [environment metrics](../../temperature_humidity/model_metrics_table.md), [navigation metrics](../../ultrasonic_sensors/model_metrics_table.md) | Table V uses archived binary CO2 and smoke/environment scores. Other rows were reproduced with the saved models. Splits and labels vary by task. |
| Structural monitoring | [Current monitor](../../vibration/structural_monitor.py), [live model inputs](../../unified_demo/live_models.py) | Switch pulses and range changes support mechanical event flags. PPV requires separate instruments or an independently validated predictor. |
| Agents and learning | [Base loop](../../sensor_agents/agent_base.py), [input checks](../../sensor_agents/input_validator.py), [fusion](../../sensor_agents/mine_orchestrator_agent.py), [agent documentation](../../sensor_agents/README.md) | Refit scores on the replay buffer are in-sample. The confidence score and utility constants are experimental. |
| Alignment and coherence | [SciSense](../../scisense_protocol/README.md), [residual tracker](../../scisense_protocol/coherence.py), [ATR](../../atr_activation/orchestrator.py) | The residual is implemented. No trained joint embedding or validated energy savings are established. |
| Local reasoning | [Runner](../../reasoning_core/llm_runner.py), [live assistant](../../reasoning_core/chat_assistant.py), [LangGraph workflow](../../reasoning_core/agent_loop.py) | Live requests and demonstration reasoning have different behavior when the GGUF fails. |
| Memory | [Graph](../../expedition_knowledge_graph/README.md), [retrieval](../../faiss_rag/README.md), [index builder](../../faiss_rag/index_builder.py) | Counts describe a particular saved snapshot. Generated reflections need distinct provenance from source documents. |
| Deployment | [Preflight](../../jetson_preflight.py), [Jetson profile](../JETSON_ORIN_NANO_DEPLOYMENT_SPEC.md), [live instructions](../../unified_demo/README.md) | The project owner confirms that the Qwen 7B Q4 GGUF is on the Jetson. Board revision, actual file hash, accelerator placement and speed remain unverified here. |

## Additional implementation details

### Acquisition and transport

The hardware reference maps MQ-2, MQ-3 and MQ-4 to channels 0, 1 and 2 of the first converter at address 0x48. The second at 0x49 carries MQ-135, MQ-136, MG811 and MQ-7 in that order. A later PCB design changes this mapping. The older calibration code treats some channels as millivolts and others as 10-bit readings. It derives reference resistance from a steady median offline. Live operation requires supplied per-node references. A dust voltage in millivolts and a PM2.5 mass concentration use different physical units.

The documented Pi logger stores records in SQLite. The separate Pi forwarder bounds its backlog at 64 packets, accepts timestamped snapshots or decoded lines, and can reconnect after a USB failure. The live route carries named readings, location and time. The optional file-only routes can carry externally generated predictions. The [dark HMI](../../mine_display/hmi/README.md) and [industrial matrix](../../mine_display/industrial/README.md) support distinct channel selections. Neither display supplies a calibrated oxygen channel from the fixed gas board.

The portable tag protocol includes boot, heartbeat, event and test messages. Duplicate transmission improves the opportunities for reception and consumes airtime. No measured packet-loss improvement is available. A custom PCB, the two enclosure proposals, an AMG8833 thermal camera, an ESP32 link monitor, a geophone, and more capable radio and power systems are at different design or verification stages. The study excludes unverified sensing modalities from its measured results.

### Additional data and model history

* The source workbooks consist of one 1,832-record serial log and four reference sheets with two heading rows plus 1,000 rows of 30 cells. The corrected severity files preserve the source ppm order. Their first 30,000 rows use source concentrations even when the input has simulated noise. The final 30,000 rows are generated according to the append convention. This is an inferred provenance boundary, not an independent source ID.
* The Part 1 table contains 94 warm-up and 1,721 later samples. Adding 1,627 generated warm-up examples balances it at 3,442 rows. The baseline isolation forest uses 200 estimators with 1% contamination. The reported 98.95% is its in-sample normal fraction.
* The H2S source is a four-sensor, 1 Hz experiment with 654,440 timestamps. The preparation script uses air and H2S labels and the reference concentration field. The poultry-derived NH3 table contains 179 positive and 157 negative seed rows. Only 336 out of the 60,000 expanded ammonia examples come from that source. The binary CO2 and smoke/environment trainers also perturb a subset of their inputs before splitting.
* Other gas assets include a 62,630-row smoke table, ethylene/CO and ethylene/methane traces, an air-quality workbook, LPG/CNG workbooks, and a 420,768-row combined pollutant table. The [older loaders](../../gas_sensors/data_loader.py) use session, batch, or chronological splits. The repository also contains earlier support vector, forest, gradient boosting, residual, and multilayer network experiments. An entry in the model registry alone does not establish that a model is loaded.
* The [gas array ensemble](../../gas_sensors/train_methane.py) uses 9,840 observations in batches 1–8 and 4,070 in batches 9–10. The [UCI drift dataset](https://doi.org/10.24432/C5RP6W) concerns six gas classes. Neither its 128 input features nor the six-class labels correspond to an individual methane ppm reading.
* The office partitions contain 8,143, 2,665 and 9,752 rows. The steering comparisons reuse the same 5,456 wall-following observations in three feature representations. Both auxiliary domains differ substantially from an underground installation.
* The [earlier evaluation](../REAL_DATA_EVAL.md) tests historical models on banded inputs with other channels fixed. Its reported 47.45% CO presence accuracy concerns a previous detector. Comparing that value with the current eight-output benchmark as a before-and-after improvement would conflate a change of model with a change of data and labels.
* The [prior CGAN report](../CGAN_SYNTHETIC_EVALUATION.md) and per-gas reports use earlier tables and several distribution or utility checks. A file containing original and appended rows cannot serve as an independent synthetic sample. The paper computes its own distances on the two disjoint portions, retaining their dependence through generator fitting.
* A historical proposal covers ground instability, blasting, machinery, ventilation, and deformation. The current study reports executable paths and available data for each relevant modality. The broader application list remains a research agenda.

### Interpreting claims across revisions

The [comprehensive report](../FIELDMIND_Comprehensive_Report.md) and [supervisor presentation](../FIELDMIND_Supervisor_Presentation.md) describe compound hazard accuracy and a vision ablation. The [ablation plan](../../further_impl/implementation_plan_ablation_study.md) specifies future experiments. This checkout lacks the corresponding complete inputs, decision traces, and runnable study. The manuscript therefore makes no joint detection or power savings claim. The same distinction applies to the separate seismic-bumps comparison in the hardware notes and the earlier SEG-Y models.

The [implementation handoff](../IMPLEMENTATION_HANDOFF.md) describes a 1,500-example ChatML workflow, NF4 quantization, rank-16 adapters, and GGUF export. The named training and evaluation scripts, adapter checkpoints, and model-specific logs are absent from the audited revision. Q4 inference alone does not demonstrate that a domain fine-tune took place. The [latency guide](../../backend_chatbot_latency_analysis_and_jetson_orin_guide.md) also discusses a different chatbot and alternate model versions. Its timing estimates are excluded.

The current proposal for evaluation is to capture synchronized reference instruments and node data first, then reserve entire sessions and sites before any augmentation. For each fold, compare direct rules, shallow trees, and MLPs with and without training-only augmentation. Keep generated rules separate from source guidance and assess retrieval, language output and end-to-end latency independently. The prototype has no demonstrated approval for hazardous atmospheres.

