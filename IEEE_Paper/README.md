# FIELD-MIND conference paper

The six-page author copy uses IEEEtran in conference mode. Open `main.tex` in Overleaf or run the following commands from this directory. The six active figures are included as vector PDFs. Python and local font installation are unnecessary for typesetting.

```sh
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex
```

The primary copy runs directly from the conclusion to the references. For the version with an AI-use acknowledgment, select `with-disclosure.tex` as the main document and replace `main` with `with-disclosure` in all four commands. Review the contribution details in `disclosure.tex` against the [IEEE guidance](https://open.ieee.org/author-guidelines-for-artificial-intelligence-ai-generated-text/) and check venue anonymity requirements before submission. Both versions retain the supplied byline.

Edit `references.bib` for BibTeX. The file `bib.txt` is an identical plain-text copy for pasting. Keep the two files synchronized. The included IEEEtran bibliography style prints DOI metadata through each entry's note field.

## Figure and table placement

| Page | Figure | Table |
| --- | --- | --- |
| 2 | 1. Original circuit across both columns. 2. Fixed node and integration boundary in one column. | I. Inputs, estimators and predictor counts |
| 3 | 3. Live alarms and optional language worker | II. Processing stages and experimental scope |
| 4 | 4. Empirical distributions of source and generated concentrations | III. Corrected classes and distribution gaps |
| 5 | 5. Original CO decision and cost plots | IV–VI. Classification, paired CO decisions and training ablation |
| 6 | 6. Recorded alarm states and counts | VII. Frame latency |

## Regenerating the four revised figures

Run these commands with Times New Roman regular and bold installed. This build used Matplotlib 3.11.1 and NumPy 2.5.1. The commands leave the two original figure PDFs untouched.

```sh
python -B figsrc/fig2_system.py
python -B figsrc/fig3_software.py
python -B figsrc/fig4_6_results.py
python -B scripts/verify_policy.py
```

The plotting archive `figsrc/plot_data.npz` contains the unique concentrations and their counts for each gas and half of the archived table. Arrays with the suffix `grid` contain the injected ppm, rule class, network class and displayed class for each replay point. The code evaluates the right-continuous empirical distributions on their full union before transforming the CO axis. It checks the recorded display against the maximum policy. Figures 1 and 5 retain their original artwork. Their separate drawing scripts are optional and overwrite those files when run.

## Evidence checks in the full project checkout

The following two commands require the separate experiment reports under `../docs/paper`. The reports and underlying training datasets are outside the typesetting package. The first command also needs pandas and reads the five corrected CSV files under `../gas_sensors/data` and the recorded rules-only, unavailable and pending runs in `../docs/paper/track7/replay.json`.

```sh
python -B figsrc/fig4_6_results.py --refresh
python -B scripts/check_manuscript.py
```

The manuscript checks compare the inventory and five numerical tables against the stored software, classification, paired CO, augmentation and replay reports. They also check citation coverage and the compiled BibTeX order when the bibliography output exists. The recorded timing trials used a Windows CPU host. They provide no measurement of Jetson decoding or field performance.
