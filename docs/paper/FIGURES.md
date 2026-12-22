# FIELD-MIND illustrated edition

[Eight-page paper](FIELD-MIND-illustrated.pdf) · [Visual placement guide](Figure-placement-guide.pdf) · [LaTeX](FIELD-MIND-illustrated.tex)

The eight-page edition preserves the original six-page manuscript as a separate file. Check the venue page limit before submission. The byline remains provisional.

| Fig. | Image | Introduce in | Position in the compiled paper |
|---|---|---|---|
| 1 | [Hardware](figures/01-hardware.pdf) | II-A, fixed node and gateway | Page 2, top across both columns |
| 2 | [Alarm decision](figures/02-alarm.pdf) | II-C, alarm priority after Eq. (2) | Page 2, right column above Section III |
| 3 | [CGAN pipeline](figures/03-synthesis.pdf) | III-B, before the corrected labels in Eq. (5) | Page 4, top across both columns |
| 4 | [Distributions](figures/04-distributions.pdf) | III-B, Table II and the KS distance | Page 4, both columns below Fig. 3 |
| 5 | [Software and Qwen](figures/05-software.pdf) | IV-A, model inventory and IV-D, local generation | Page 5, top across both columns |
| 6 | [Gain sensitivity](figures/06-gain.pdf) | VI-A, change in high-class recall | Page 7, left column below Table IV |
| 7 | [Methane replay](figures/07-sweep.pdf) | VI-C, alarm preservation | Page 7, right column above Table V |
| 8 | [Demo screens](figures/08-displays.pdf) | VI-C, after the methane replay results | Page 8, top across both columns |

Use the vector PDFs with pdfLaTeX. Run `pdflatex -halt-on-error FIELD-MIND-illustrated.tex` twice in this directory, or upload the illustrated source ZIP to Overleaf. The full text and captions are in the TeX file. For Word, insert the matching SVG or 600 dpi PNG from the figures package and preserve the aspect ratio. The two original 800 by 480 screenshots remain raster images at their original detail in every format.

To regenerate artwork inside the repository, run `python -B docs/paper/make_figures.py` with Matplotlib, NumPy, pandas and SciPy. The script reads the corrected gas tables, results.json, software_checks.json and the original preview.png files in mine_display/hmi and mine_display/industrial. Figure 1 follows the hardware reference. Figure 2 uses the 6,000 ppm row in the replay. Figure 3 applies only to the five severity tables. Figure 4 shows empirical distributions sampled for plotting with the exact KS gaps computed on all records. Figure 5 shows the proposed Jetson configuration. Figures 6 and 7 use the stored replay results. Figure 8 contains the demo previews. No field photographs or benchmark measurements are implied.
