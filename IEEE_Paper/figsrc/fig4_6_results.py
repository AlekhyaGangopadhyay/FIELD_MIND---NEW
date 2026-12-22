import sys; sys.path.insert(0, __file__.rsplit("figsrc", 1)[0] + "figsrc")
from style import *
import matplotlib.pyplot as plt, pandas as pd, numpy as np
from matplotlib.ticker import FuncFormatter
ROOT = __file__.rsplit("figsrc", 1)[0]; OUT = ROOT + "figures/"
PREV = "C:/Users/Supratik/AppData/Local/Temp/claude/s/439649612186/scratchpad/fig/"
DATA = "D:/Users/SUPRATIK/FieldMind/FIELD_MIND---NEW/gas_sensors/data/"

# ---------------------------------------------------------------- Fig. 4 CDFs
gases = [("ch4", r"CH$_4$"), ("co", "CO"), ("co2", r"CO$_2$"), ("h2", r"H$_2$"), ("h2s", r"H$_2$S")]
fig, axs = plt.subplots(1, 5, figsize=(7.16, 1.75))
fig.subplots_adjust(left=0.065, right=0.995, bottom=0.27, top=0.86, wspace=0.34)
def ecdf(v):
    u, c = np.unique(v, return_counts=True); return u, np.cumsum(c) / len(v)
def kfmt(x, _):
    return f"{x/1000:g}k" if abs(x) >= 1000 else f"{x:g}"
for ax, (g, lab) in zip(axs, gases):
    d = pd.read_csv(DATA + f"mine_part2_{g}_balanced_cgan_corrected.csv")
    a, b = d.ppm.values[:30000], d.ppm.values[30000:]
    tf = (lambda v: np.log10(1 + v)) if g == "co" else (lambda v: v)
    ua, ca = ecdf(a); ub, cb = ecdf(b)
    ax.step(tf(ua), ca * 100, where="post", c=NAVY, lw=1.0, label="Source")
    ax.step(tf(ub), cb * 100, where="post", c=MAROON, lw=0.9, ls=(0, (3, 1.6)), label="Generated")
    grid = np.union1d(ua, ub)
    Fa = np.searchsorted(ua, grid, side="right") / len(ua) if False else np.interp(grid, ua, ca, left=0)
    Fa = np.array([ca[np.searchsorted(ua, v, side="right") - 1] if v >= ua[0] else 0 for v in grid])
    Fb = np.array([cb[np.searchsorted(ub, v, side="right") - 1] if v >= ub[0] else 0 for v in grid])
    k = np.argmax(np.abs(Fa - Fb)); D = abs(Fa[k] - Fb[k])
    x = tf(grid[k])
    ax.plot([x, x], [Fa[k] * 100, Fb[k] * 100], c=INK, lw=1.2, zorder=5)
    ax.set_title(f"{lab}   $D_{{\\mathrm{{KS}}}}$ = {D:.3f}", fontsize=7.4, pad=3)
    ax.set_ylim(0, 101); ax.grid(axis="y", lw=0.3, c="#d8d8d8")
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    if g == "co":
        ax.set_xticks([0, 1, 2, 3]); ax.set_xticklabels(["0", "10", "100", "1k"])
        ax.set_xlim(0, np.log10(1 + a.max()) * 1.0)
        ax.set_xticks([0, 1, 2, np.log10(1 + a.max())]); ax.set_xticklabels(["0", "10", "100", "10k"][:4])
    else:
        ax.xaxis.set_major_formatter(FuncFormatter(kfmt)); ax.set_xlim(0, max(a.max(), b.max()))
        from matplotlib.ticker import MaxNLocator
        ax.xaxis.set_major_locator(MaxNLocator(3, steps=[1, 2, 5, 10], prune=None))
    ax.tick_params(labelsize=6.5)
    if g != "ch4": ax.set_yticklabels([])
axs[0].set_ylabel("Cumulative share (%)", fontsize=7.2)
axs[3].legend(loc="lower right", fontsize=6.3, frameon=False, handlelength=1.8, borderaxespad=0.2)
fig.text(0.53, 0.02, "Reference concentration (ppm); the CO axis is log$_{10}(1+c)$", ha="center", fontsize=7.2)
fig.savefig(OUT + "fig4-distributions.pdf"); fig.savefig(PREV + "new4.png", dpi=170); plt.close(fig)

# ---------------------------------------------------------------- Fig. 5 paired CO decisions
fig, (a1, a2) = plt.subplots(1, 2, figsize=(3.5, 1.95))
fig.subplots_adjust(left=0.115, right=0.985, bottom=0.2, top=0.87, wspace=0.40)
pts = {"Rule": (526, 482, "o", GRAY), "Tree": (66, 871, "s", TEAL), "Maximum": (1174, 224, "^", MAROON)}
a1.plot([526, 1174], [482, 224], c=INK, lw=0.6, ls=(0, (4, 2)), zorder=1)
for k, (f, m, mk, c) in pts.items():
    a1.scatter(f, m, marker=mk, s=26, c=c, zorder=3, edgecolors="white", linewidths=0.5)
a1.annotate("Rule", (526, 482), xytext=(-6, 6), textcoords="offset points", fontsize=6.4, ha="right")
a1.annotate("Tree", (66, 871), xytext=(8, 3), textcoords="offset points", fontsize=6.4)
a1.annotate("Maximum", (1174, 224), xytext=(0, -12), textcoords="offset points", fontsize=6.4, ha="center")
a1.text(900, 460, "equal loss\nat 2.51", fontsize=5.8, ha="left", color=GRAY, linespacing=1.1)
a1.set_xlim(0, 1350); a1.set_ylim(0, 1000)
a1.set_xlabel("False highs", fontsize=6.8); a1.set_ylabel("Missed highs", fontsize=6.8)
a1.set_title("(a) Error trade-off", fontsize=7, pad=3)
r_ = np.linspace(0.5, 4.5, 100)
L = {"Rule": (482, 526, GRAY, "-"), "Tree": (871, 66, TEAL, (0, (4, 1.5))), "Maximum": (224, 1174, MAROON, "-")}
for k, (m, f, c, ls) in L.items():
    a2.plot(r_, m * r_ + f, c=c, ls=ls, lw=1.1)
a2.text(4.1, 871 * 4.5 + 66 - 20, "Tree", color=TEAL, fontsize=6.4, ha="right", va="top")
a2.text(4.45, 482 * 4.5 + 526 + 90, "Rule", color=GRAY, fontsize=6.4, ha="right")
a2.text(4.45, 224 * 4.5 + 1174 - 90, "Maximum", color=MAROON, fontsize=6.4, ha="right", va="top")
for x0, y0 in [((526 - 66) / (871 - 482), 482 * (526 - 66) / (871 - 482) + 526), (648 / 258, 482 * 648 / 258 + 526)]:
    a2.plot([x0], [y0], "o", ms=3, mfc="white", mec=INK, mew=0.7, zorder=4)
    a2.plot([x0, x0], [0, y0], c=INK, lw=0.4, ls=":")
    a2.text(x0 + (0.0 if x0 > 2 else -0.0), 60, f"{x0:.2f}", fontsize=5.8, ha="left", va="bottom", rotation=90)
a2.set_xlim(0.5, 4.5); a2.set_ylim(0, 4200)
a2.set_xlabel(r"Cost ratio $C_m/C_f$", fontsize=6.8, labelpad=2); a2.set_ylabel(r"Loss ($\times C_f$)", fontsize=6.8)
a2.set_xticks([1, 2, 3, 4])
a2.set_title("(b) Expected loss", fontsize=7, pad=3)
for a in (a1, a2):
    for s_ in ("top", "right"): a.spines[s_].set_visible(False)
    a.tick_params(labelsize=6.2); a.grid(lw=0.3, c="#e2e2e2"); a.set_axisbelow(True)
fig.savefig(OUT + "fig5-co-decisions.pdf"); fig.savefig(PREV + "new5.png", dpi=190); plt.close(fig)

# ---------------------------------------------------------------- Fig. 6 alarm traces
fig, axs = plt.subplots(2, 1, figsize=(3.5, 2.75))
fig.subplots_adjust(left=0.17, right=0.985, bottom=0.14, top=0.93, hspace=0.62)
lv = ["None", "Warning", "Critical"]
def common(ax, xmax, lo):
    ax.axvspan(-xmax * 0.01, lo, fc="#ececec", lw=0, zorder=0)
    ax.set_ylim(-0.4, 2.4); ax.set_yticks([0, 1, 2]); ax.set_yticklabels(lv, fontsize=6.4)
    ax.grid(axis="y", lw=0.3, c="#e2e2e2"); ax.tick_params(labelsize=6.3)
    for s_ in ("top", "right"): ax.spines[s_].set_visible(False)
ax = axs[0]; x = np.arange(0, 10001, 100)
rule = np.where(x >= 5000, 2, np.where(x > 1000, 1, 0))
common(ax, 10000, 200); ax.set_xlim(-100, 10100)
ax.step(x, np.zeros_like(x) - 0.12, where="post", c=TEAL, lw=1.1, label="Network")
ax.step(x, rule + 0.0, where="post", c=MAROON, lw=1.7, label="Displayed")
ax.step(x, rule, where="post", c=GRAY, lw=0.0)
ax.text(3000, 1.2, "39 warnings", fontsize=6.0, ha="center"); ax.text(7500, 2.17, "51 critical", fontsize=6.0, ha="center")
ax.text(5000, 0.12, "network: class 0 at all 101 inputs", fontsize=6.0, ha="center", color=TEAL)
ax.xaxis.set_major_formatter(FuncFormatter(kfmt)); ax.set_xlabel("Injected CH$_4$ (ppm)", fontsize=6.8, labelpad=1)
ax.set_title("(a) Methane", fontsize=7, pad=3, loc="left")
ax = axs[1]; x = np.arange(0, 101)
rule = np.where(x >= 50, 2, np.where(x >= 25, 1, 0))
disp = np.where(x >= 47, 2, np.where(x >= 19, 1, 0))
common(ax, 100, 20); ax.set_xlim(-1, 101)
for lo, hi in ((19, 24.99), (47, 49.99)):
    ax.axvspan(lo, hi + 0.01, fc="#cfe3e1", lw=0, zorder=1)
ax.step(x, rule - 0.07, where="post", c=GRAY, lw=1.0, ls=(0, (3, 1.5)), label="Rule", zorder=3)
ax.step(x, disp + 0.0, where="post", c=MAROON, lw=1.5, label="Displayed", zorder=4)
ax.text(22, 0.45, "+1", fontsize=5.8, ha="center", color=TEAL); ax.text(48.5, 0.6, "+1", fontsize=5.8, ha="center", color=TEAL)
ax.text(21.5, 2.2, "", fontsize=5)
ax.set_xlabel("Injected CO (ppm)", fontsize=6.8, labelpad=1)
ax.set_title("(b) Carbon monoxide  (teal bands: model raised the rule)", fontsize=7, pad=3, loc="left")
h, l = axs[1].get_legend_handles_labels()
axs[1].legend(h, l, fontsize=6, frameon=False, loc="center right", bbox_to_anchor=(1.0, 0.45), handlelength=1.8)
h, l = axs[0].get_legend_handles_labels()
axs[0].legend(h, l, fontsize=6, frameon=False, loc="center right", bbox_to_anchor=(1.0, 0.40), handlelength=1.8)
fig.savefig(OUT + "fig6-alarm-ribbons.pdf"); fig.savefig(PREV + "new6.png", dpi=190); plt.close(fig)
