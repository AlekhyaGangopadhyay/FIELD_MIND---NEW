"""Shared Times New Roman style for all paper figures."""
import matplotlib as mpl
from matplotlib import font_manager as fm
from matplotlib.patches import FancyBboxPatch, Rectangle, Polygon
import numpy as np

for f in ("times.ttf", "timesbd.ttf", "timesi.ttf", "timesbi.ttf"):
    fm.fontManager.addfont("C:/Windows/Fonts/" + f)
mpl.rcParams.update({
    "font.family": "Times New Roman",
    "mathtext.fontset": "custom",
    "mathtext.rm": "Times New Roman",
    "mathtext.it": "Times New Roman:italic",
    "mathtext.bf": "Times New Roman:bold",
    "pdf.fonttype": 42, "ps.fonttype": 42,
    "font.size": 7.5, "axes.linewidth": 0.5,
    "xtick.major.width": 0.5, "ytick.major.width": 0.5,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "axes.unicode_minus": False,
})

INK = "#1a1a1a"; NAVY = "#1f3a5f"; TEAL = "#2b6f6b"; MAROON = "#8a2c3a"
AMBER = "#c98a1a"; GRAY = "#6e6e6e"; LIGHT = "#eef1f5"; MID = "#c9d0d9"

def box(ax, x, y, w, h, text="", fc=LIGHT, ec=NAVY, lw=0.7, fs=7.5, bold=False,
        ls="-", color=INK, ha="center", va="center", r=0.03, tx=None, ty=None, z=2):
    p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                       fc=fc, ec=ec, lw=lw, ls=ls, zorder=z)
    ax.add_patch(p)
    if text:
        ax.text(x + w / 2 if tx is None else tx, y + h / 2 if ty is None else ty, text,
                ha=ha, va=va, fontsize=fs, color=color,
                fontweight="bold" if bold else "normal", zorder=z + 1, linespacing=1.15)
    return p

def line(ax, xs, ys, c=INK, lw=0.7, ls="-", z=1, **k):
    ax.plot(xs, ys, c=c, lw=lw, ls=ls, zorder=z, solid_capstyle="butt", **k)

def arrow(ax, p0, p1, c=INK, lw=0.7, ls="-", z=1, ms=5):
    ax.annotate("", xy=p1, xytext=p0, zorder=z,
                arrowprops=dict(arrowstyle="-|>", color=c, lw=lw, ls=ls,
                                shrinkA=0, shrinkB=0, mutation_scale=ms))

def canvas(w, h):
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(w, h))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, w); ax.set_ylim(0, h); ax.axis("off")
    return fig, ax

def gnd(ax, x, y, c=INK):
    line(ax, [x, x], [y, y - 0.05], c=c)
    for i, hw in enumerate((0.06, 0.04, 0.02)):
        line(ax, [x - hw, x + hw], [y - 0.05 - i * 0.025] * 2, c=c, lw=0.6)

def resistor(ax, x, y, w=0.26, h=0.09, text="", vertical=False, fs=6):
    if vertical:
        ax.add_patch(Rectangle((x - h / 2, y - w / 2), h, w, fc="white", ec=INK, lw=0.6, zorder=3))
        if text: ax.text(x + h / 2 + 0.03, y, text, fontsize=fs, va="center", ha="left")
    else:
        ax.add_patch(Rectangle((x - w / 2, y - h / 2), w, h, fc="white", ec=INK, lw=0.6, zorder=3))
        if text: ax.text(x, y + h / 2 + 0.03, text, fontsize=fs, ha="center", va="bottom")
