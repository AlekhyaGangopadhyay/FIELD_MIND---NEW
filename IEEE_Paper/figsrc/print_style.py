"""Page coordinates in PDF points. Require genuine Times New Roman faces."""
from pathlib import Path
import matplotlib as mpl
mpl.use("Agg")
from matplotlib import font_manager, pyplot as plt
from matplotlib.patches import Rectangle, Polygon

PAPER = Path(__file__).resolve().parents[1]
OUT = PAPER / "figures"
OUT.mkdir(exist_ok=True)
for weight in ("normal", "bold"):
    font_manager.findfont(font_manager.FontProperties(
        family="Times New Roman", weight=weight), fallback_to_default=False)
mpl.rcParams.update({
    "font.family": "Times New Roman", "font.size": 8,
    "pdf.fonttype": 42, "axes.linewidth": 0.55,
    "xtick.major.width": .55, "ytick.major.width": .55,
    "xtick.major.size": 2, "ytick.major.size": 2, "axes.unicode_minus": False,
    "xtick.major.pad": 2, "ytick.major.pad": 2,
})


def save(fig, name):
    fig.savefig(OUT / (name + ".pdf"), metadata={"CreationDate": None})
    plt.close(fig)


def page(w, h):
    fig = plt.figure(figsize=(w/72, h/72))
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, w), ylim=(h, 0))
    ax.axis("off")
    return fig, ax


def label(ax, x, y, text, size=8, strong=False, align="center", color="black"):
    return ax.text(x, y, text, fontsize=size, weight="bold" if strong else "normal",
                   color=color, ha=align, va="center", linespacing=1.05)


# Light fills retain strong text contrast and distinguish functional groups.
INK = "#1d2d43"
BLUE = ("#dfedfb", "#356797")
CORAL = ("#fbe5de", "#b85844")
MINT = ("#e0f1e7", "#32775d")
LILAC = ("#ece8f8", "#705e98")
SAND = ("#fcf1d7", "#987020")
GRAY = ("#f1f4f7", "#53667a")


def rect(ax, x, y, w, h, scheme=BLUE, dashed=False, lw=.72):
    ax.add_patch(Rectangle((x,y),w,h,facecolor=scheme[0],edgecolor=scheme[1],
                           lw=lw,ls=(0,(3,2)) if dashed else "-",zorder=1))


def card(ax, x, y, w, h, title, detail="", scheme=BLUE, dashed=False):
    rect(ax, x, y, w, h, scheme, dashed)
    n = detail.count("\n")+1 if detail else 0
    label(ax,x+w/2,y+h/2-5*n,title,8.9,True,color=INK)
    if n:
        label(ax,x+w/2,y+h/2+5.4,detail,8,color=INK)


def wire(ax, *points, color=INK, dashed=False, lw=.8):
    ax.plot(*zip(*points),color=color,lw=lw,ls=(0,(3,1.6)) if dashed else "-",
            solid_capstyle="butt",solid_joinstyle="miter",zorder=2)


def arrow(ax, start, end, dashed=False, color=INK):
    x,y = end
    dx,dy = x-start[0],y-start[1]
    length = (dx**2+dy**2)**.5
    u,v = dx/length,dy/length
    bx,by = x-4*u,y-4*v
    wire(ax,start,(bx,by),color=color,dashed=dashed)
    ax.add_patch(Polygon([(x,y),(bx-1.7*v,by+1.7*u),(bx+1.7*v,by-1.7*u)],
                         color=color,lw=.35,zorder=3))
