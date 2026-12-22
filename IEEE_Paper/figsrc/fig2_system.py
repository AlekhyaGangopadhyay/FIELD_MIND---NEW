import sys; sys.path.insert(0, __file__.rsplit("figsrc", 1)[0] + "figsrc")
from style import *
OUT = __file__.rsplit("figsrc", 1)[0] + "figures/"
PREV = "C:/Users/Supratik/AppData/Local/Temp/claude/s/439649612186/scratchpad/fig/"

# ------------------------------------------------------------ Fig. 2: data path
W, H = 7.16, 2.05
fig, ax = canvas(W, H)
bw, gap, y0, bh = 1.12, 0.37, 0.92, 0.95
xs = [0.03 + i * (bw + gap) for i in range(5)]
items = [
    ("Fixed sensing node", "Heltec LoRa 32 V3\n10 sensors, 7 gas channels\n11 readings every 3 s", TEAL),
    ("LoRa gateway", "Heltec LoRa 32 V3\nSX1262, 433 MHz\nUSB, 115,200 baud", TEAL),
    ("Raspberry Pi", "SQLite log, dashboard\n1 s refresh\n12 s stale, 30 s offline", NAVY),
    ("NVIDIA Jetson", "Orin Nano profile\nlive hub, sensor models\nQwen2.5-7B Q4_K_M", NAVY),
    ("Operator displays", "Touchscreen HMI\nindustrial matrix\nassistant panel", MAROON),
]
for x, (t, b, c) in zip(xs, items):
    box(ax, x, y0, bw, bh, fc="white", ec=c, lw=0.8, r=0.04)
    ax.text(x + bw / 2, y0 + bh - 0.13, t, ha="center", va="center", fontsize=7.4, fontweight="bold", color=c)
    line(ax, [x + 0.08, x + bw - 0.08], [y0 + bh - 0.26] * 2, c=MID, lw=0.6)
    ax.text(x + bw / 2, y0 + 0.36, b, ha="center", va="center", fontsize=6.5, linespacing=1.25)
links = ["LoRa", "USB", "HTTP", "JSON"]
for i, l in enumerate(links):
    xa, xb = xs[i] + bw, xs[i + 1]
    yy = y0 + bh / 2 - 0.12
    arrow(ax, (xa + 0.01, yy), (xb - 0.01, yy), lw=0.9)
    ax.text((xa + xb) / 2, yy + 0.06, l, ha="center", va="bottom", fontsize=5.6, color=GRAY, linespacing=1.1)
# tag
tx = xs[0]
box(ax, tx, 0.07, bw, 0.6, fc="white", ec=TEAL, lw=0.9, r=0.04)
ax.text(tx + bw / 2, 0.47, "Portable vibration tag", ha="center", fontsize=6.9, fontweight="bold", color=TEAL)
ax.text(tx + bw / 2, 0.24, "XIAO ESP32-C3, Ra-02\nSW-420 event counter", ha="center", va="center", fontsize=6.4, linespacing=1.2)
line(ax, [tx + bw, xs[1] + bw / 2], [0.37, 0.37], c=GRAY)
arrow(ax, (xs[1] + bw / 2, 0.37), (xs[1] + bw / 2, y0 - 0.01), c=GRAY, lw=0.9)
ax.text(tx + bw + 0.10, 0.43, "LoRa events", fontsize=5.6, color=GRAY, va="bottom")
fig.savefig(OUT + "fig2-system.pdf"); fig.savefig(PREV + "new2.png", dpi=170)

# ------------------------------------------------------------ Fig. 3: decision service
W, H = 7.16, 2.75
fig, ax = canvas(W, H)
# lanes
box(ax, 0.03, 1.46, W - 0.06, 1.25, fc="#f7f8fa", ec=MID, lw=0.6, r=0.05, z=0.3)
box(ax, 0.03, 0.04, W - 0.06, 1.30, fc="#f7f8fa", ec=MID, lw=0.6, r=0.05, z=0.3)
ax.text(0.12, 2.60, "Alarm path (deterministic)", fontsize=7.2, fontweight="bold", color=NAVY, va="center")
ax.text(0.12, 1.24, "Explanation path (optional, text only)", fontsize=7.2, fontweight="bold", color=TEAL, va="center")

bw, bh = 1.22, 0.78
ya = 1.58
xa = [0.12, 1.66, 3.20, 4.74, 6.00]
wa = [1.22, 1.22, 1.22, 0.98, 1.05]
ta = [("Live service", "freshness, quality checks\n128 tunnel\u2013node pairs"),
      ("Predictors", "18 learned models\n2 structural monitors"),
      ("Reconciliation", "a = max(r, m)\nconflict flag"),
      ("Snapshot", "per-node readings\nand alerts"),
      ("Displays", "touchscreen\nindustrial matrix")]
cols = [NAVY, NAVY, MAROON, NAVY, NAVY]
for x, w, (t, b), c in zip(xa, wa, ta, cols):
    box(ax, x, ya, w, bh, fc="white", ec=c, lw=0.9, r=0.04)
    ax.text(x + w / 2, ya + bh - 0.14, t, ha="center", va="center", fontsize=7.2, fontweight="bold", color=c)
    ax.text(x + w / 2, ya + 0.27, b, ha="center", va="center", fontsize=6.3, linespacing=1.25)
for i in range(4):
    arrow(ax, (xa[i] + wa[i] + 0.01, ya + bh / 2), (xa[i + 1] - 0.01, ya + bh / 2), lw=0.9)
# rule path
ax.text(3.81, 2.52, r"rule $r_j$", fontsize=6.4, ha="center", color=GRAY)
line(ax, [xa[0] + 0.61, xa[0] + 0.61], [ya + bh, 2.44], c=GRAY)
line(ax, [xa[0] + 0.61, 3.81 - 0.30], [2.44, 2.44], c=GRAY)
line(ax, [3.81 + 0.30, 3.81 + 0.30], [2.44, ya + bh + 0.0], c=GRAY, lw=0.0)
arrow(ax, (3.81, 2.44), (3.81, ya + bh + 0.01), c=GRAY, lw=0.8)
line(ax, [3.81 - 0.30, 3.81], [2.44, 2.44], c=GRAY)
ax.text(2.40, 2.51, "concentration rules", fontsize=6.2, ha="center", color=GRAY)
# explanation lane
yb = 0.18; bh2 = 0.74
xb = [0.12, 1.66, 3.20, 4.74, 6.00]
tb = [("Retrieval", "MiniLM, 384-d\nFAISS, 762 entries"),
      ("Prompt", "1,024-token budget\n\u2264 256 output tokens"),
      ("Language model", "Qwen2.5-7B-Instruct\nQ4_K_M, llama.cpp"),
      ("Assistant panel", "explanation with\nsample time"),
      ("", "")]
for x, w, (t, b) in zip(xb[:4], wa[:4], tb[:4]):
    box(ax, x, yb, w, bh2, fc="white", ec=TEAL, lw=0.9, r=0.04)
    ax.text(x + w / 2, yb + bh2 - 0.14, t, ha="center", va="center", fontsize=7.2, fontweight="bold", color=TEAL)
    ax.text(x + w / 2, yb + 0.25, b, ha="center", va="center", fontsize=6.3, linespacing=1.25)
for i in range(3):
    arrow(ax, (xb[i] + wa[i] + 0.01, yb + bh2 / 2), (xb[i + 1] - 0.01, yb + bh2 / 2), c=TEAL, lw=0.9)
# snapshot -> prompt
sx = xa[3] + wa[3] / 2
line(ax, [sx, sx], [ya, 1.40], c=GRAY)
line(ax, [sx, 2.27], [1.40, 1.40], c=GRAY)
arrow(ax, (2.27, 1.40), (2.27, yb + bh2 + 0.01), c=GRAY, lw=0.8)
ax.text(3.45, 1.44, "alarms and readings", fontsize=6.0, ha="center", va="bottom", color=GRAY)
# assistant -> displays (text only)
ax_ = xb[3] + wa[3] / 2
line(ax, [ax_ + 0.35, 6.52], [yb + bh2 / 2, yb + bh2 / 2], c=TEAL, ls=(0, (3, 2)))
arrow(ax, (6.52, yb + bh2 / 2), (6.52, ya - 0.01), c=TEAL, lw=0.8, ls=(0, (3, 2)))
ax.text(6.58, 1.0, "text\nonly", fontsize=6.0, ha="left", va="center", color=TEAL, linespacing=1.1)
fig.savefig(OUT + "fig3-software.pdf"); fig.savefig(PREV + "new3.png", dpi=170)
