import sys; sys.path.insert(0, __file__.rsplit("figsrc", 1)[0] + "figsrc")
from style import *
import matplotlib.pyplot as plt

W, H = 7.16, 4.0
fig, ax = canvas(W, H)

def netlabel(x, y, text, side="r", c=INK, fs=6.3):
    ha = "left" if side == "r" else "right"
    dx = 0.04 if side == "r" else -0.04
    ax.text(x + dx, y, text, fontsize=fs, ha=ha, va="center", color=c)

# ---------------- gas channels ----------------
rows = []
y = 3.28
names = ["MQ-2", "MQ-3", "MQ-4", None, "MQ-135", "MQ-136", "MG811", "MQ-7"]
for i, n in enumerate(names):
    yy = y - 0.285 * i - (0.45 if i >= 4 else 0)
    rows.append((n, yy))

ax.text(0.05, 3.86, "(a) Gas channels", fontsize=8, fontweight="bold")
ax.text(3.78, 3.86, "(b) Node controller", fontsize=8, fontweight="bold")
ax.text(5.80, 3.86, "(c) Digital and dust sensors", fontsize=8, fontweight="bold")

# module group
box(ax, 0.05, rows[-1][1] - 0.17, 0.92, rows[0][1] - rows[-1][1] + 0.17 + 0.35, fc="white", ec=MID, lw=0.6, r=0.04, z=0.4)
ax.text(0.51, rows[0][1] + 0.20, "Gas modules", fontsize=6.6, ha="center", color=GRAY)
for n, yy in rows:
    if n is None: continue
    box(ax, 0.12, yy - 0.095, 0.62, 0.19, n, fc=LIGHT, ec=NAVY, fs=7, lw=0.6)
    line(ax, [0.74, 1.12], [yy, yy])
    # divider block
    box(ax, 1.12, yy - 0.095, 0.34, 0.19, r"$\div$2", fc="white", ec=INK, fs=7, lw=0.6)
    line(ax, [1.46, 1.80], [yy, yy])

# ADS1115 boxes
def ads(i0, i1, title, addr):
    ytop = rows[i0][1] + 0.14 + 0.34
    ybot = rows[i1][1] - 0.14
    box(ax, 1.80, ybot, 1.05, ytop - ybot, fc=LIGHT, ec=TEAL, lw=0.8, r=0.04)
    ax.text(2.325, ytop - 0.09, title, ha="center", va="center", fontsize=7.2, fontweight="bold", color=TEAL)
    ax.text(2.325, ytop - 0.25, addr, ha="center", va="center", fontsize=6.4, color=GRAY)
    for k, i in enumerate(range(i0, i1 + 1)):
        yy = rows[i][1]
        ax.text(1.86, yy + 0.0, f"A{k}", fontsize=6.4, va="center", ha="left", color=TEAL)
        if rows[i][0] is None:
            ax.text(2.0, yy, "n.c.", fontsize=6.2, va="center", ha="left", color=GRAY)
    return ytop, ybot
t1, b1 = ads(0, 3, "ADS1115 #1", "0x48 (ADDR\u2192GND)")
t2, b2 = ads(4, 7, "ADS1115 #2", "0x49 (ADDR\u21923V3)")

# I2C bus: pins on the right edge of each ADS
sda_x, scl_x = 3.10, 3.24
for (t, b) in ((t1, b1), (t2, b2)):
    ym = (t + b) / 2
    ys, yc = ym + 0.06, ym - 0.06
    line(ax, [2.85, sda_x], [ys, ys], c=NAVY); ax.text(2.82, ys, "SDA", fontsize=6.1, ha="right", va="center")
    line(ax, [2.85, scl_x], [yc, yc], c=MAROON); ax.text(2.82, yc, "SCL", fontsize=6.1, ha="right", va="center")
    ax.plot([sda_x], [ys], "o", ms=1.8, c=NAVY, zorder=4); ax.plot([scl_x], [yc], "o", ms=1.8, c=MAROON, zorder=4)
    # supply pins
    ax.text(2.82, ym - 0.2, "VDD  +3V3", fontsize=5.8, ha="right", va="center", color=GRAY)
    ax.text(2.82, ym - 0.31, "GND", fontsize=5.8, ha="right", va="center", color=GRAY)

# Heltec
hx, hy, hw, hh = 3.78, 0.62, 1.46, 2.72
box(ax, hx, hy, hw, hh, fc="white", ec=NAVY, lw=1.0, r=0.05)
ax.text(hx + hw / 2, hy + hh - 0.17, "Heltec WiFi LoRa 32 V3", ha="center", fontsize=7.6, fontweight="bold", color=NAVY)
ax.text(hx + hw / 2, hy + hh - 0.34, "ESP32-S3 \u00b7 SX1262", ha="center", fontsize=6.8, color=INK)
box(ax, hx + 0.20, hy + 0.46, hw - 0.40, 0.42, "LoRa 433 MHz\nSF9 \u00b7 125 kHz", fc=LIGHT, ec=TEAL, fs=6.6, lw=0.6)
box(ax, hx + 0.20, hy + 0.06, hw - 0.40, 0.30, "SSD1306 OLED", fc=LIGHT, ec=GRAY, fs=6.4, lw=0.6)
# antenna
ax_x = hx + hw - 0.30
line(ax, [ax_x, ax_x], [hy + hh, hy + hh + 0.12], lw=0.8)
line(ax, [ax_x - 0.06, ax_x, ax_x + 0.06], [hy + hh + 0.22, hy + hh + 0.12, hy + hh + 0.22], lw=0.8)
ax.text(ax_x - 0.1, hy + hh + 0.13, "ANT", fontsize=6, ha="right", va="center", color=GRAY)

# left pins
lp = {"IO41": 2.74, "IO42": 2.54, "3V3": 2.10, "5V": 1.84, "GND": 1.58}
for k, yy in lp.items():
    line(ax, [hx - 0.20, hx], [yy, yy], lw=0.7)
    ax.text(hx + 0.05, yy, k, fontsize=6.3, va="center")
line(ax, [sda_x, sda_x], [(t1 + b1) / 2 + 0.06, lp["IO41"]], c=NAVY)
line(ax, [sda_x, hx - 0.20], [lp["IO41"]] * 2, c=NAVY)
line(ax, [sda_x, sda_x], [(t2 + b2) / 2 + 0.06, (t1 + b1) / 2 + 0.06], c=NAVY)
line(ax, [scl_x, scl_x], [(t1 + b1) / 2 - 0.06, lp["IO42"]], c=MAROON)
line(ax, [scl_x, hx - 0.20], [lp["IO42"]] * 2, c=MAROON)
line(ax, [scl_x, scl_x], [(t2 + b2) / 2 - 0.06, (t1 + b1) / 2 - 0.06], c=MAROON)
ax.text(3.17, (t1+b1)/2+0.0+0.62, "I\u00b2C bus", fontsize=6.2, ha="center", color=GRAY)
netlabel(hx - 0.20, lp["3V3"], "+3V3", side="l"); netlabel(hx - 0.20, lp["5V"], "+5 V", side="l")
gnd(ax, hx - 0.20, lp["GND"] - 0.0)
# right pins
rp = {"IO47": 2.92, "IO48": 2.50, "IO26": 2.04, "IO7": 1.82}
for k, yy in rp.items():
    line(ax, [hx + hw, hx + hw + 0.20], [yy, yy], lw=0.7)
    ax.text(hx + hw - 0.05, yy, k, fontsize=6.3, va="center", ha="right")

# right peripherals
px = 5.80; pw = 1.28
box(ax, px, 2.77, pw, 0.30, "DHT22 \u00b7 1-wire \u00b7 3V3", fc=LIGHT, ec=NAVY, fs=6.6, lw=0.6)
line(ax, [hx + hw + 0.20, px], [rp["IO47"]] * 2)
box(ax, px, 2.35, pw, 0.30, "SW-420 \u00b7 pulse \u00b7 3V3", fc=LIGHT, ec=NAVY, fs=6.6, lw=0.6)
line(ax, [hx + hw + 0.20, px], [rp["IO48"]] * 2)
box(ax, px, 1.15, pw, 1.00, fc=LIGHT, ec=NAVY, lw=0.6)
ax.text(px + pw / 2, 2.03, "GP2Y1010AU0F", ha="center", fontsize=6.8, fontweight="bold", color=NAVY)
ax.text(px + 0.06, 1.82, "pin 3  LED", fontsize=6.0, va="center")
ax.text(px + 0.06, 1.62, "pin 5  Vo", fontsize=6.0, va="center")
line(ax, [hx + hw + 0.20, px], [rp["IO26"]] * 2)
line(ax, [hx + hw + 0.20, px], [rp["IO7"]] * 2)
ax.text(px - 0.06, rp["IO26"] + 0.06, "LED trigger", fontsize=5.6, ha="right", color=GRAY)
ax.text(px - 0.06, rp["IO7"] - 0.09, "analog out", fontsize=5.6, ha="right", color=GRAY)
# V-LED network (150 ohm + 220 uF)
ax.text(px + 0.06, 1.42, "pin 1  V-LED", fontsize=6.0, va="center")
line(ax, [px + 0.78, px + 0.88], [1.42, 1.42])
resistor(ax, px + 1.01, 1.42, w=0.26, text="")
ax.text(px + 1.01, 1.51, "150 \u03a9", fontsize=5.6, ha="center", va="bottom", color=GRAY)
ax.text(px + 0.06, 1.23, "+5 V via 150 \u03a9; 220 \u00b5F to GND", fontsize=5.4, va="center", color=GRAY)

# power block
box(ax, 0.05, 0.12, 1.60, 0.42, "18650 shield V8\n2\u00d718650 \u00b7 5 V", fc=LIGHT, ec=MAROON, fs=6.8, lw=0.7)
line(ax, [1.65, 2.05], [0.40, 0.40], c=MAROON); ax.text(2.09, 0.40, "+5 V rail: gas heaters, Heltec 5V, dust Vcc", fontsize=6.2, va="center")
line(ax, [1.65, 2.05], [0.26, 0.26], c=INK); ax.text(2.09, 0.26, "Common ground", fontsize=6.2, va="center")

# divider legend
box(ax, 5.30, 0.04, 1.80, 0.80, fc="white", ec=MID, lw=0.6, r=0.04, z=0.4)
ax.text(5.38, 0.74, "\u00f72 block (seven channels)", fontsize=6.4, fontweight="bold", va="center")
yb = 0.50
ax.text(5.38, yb, "AO", fontsize=5.8, va="center")
line(ax, [5.55, 5.72], [yb, yb]); resistor(ax, 5.85, yb, w=0.26)
line(ax, [5.98, 6.28], [yb, yb]); ax.plot([6.28], [yb], "o", ms=1.8, c=INK, zorder=4)
line(ax, [6.28, 6.28], [yb, yb - 0.06]); resistor(ax, 6.28, yb - 0.11, w=0.10, h=0.07, vertical=True)
gnd(ax, 6.28, yb - 0.17)
line(ax, [6.28, 6.50], [yb, yb]); ax.text(6.53, yb, "ADC", fontsize=5.8, va="center")
ax.text(5.85, yb + 0.09, "10 k\u03a9", fontsize=5.6, ha="center", color=GRAY)
ax.text(6.36, yb - 0.11, "10 k\u03a9", fontsize=5.6, ha="left", va="center", color=GRAY)
ax.text(6.98, 0.12, r"$V_{\rm ADC}=V_{\rm AO}/2$", fontsize=6.2, ha="right", va="center")

fig.savefig(__file__.rsplit("figsrc", 1)[0] + "figures/fig1-circuit.pdf")
fig.savefig("C:/Users/Supratik/AppData/Local/Temp/claude/s/439649612186/scratchpad/fig/new1.png", dpi=170)
