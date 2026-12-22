"""Fixed and event-driven telemetry. Dashed links await field tests."""
from print_style import page, card, arrow, label, save, INK, BLUE, MINT, CORAL, LILAC, SAND


def draw():
    fig, ax = page(252, 150)
    card(ax,1,1,121,33,"Fixed node","Heltec V3, ten sensors\n11 readings every 3–4 s",BLUE)
    card(ax,130,1,121,33,"Portable vibration tag","ESP32-C3, Ra-02, SW-420\nEvents and heartbeats",CORAL,True)
    for x, text, pending in [(11,"433 MHz LoRa",False),(140,"Radio test pending",True)]:
        arrow(ax,(x,34),(x,48),pending)
        label(ax,x+6,41,text,align="left",color=INK)
    card(ax,1,48,250,23,"Heltec V3 gateway","SX1262 receiver appends received signal strength",LILAC)
    arrow(ax,(11,71),(11,87))
    label(ax,17,79,"USB serial at 115,200 baud",align="left",color=INK)
    card(ax,1,87,250,23,"Raspberry Pi logger and dashboard",
         "SQLite storage     •     Stale at 12 s     •     Offline at 30 s",MINT)
    arrow(ax,(11,110),(11,126),True)
    label(ax,17,118,"Field mapping and HTTP integration pending",align="left",color=INK)
    card(ax,1,126,250,23,"Jetson deployment target",
         "Alarm service, two displays and local Qwen 7B Q4",SAND,True)
    save(fig,"fig2-system")


if __name__ == "__main__":
    draw()
