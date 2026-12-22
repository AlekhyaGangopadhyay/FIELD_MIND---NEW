"""Render only the hardware review schematic, leaving earlier artwork intact."""
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
import make_figures as fig
from make_figures import page,bar,node,txt,box,board,radio,arr,line,T,D,N,A

fig.OUT=HERE
page(510,191)
bar(2,2,177,"(a)   Sensing nodes")
bar(210,2,104,"(b)   Radio gateway")
bar(345,2,163,"(c)   Logging and inference")
box(2,25,177,88,T,"white")
txt(10,36,"Fixed node on perfboard",9.3,T,True,"left")
txt(10,50,"Heltec V3 with SX1262",8.4,N,True,"left")
txt(10,63,"Two ADS1115 converters, inputs A0 to A3",8.1,D,False,"left")
for j,(address,order) in enumerate([("0x48","MQ-2, MQ-3, MQ-4, unused"),("0x49","MQ-135, MQ-136, MG811, MQ-7")]):
    txt(10,76+j*11,address,8,T,True,"left")
    txt(39,76+j*11,order,8,D,False,"left")
txt(10,102,"DHT22, GP2Y1010AU0F and SW-420",8.3,D,False,"left")
box(2,122,177,66,A,"white",dash=True)
txt(10,134,"Portable tag",9.2,A,True,"left")
txt(170,134,"Test pending",8.1,A,True,"right")
for j,t in enumerate(("XIAO ESP32-C3, Ra-02 (SX1278), SW-420","Design: 2 s count, three event copies","30 s suppression, 5 min heartbeat")):
    txt(10,150+12*j,t,8.1,D,False,"left")
box(210,32,104,142,N,"white")
board(240,43,32,31,N)
radio(282,60,N)
line([(272,60),(282,60)],N)
txt(262,87,"Heltec V3",9.4,N,True)
for i,t in enumerate(("SX1262, 433 MHz","SF9, 125 kHz","Coding rate 4/7","Sync 0x12, CRC on","10 dBm transmit","Append RSSI")):
    txt(262,102+12*i,t,8.2,D)
arr((179,69),(210,69),c=T)
arr((179,154),(210,154),c=A,dash=True)
txt(194,59,"LoRa",8,T,True)
txt(194,144,"LoRa",8,A,True)
arr((314,69),(345,69))
txt(329,59,"USB",8,N,True)
box(345,25,163,75,T,"white")
txt(356,37,"Raspberry Pi",9.2,T,True,"left")
for k,t in enumerate(("115,200 baud, 8N1","SQLite readings and tag events","Local display refresh every 1 s","Stale at 12 s, offline at 30 s")):
    txt(356,51+12*k,t,8.3,D,False,"left")
arr((356,100),(356,133),c=A,dash=True)
txt(366,116,"Live link pending\nMap fields, units and time",8.1,A,True,"left")
box(345,133,163,55,A,"white",dash=True)
txt(356,145,"Jetson",9.2,A,True,"left")
txt(356,159,"Qwen 7B Q4 GGUF on device",8.4,D,False,"left")
txt(356,175,"Exact board unconfirmed",8.3,D,False,"left")
fig.save("hardware")
