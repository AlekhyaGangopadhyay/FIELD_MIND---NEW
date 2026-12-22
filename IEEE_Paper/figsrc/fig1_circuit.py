"""As-built fixed node. Pin assignments follow hardware reference 3.3–3.5."""
from print_style import (page, rect, label, wire, arrow, save,
                         INK, BLUE, CORAL, MINT, LILAC, SAND, GRAY)


def draw():
    fig, ax = page(516, 205)

    def txt(x,y,s,bold=False,align="center",size=8,ink=INK):
        label(ax,x,y,s,size,bold,align,ink)

    for x, title in [(1,"(a)  Analog gas channels"), (142,"(b)  Conversion"),
                     (284,"(c)  Acquisition and radio"),(415,"(d)  Other sensors")]:
        txt(x,5,title,True,"left",8.8)
    # Each signal passes through an independent pair of equal resistors.
    groups = [(14,BLUE,"0x48","GND",[("MQ-2","LPG / smoke"),("MQ-3","Alcohol"),
                                     ("MQ-4","Methane"),None]),
              (86,MINT,"0x49","3.3 V",[("MQ-135","Mixed gas"),("MQ-136","H₂S"),
                                      ("MG811","CO₂"),("MQ-7","CO")])]
    for y, scheme, addr, strap, sensors in groups:
        rect(ax,142,y,80,66,scheme)
        txt(182,y+7,"ADS1115   "+addr,True,size=8.4)
        for k,item in enumerate(sensors):
            cy=y+19+13*k
            txt(148,cy,"A"+str(k),True,"left")
            if item:
                rect(ax,1,cy-5.7,87,11.4,scheme,lw=.5)
                txt(4,cy,item[0],True,"left")
                txt(85,cy,item[1],False,"right")
                wire(ax,(88,cy),(102,cy))
                rect(ax,102,cy-4.8,22,9.6,SAND,lw=.55)
                txt(113,cy,"÷2",True)
                arrow(ax,(124,cy),(142,cy))
            else:
                txt(135,cy,"Unused",False,"right",8,GRAY[1])
        txt(215,y+22,"SDA",True,"right")
        txt(215,y+36,"SCL",True,"right")
        txt(215,y+50,"ADDR",False,"right")
        txt(215,y+59,strap,False,"right")
    # A common I2C pair. The open crossover on SCL has no junction with SDA.
    for xx, yy, pin, shade in [(235,36,"GPIO41",BLUE[1]),(248,50,"GPIO42",MINT[1])]:
        wire(ax,(222,yy),(xx,yy),(xx,yy+72),(222,yy+72),color=shade,lw=1)
        if pin == "GPIO41":
            arrow(ax,(xx,yy),(284,yy),color=shade)
            arrow(ax,(267,yy),(xx+2,yy),color=shade)
        else:
            arrow(ax,(284,yy),(xx+2,yy),color=shade)
        ax.plot(xx,yy,"o",ms=2.7,color=shade,zorder=4)
    wire(ax,(232.7,50),(237.3,50),color="white",lw=3)
    wire(ax,(222,50),(248,50),color=MINT[1],lw=1)
    txt(253,21,"I²C bus",True)
    txt(253,29,"100 kHz")
    rect(ax,284,14,96,138,LILAC)
    txt(332,22,"Heltec WiFi LoRa",True,size=9)
    txt(332,30,"32 V3",True,size=8.5)
    for y,pin in [(36,41),(50,42)]:
        txt(288,y+1,"GPIO"+str(pin),True,"left")
    for y,pin in [(48,47),(72,48),(103,26),(123,7)]:
        txt(376,y,"GPIO"+str(pin),True,"right")
    for y,s in [(67,"ESP32-S3"),(84,"SX1262"),(96,"433 MHz"),(108,"SF9")]:
        txt(290,y,s,True if y in (67,84) else False,"left",8.3)
    txt(332,142,"Onboard OLED",True)
    rect(ax,415,29,100,25,BLUE)
    txt(465,36,"DHT22",True)
    txt(465,46,"Temperature and RH")
    rect(ax,415,61,100,23,MINT)
    txt(465,67,"SW-420",True)
    txt(465,77,"Pulse interrupt")
    rect(ax,415,91,100,61,CORAL)
    txt(465,98,"GP2Y1010AU0F",True)
    txt(420,106,"Pin 3   LED trigger",False,"left")
    txt(420,122,"Pin 5   Dust voltage",False,"left")
    txt(465,136,"Pin 1   150 Ω to 5 V")
    txt(465,146,"220 µF to ground")
    for y,name in [(48,"Data"),(72,"Pulses"),(103,"LED"),(123,"Analog")]:
        txt(397.5,y-5,name)
        arrow(ax,*(((380,y),(415,y)) if y==103 else ((415,y),(380,y))))
    # Enlarged electrical detail for one divider, repeated on all seven inputs.
    rect(ax,1,160,221,44,SAND)
    txt(8,168,"Divider on each gas output",True,"left",8.7)
    txt(8,182,"AO",True,"left")
    wire(ax,(23,182),(41,182))
    for x in [41,128]:
        rect(ax,x,178,32,8,("white",INK),lw=.65)
        txt(x+16,182,"10 kΩ")
    wire(ax,(73,182),(128,182))
    ax.plot(99,182,"o",color=INK,ms=3)
    arrow(ax,(99,182),(99,197))
    txt(106,196,"ADC input",True,"left")
    wire(ax,(160,182),(185,182),(185,189))
    for i in range(3):
        wire(ax,(178+2*i,189+2*i),(192-2*i,189+2*i))
    txt(199,182,"GND")
    rect(ax,230,160,285,44,GRAY)
    txt(237,168,"Power distribution",True,"left",8.7)
    txt(507,168,"V8 shield, two 18650 cells",False,"right")
    for y,rail,desc in [(179,"5 V","Heltec supply, gas modules and dust sensor"),
                        (189,"3.3 V","Both converters, DHT22 and SW-420"),
                        (199,"GND","Common return for all modules and dividers")]:
        txt(237,y,rail,True,"left")
        txt(273,y,desc,False,"left")
    save(fig,"fig1-circuit")


if __name__ == "__main__":
    draw()
