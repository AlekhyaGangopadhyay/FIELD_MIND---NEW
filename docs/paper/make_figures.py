"""Render the numbered IEEE figures from the checked project revision, without network access."""
from pathlib import Path
import json
import os

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = HERE / "figures"
OUT.mkdir(exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(HERE/"work"/"mpl"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import patches as P
from matplotlib.font_manager import findfont
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

matplotlib.rcParams.update({"font.family":"Arial" if "arial" in findfont("Arial").lower() else "DejaVu Sans",
    "font.size":8.4,"pdf.fonttype":42,"svg.fonttype":"path","axes.linewidth":0.6,
    "pdf.compression":9,"axes.unicode_minus":False,"savefig.facecolor":"white"})
R = json.loads((HERE/"results.json").read_text(encoding="utf8"))
S = json.loads((HERE/"software_checks.json").read_text(encoding="utf8"))
N, T, A, X = "#143451", "#006964", "#9D450F", "#A32A32"
D, G, L = "#354E61","#B7C7D0","#DBE5EA"
light = {N:"#EFF4F9", T:"#E9F6F3", A:"#FFF4E5", X:"#FDEDEE", D:"#F3F6F8"}
def page(w,h):
    global f, a, W, H
    W,H=w,h
    f=plt.figure(figsize=(w/72,h/72))
    a=f.add_axes((0,0,1,1),xlim=(0,w),ylim=(h,0))
    a.axis("off")

def save(name):
    f.canvas.draw()
    ren=f.canvas.get_renderer()
    for text in a.texts:
        b=text.get_window_extent(ren)
        if b.x0 < 0 or b.x1 > f.bbox.x1 or b.y0 < 0 or b.y1 > f.bbox.y1:
            raise ValueError((name, text.get_text(),b))
    for ext in ["png","pdf","svg"]:
        f.savefig(OUT/f"{name}.{ext}",dpi=600 if ext=="png" else 300)
    plt.close(f)

def txt(x,y,s,size=8.4,c=N,b=False,align="center",**kw):
    return a.text(x,y,s,ha=align,va="center",fontsize=size,color=c,
                  fontweight="bold" if b else "regular",linespacing=1.16,zorder=7,**kw)

def line(pts,c=N,w=0.95,dash=False,z=3):
    a.plot(*zip(*pts),color=c,lw=w,ls=(0,(3,2)) if dash else "-",solid_capstyle="round",
           solid_joinstyle="round",zorder=z)

def arr(*pts,c=N,dash=False,w=1):
    line(pts,c,w,dash)
    x,y=pts[-1]
    v=np.subtract(pts[-1],pts[-2])
    u=v/np.linalg.norm(v)
    l=np.array([-u[1],u[0]])*2.25
    a.add_patch(P.Polygon([(x,y),pts[-1]-5*u+l,pts[-1]-5*u-l],color=c,lw=0,zorder=5))

def box(x,y,w,h,c=N,bg=None,r=2,edge=.85,dash=False):
    a.add_patch(P.FancyBboxPatch((x,y),w,h,boxstyle=f"round,pad=0,rounding_size={r}",
        fc=light.get(c,"white") if bg is None else bg,ec=c,lw=edge,
        linestyle=(0,(3,2)) if dash else "-",zorder=1))

def node(x,y,w,h,t,u=None,c=N,dash=False,sz=8.7,sub=8.1):
    box(x,y,w,h,c,dash=dash)
    n=0 if not u else 1+u.count("\n")
    txt(x+w/2,y+h/2-n*5.05,t,sz,c,True)
    if n:txt(x+w/2,y+h/2+5.45,u,sub,D)

def dot(x,y,r=1.6,c=N,fc=None):
    a.add_patch(P.Circle((x,y),r,fc=fc or c,ec=c,lw=.75,zorder=4))

def bar(x,y,w,s,c=N):
    box(x,y,w,16,c,c,r=1)
    txt(x+w/2,y+8,s,8.4,"white",True)

def board(x,y,w,h,c=T):
    box(x,y,w,h,c,light[c],2)
    for dx in (3,w-3):
        for dy in np.arange(3,h-1,4): dot(x+dx,y+dy,.71,c,"white")
    box(x+6,y+4,w-12,h-9,c,c,1)
    box(x+w/2-4,y+h-3,8,5,N,"white",.5)

def radio(x,y,c=N):
    line([(x,y),(x,y-15)],c,1.2)
    dot(x,y-15,1.3,c)
    for r in (4.5,8,11.5):
        for off in (0,180):
            a.add_patch(P.Arc((x,y-15),r*2,r*2,theta1=off-40,theta2=off+40,lw=.95,ec=c,zorder=3))

def hardware():
    page(510,189)
    bar(2,2,171,"(a)   Sensing nodes")
    bar(207,2,104,"(b)   Gateway")
    bar(345,2,163,"(c)   Logging and inference")
    box(2,25,171,82,T,"white")
    txt(10,36,"Fixed node",9.4,T,True,"left")
    for i in range(6):
        x=18+15*(i%3)
        y=55+15*(i//3)
        dot(x,y,6.5,T,"#E5F4F0")
        for v in (-3,0,3):
            line([(x+v,y-3.6),(x+v,y+3.6)],T,.5,z=5)
            line([(x-3.6,y+v),(x+3.6,y+v)],T,.5,z=5)
    box(11,82,44,14,T,light[T],1)
    txt(33,89,"MG811",8.0,T,True)
    for k,t in enumerate(("Six MQ modules + MG811","Two ADS1115 converters","DHT22, dust and shock","Heltec V3 with SX1262","Reports every 3–4 s")):
        txt(63,49+12*k,t,8.1,D,k==3,"left")
    box(2,118,171,64,A,"white",dash=True)
    board(14,139,30,29,A)
    radio(46,147,A)
    txt(63,130,"Portable tag",9.2,A,True,"left")
    for k,t in enumerate(("XIAO ESP32-C3 + Ra-02","SW-420 interrupt","2 s count, three copies","5 min heartbeat")):
        txt(63,143+10.2*k,t,8.1,D,False,"left")
    box(207,47,104,101,N,"white")
    radio(281,77,N)
    board(238,60,33,31,N)
    line([(271,77),(281,77)],N)
    txt(259,104,"Heltec V3",9.3,N,True)
    txt(259,126,"433 MHz LoRa\nSF9, 125 kHz\nAppend RSSI",8.4,D)
    arr((173,64),(207,64),c=T)
    arr((173,151),(190,151),(190,126),(207,126),c=A,dash=True)
    txt(190,53,"LoRa",8,T,True)
    txt(190,163,"LoRa",8,A,True)
    arr((311,64),(345,64))
    txt(328,53,"USB",8,N,True)
    box(345,25,163,65,T,"white")
    board(354,39,35,34,T)
    txt(397,39,"Raspberry Pi",9.1,T,True,"left")
    txt(397,63,"115,200 baud\nSQLite event log\nLocal dashboard",8.3,D,False,"left")
    arr((366,90),(366,124),c=A,dash=True)
    txt(379,107,"Decode and calibrate\nper node",8.2,A,True,"left")
    box(345,124,163,58,N,"white")
    box(355,136,33,32,N,light[N],2)
    dot(371.5,152,12,N,"white")
    for k in range(6):
        a.add_patch(P.Wedge((371.5,152),10,k*60,k*60+34,width=7,fc=N,ec="none",zorder=5))
    dot(371.5,152,2)
    txt(397,137,"Jetson Orin Nano",9,N,True,"left")
    txt(397,161,"Live model service\nAlarm display feed\nQwen 7B Q4 GGUF",8.2,D,False,"left")
    save("01-hardware")

def alarm():
    page(250,190)
    assert R["methane_sweep"][60]==[6000,0,"critical",True]
    node(2,2,136,29,"Fresh sample?","Methane at 6,000 ppm",N)
    arr((138,17),(165,17),c=D,dash=True)
    txt(151,9,"No",7.8,D,True)
    txt(61,40,"Yes",7.8,T,True)
    node(165,2,83,29,"Stale input","No refresh",D,dash=True)
    arr((75,31),(75,49),c=T)
    arr((75,40),(190,40),(190,49),c=A)
    dot(75,40,1.55,N)
    node(2,49,113,33,"Stored MLP","Class 0 (low)",T)
    node(134,49,114,33,"Threshold rule","Critical at ≥5,000 ppm",A)
    arr((58,82),(58,98),c=T)
    arr((190,82),(190,98),c=A)
    node(2,98,246,33,"Retain highest-priority alert","Critical  >  danger  >  fault  >  warning  >  review",N)
    arr((125,131),(125,145),(58,145),(58,155),c=X)
    arr((125,145),(191,145),(191,155),c=A)
    dot(125,145,1.5)
    node(2,155,113,32,"Displayed alert","CRITICAL",X)
    node(134,155,114,32,"Disagreement","Low class vs. critical",A)
    save("02-alarm")

def synthesis():
    page(510,151)
    bar(2,2,223,"(a)   Conditional training by gas")
    bar(241,2,117,"(b)   Assembly",T)
    bar(374,2,134,"(c)   Evaluation",N)
    node(2,27,103,42,"Source rows","30,000 per gas\nOriginal bands")
    node(2,99,103,44,"Generator","32 noise values\n+ band label",T)
    node(122,27,103,42,"Discriminator","Source or generated\nwithin each band")
    node(122,99,103,44,"Generated rows","Constrain to band\n30,000 per gas",T)
    arr((105,48),(122,48))
    arr((105,121),(122,121),c=T)
    arr((174,99),(174,69),c=T)
    arr((132,69),(132,82),(53,82),(53,99),c=N,dash=True)
    txt(94,92,"Update",7.9,N,True)
    arr((54,27),(54,22),(233,22),(233,48),(241,48))
    node(241,27,117,42,"Append both sets","60,000 rows",T)
    node(241,99,117,44,"Relabel from ppm","Two cutoffs\nThree classes",T)
    arr((225,121),(233,121),(233,58),(241,58),c=T)
    arr((299,69),(299,99),c=T)
    node(374,99,134,44,"Stratified split","75% train, 25% test\nRandom state 42")
    arr((358,121),(374,121))
    node(374,27,134,42,"Compare predictors","45,000 training rows\n15,000 evaluation rows")
    arr((441,99),(441,69))
    save("03-synthesis")

names={"ch4":"CH₄","co":"CO","co2":"CO₂","h2":"H₂","h2s":"H₂S"}
def distribution():
    page(510,154)
    line([(95,9),(115,9)],T,1.6)
    txt(121,9,"Source",8.5,T,True,"left")
    line([(173,9),(193,9)],A,1.5,True)
    txt(199,9,"Generated",8.5,A,True,"left")
    txt(294,9,"30,000 rows per curve",8.4,D,False,"left")
    for i,(gas,lab) in enumerate(names.items()):
        m=R["severity"][gas]
        v=pd.read_csv(ROOT/f"gas_sensors/data/mine_part2_{gas}_balanced_cgan_corrected.csv").ppm.to_numpy()
        assert len(v)==60000 and np.isfinite(v).all()
        s,t=np.split(v,2)
        ks=ks_2samp(s,t,method="asymp")
        assert abs(ks.statistic-m["ks_ppm"])<1e-7
        x0=34+96*i; w=77
        txt(x0+w/2,28,lab,9.2,N,True,fontfamily="DejaVu Sans")
        txt(x0+w/2,40,"D = %.3f"%ks.statistic,8.2,D)
        limit=[25000,10000,5000,38000,30][i]
        ticks=[[0,12500,25000],[0,10,100,10000],[0,2500,5000],[0,19000,38000],[0,15,30]][i]
        ax=f.add_axes([x0/W,(H-120)/H,w/W,72/H])
        ax.spines[['top','right']].set_visible(False)
        ax.spines[['bottom','left']].set_color(G)
        ax.set_ylim(0,1.01)
        ax.set_yticks([0,.25,.5,.75,1],["0","","50","","100"] if not i else [""]*5)
        ax.grid(axis="y",color=L,lw=.6)
        ax.tick_params(length=0,labelcolor=D,pad=3,labelsize=7.6)
        def transform(values):
            return np.log10(np.asarray(values)+1) if gas=="co" else np.asarray(values)
        ax.set_xlim(0,transform(limit))
        ax.set_xticks(transform(ticks),[f"{k/1000:g}k" if k>=1000 else str(k) for k in ticks])
        for k,(values,color) in enumerate([(s,T),(t,A)]):
            xx=np.unique(np.r_[np.linspace(0,limit,550),np.geomspace(.001,limit,600),ks.statistic_location,limit])
            yy=np.searchsorted(np.sort(values),xx,side="right")/len(values)
            ax.step(transform(xx),yy,where="post",color=color,lw=1.35,ls=(0,(3,1.5)) if k else "-")
        gap=[np.mean(values<=ks.statistic_location) for values in (s,t)]
        xc=transform(ks.statistic_location)
        ax.plot([xc,xc],gap,color=N,lw=.8,marker="o",ms=2.8,clip_on=False,zorder=6)
    txt(6,84,"Cumulative share (%)",8,D,True,rotation=90)
    txt(264,145,"Reference concentration (ppm)     ·     CO axis uses log₁₀(1 + ppm)",8.1,D,True,fontfamily="DejaVu Sans")
    save("04-distributions")

def architecture():
    page(510,242)
    bar(2,2,506,"(a)   Live inference and independent alarm display")
    assert len(S["loaded"])==20 and S["loaded"][-2:]==["shock","wall_motion"]
    node(2,42,92,55,"Live service","Tunnel + node\nTime and quality\nFeature checks")
    for i,(t,s) in enumerate([("18 predictors","12 gas, 3 environment,\n3 steering"),("Structural checks","Shock and wall motion")]):
        y=26 if not i else 79
        node(108,y,121,42 if not i else 33,t,s,T)
        arr((94,69),(101,69),(101,y+18),(108,y+18),c=T)
        arr((229,y+18),(236,y+18),(236,69),(244,69),c=T)
    node(244,42,94,55,"Reconciliation","Rule priorities\nModel alerts\nConflict flags")
    node(352,42,73,55,"Snapshot","Per-node\nreadings and\nalerts")
    node(439,42,69,55,"Displays","Touchscreen\nIndustrial\nmatrix")
    arr((338,69),(352,69))
    arr((425,69),(439,69))
    arr((48,42),(48,21),(291,21),(291,42))
    txt(269,32,"Raw data",7.9,D,False,"right")
    bar(2,121,360,"(b)   Optional local explanation",T)
    node(2,149,102,49,"MiniLM + FAISS","384 dimensions\nTop two passages",T)
    node(2,208,102,29,"Site graph","Optional history",A,dash=True)
    node(120,161,110,63,"Prompt assembly","Question and alarms\nReadings and outputs\nEvidence if space allows",T,sub=7.9)
    arr((104,174),(120,174),c=T)
    arr((104,222),(112,222),(112,210),(120,210),c=A,dash=True)
    arr((388,97),(388,142),(175,142),(175,161),c=T)
    node(246,161,116,63,"Qwen2.5-7B-Instruct","Q4_K_M GGUF\nllama.cpp on Jetson\nDeployment profile",T)
    arr((230,192),(246,192),c=T)
    node(400,161,108,63,"Assistant panel","Explanation with\nsample time or\nunavailable status",T)
    arr((362,192),(400,192),c=T)
    arr((474,161),(474,97),c=T)
    txt(431,127,"Text only",8.3,T,True)
    save("05-software")

def gain():
    page(250,145)
    x=lambda val: 38+(val-55)*4.41
    for v in (60,70,80,90,100):
        line([(x(v),20),(x(v),111)],L,.85)
        txt(x(v),120,str(v),8,D)
    for i,(key,lab) in enumerate(names.items()):
        m=R["severity"][key]
        lo=m["gain"]["0.9"]["high_recall"]*100
        ref=m["mlp"]["high_recall"]*100
        y=28+i*19
        txt(28,y,lab,8.4,N,True,"right",fontfamily="DejaVu Sans")
        line([(x(lo),y),(x(ref),y)],D,1.1)
        dot(x(lo),y,2.8,A)
        box(x(ref)-2.65,y-2.65,5.3,5.3,T,T,0)
        a.patches[-1].set_zorder(5)
        txt(x(lo)-6,y,f"{lo:.1f}",7.7,A,True,"right")
    dot(58,7,2.8,A)
    txt(66,7,"Gain 0.9",8.1,A,True,"left")
    box(143,4.35,5.3,5.3,T,T,0)
    txt(153,7,"Gain 1.0",8.1,T,True,"left")
    txt(134,137,"High-class recall (%)",8.5,D,True)
    save("06-gain")

def sweep():
    page(250,139)
    rows=R["methane_sweep"]
    assert [r[0] for r in rows]==list(range(0,10001,100))
    assert all(r[1]==0 and r[3]==(r[2]!="none") for r in rows)
    x=lambda z: 53+183*z/10000
    for v in (0,2500,5000,7500,10000):
        line([(x(v),24),(x(v),104)],L,.75)
        txt(x(v),114,f"{v:,}",7.9,D)
    for lab,y in (("Critical",33),("Warning",56),("No alert",79),("Class 0",101)):
        txt(44,y,lab,8.2,N,True,"right")
    dot(34,9,2.4,T)
    txt(42,9,"Stored MLP",8.1,T,True,"left")
    box(123,6.6,4.8,4.8,N,N,0)
    txt(132,9,"Displayed status",8.1,N,True,"left")
    for status,y,c in [("critical",33,X),("warning",56,A),("none",79,N)]:
        xx=[x(v) for v,_,s,_ in rows if s==status]
        a.scatter(xx,[y]*len(xx),marker="s",s=6,color=c,lw=0,zorder=5)
        txt((xx[0]+xx[-1])/2,y-8,f"n = {len(xx)}",8,c,True)
    a.scatter([x(r[0]) for r in rows],[101]*len(rows),marker="o",s=5,color=T,lw=0,zorder=5)
    txt(144,93,"All 101 readings",7.9,T,True)
    txt(144,131,"Methane (ppm)",8.5,D,True)
    save("07-sweep")

def displays():
    page(510,174)
    for i,(folder,title) in enumerate([("hmi","(a)   Touchscreen   /   caution"),("industrial","(b)   Industrial matrix   /   critical")]):
        bar(2+257*i,2,249,title)
        ax=f.add_axes([(2+257*i)/W,2/H,249/W,149.4/H])
        ax.set_axis_off()
        pic=plt.imread(ROOT/"mine_display"/folder/"preview.png")
        assert pic.shape[:2]==(480,800)
        ax.imshow(pic,interpolation="none")
    save("08-displays")

if __name__=="__main__":
    for render in [hardware,alarm,synthesis,distribution,architecture,gain,sweep,displays]:
        render()
        print(render.__name__,"exported")
