"""Paired CO operating points and their cost crossovers (Table V)."""
from matplotlib import pyplot as plt
import numpy as np
from print_style import INK, save

# false highs, missed highs, color, marker, line style
POINTS = {"Tree": (66,871,"#24755d","s",(0,(4,1.6))),
          "Rule": (526,482,"#1b63a0","o","-"),
          "Maximum": (1174,224,"#b74730","^",(0,(5,1.5,1,1.5)))}


def draw():
    fig,(a,b)=plt.subplots(1,2,figsize=(252/72,134/72))
    fig.subplots_adjust(left=.146,right=.984,top=.867,bottom=.225,wspace=.52)
    a.set(xlim=(0,1400),ylim=(0,1040),xticks=[0,600,1200],yticks=[0,250,500,750,1000])
    b.set(xlim=(.5,4.5),ylim=(0,4350),xticks=range(1,5),yticks=[0,1000,2000,3000,4000])
    a.set_title("(a)  CO errors",weight="bold",fontsize=8.8,color=INK,pad=5)
    b.set_title("(b)  Total loss",weight="bold",fontsize=8.8,color=INK,pad=5)
    a.set_xlabel("False highs",labelpad=1.5)
    a.set_ylabel("Missed highs",labelpad=1)
    b.set_xlabel("Cost ratio",labelpad=1.5)
    b.set_ylabel("Loss (false-high units)",labelpad=1)
    x=np.linspace(.5,4.5,100)
    a.plot([526,1174],[482,224],color="#777c82",lw=.8,ls="--")
    for name,(f,m,c,mk,ls) in POINTS.items():
        a.plot(f,m,marker=mk,ms=5,color=c,mec="white",mew=.45)
        u,v,ha={"Tree":(152,889,"left"),"Rule":(512,581,"center"),
                "Maximum":(1320,104,"right")}[name]
        a.text(u,v,name,color=c,size=8,weight="bold",ha=ha,va="center")
        b.plot(x,m*x+f,color=c,lw=1.2,ls=ls)
        u,v={"Tree":(3.4,3910),"Rule":(4.28,2930),"Maximum":(4.33,1290)}[name]
        b.text(u,v,name,color=c,size=8,weight="bold",ha="right",va="center")
    for left,right in [("Tree","Rule"),("Rule","Maximum")]:
        f1,m1,*_=POINTS[left]
        f2,m2,*_=POINTS[right]
        ratio=(f2-f1)/(m1-m2)
        y=m1*ratio+f1
        b.plot([ratio,ratio],[0,y],color=INK,lw=.6,ls=":")
        b.plot(ratio,y,"o",ms=3.7,mfc="white",mec=INK,mew=.8)
        b.text(ratio,335,f"{ratio:.2f}",va="center",ha="center",size=7.6,
               bbox={"fc":"white","ec":"none","pad":.4})
    for ax in a,b:
        ax.set_axisbelow(True)
        ax.grid(color="#d5dce3",lw=.4)
        ax.tick_params(labelsize=7.6,colors=INK)
        for sp in ax.spines.values():
            sp.set_color("#6b7e91")
    save(fig,"fig5-co-decisions")


if __name__ == "__main__":
    draw()
