"""Regenerate Figs. 4 and 6 from the archive or from the exported plotting data."""
import argparse
import json
from pathlib import Path
import numpy as np
from matplotlib.patches import Rectangle
from matplotlib import pyplot as plt
from print_style import PAPER, page, label, save, INK

GASES = {"ch4": "CH₄", "co": "CO", "co2": "CO₂", "h2": "H₂", "h2s": "H₂S"}
TICKS = [[0, 10000, 20000], [0, 10, 100, 1000, 10000], [0, 2000, 4000],
         [0, 15000, 30000], [0, 10, 20, 30]]
STATES = ["none", "warning", "critical"]
CACHE = Path(__file__).with_name("plot_data.npz")


def export(root):
    """Store empirical counts, not source records, and the two 101-point replays."""
    import pandas as pd
    arrays = {}
    for gas in GASES:
        file = root / "gas_sensors/data" / f"mine_part2_{gas}_balanced_cgan_corrected.csv"
        ppm = pd.read_csv(file, usecols=["ppm"]).ppm.to_numpy()
        assert len(ppm) == 60000 and np.isfinite(ppm).all()
        for group, part in zip(("src", "gen"), np.split(ppm, 2)):
            values, counts = np.unique(part, return_counts=True)
            arrays[gas + group] = np.vstack((values, counts))
    replay = json.loads((root/"docs/paper/track7/replay.json").read_text())["gas"]
    for gas in ("ch4", "co"):
        modes = replay[gas]["modes"]
        assert modes["full"]["rows"] == modes["waiting"]["rows"]
        rows = []
        for a, b in zip(modes["rules"]["rows"], modes["full"]["rows"], strict=True):
            ppm, model, alarm, flagged = b
            rule, shown = STATES.index(a[2]), STATES.index(alarm)
            assert a[0] == ppm and shown == max(rule, model) and flagged == (model < shown)
            rows.append([ppm, rule, model, shown])
        arrays[gas + "grid"] = np.asarray(rows, dtype=int)
    np.savez_compressed(CACHE, **arrays)


def ecdfs(src, gen):
    grid = np.union1d(src[0], gen[0])
    def evaluate(values, counts):
        assert counts.sum() == 30000
        cumulative = np.r_[0, np.cumsum(counts)] / counts.sum()
        return cumulative[np.searchsorted(values, grid, side="right")]
    a, b = evaluate(*src), evaluate(*gen)
    # Select the first maximal gap on the full union, before any plotting transform.
    i = np.argmax(np.abs(a-b))
    return grid, a, b, i


def distributions(data):
    # The second row exposes small differences hidden by coincident CDFs.
    fig, axes = plt.subplots(2,5,figsize=(516/72,153/72),sharex="col",
                             gridspec_kw={"height_ratios":[1.9,1]})
    fig.subplots_adjust(left=.07,right=.984,bottom=.215,top=.887,wspace=.16,hspace=.14)
    for j,(gas,ticks) in enumerate(zip(GASES,TICKS)):
        ax, gap = axes[:,j]
        grid, a, b, i = ecdfs(data[gas+"src"],data[gas+"gen"])
        transform = (lambda v: np.log10(1+np.asarray(v))) if gas=="co" else np.asarray
        x = transform(grid)
        stop = max(x[-1],transform(ticks[-1]))
        xx = np.r_[x,stop]
        for y,ls,color,title in [(a,"-","#165d9a","Source"),
                                 (b,(0,(3,1.65)),"#bd482c","Generated")]:
            ax.step(xx,100*np.r_[y,y[-1]],where="post",color=color,lw=1.15,ls=ls,label=title)
        ax.set_title(f"{GASES[gas]}    D = {abs(a[i]-b[i]):.3f}",fontsize=8.7,
                     color=INK,weight="bold",pad=5)
        ax.set(xlim=(-.045*stop,1.025*stop),ylim=(-2,102),yticks=[0,25,50,75,100])
        ax.tick_params(axis="x",length=0)
        diff=100*(a-b)
        yy=np.r_[diff,diff[-1]]
        gap.axhline(0,color="#718294",lw=.55)
        gap.fill_between(xx,0,yy,step="post",color="#cde9e1",lw=0)
        gap.step(xx,yy,where="post",lw=.9,color="#19735f")
        gap.plot(x[i],diff[i],"o",ms=4,mec="white",mew=.45,color="#733383",
                 label="Largest absolute gap",zorder=4)
        gap.set(ylim=(-32,32),yticks=[-30,0,30])
        gap.set_xticks(transform(ticks),[f"{v//1000}k" if v>=1000 else str(v) for v in ticks])
        for axis in ax,gap:
            axis.set_axisbelow(True)
            axis.grid(color="#d5dce3",lw=.36)
            axis.tick_params(axis="y",labelleft=(j==0),length=2 if j==0 else 0)
            axis.tick_params(colors=INK)
            for sp in axis.spines.values():
                sp.set_color("#6b7e91")
                sp.set_linewidth(.5)
    axes[0,0].set_ylabel("CDF (%)",labelpad=3,weight="bold",color=INK)
    axes[1,0].set_ylabel("Gap (pp)",labelpad=2,weight="bold",color=INK)
    fig.text(.07,.043,"Reference concentration (ppm)",weight="bold",va="center",color=INK)
    fig.legend([*axes[0,0].lines,axes[1,0].lines[-1]],["Source","Generated","Largest absolute gap"],
               ncol=3,frameon=False,bbox_to_anchor=(.994,.043),loc="center right",
               borderaxespad=0,columnspacing=2,handlelength=2.5,labelcolor=INK)
    save(fig,"fig4-distributions")


def ribbons(data):
    # A cell spans one injected value. Band widths count grid points.
    fig, ax = page(252,143)
    shades=["#d9e9f6","#f7d892","#a34335"]
    for x,name,fill in zip([42,104,181],["None","Warning","Critical"],shades):
        ax.add_patch(Rectangle((x,1),12,7,fc=fill,ec=INK,lw=.5))
        label(ax,x+16,4.5,name,align="left",color=INK)
    for n,(gas,title,step) in enumerate([("ch4","(a)  Methane",100),("co","(b)  Carbon monoxide",1)]):
        values = data[gas+"grid"]
        assert np.array_equal(values[:,0],np.arange(101)*step)
        top,left,width = 26+n*65,39,211/101
        label(ax,1,top-8,title,9,True,"left",INK)
        count = np.count_nonzero(values[:,1]!=values[:,2])
        direction = "Rule > MLP" if n==0 else "MLP > rule"
        assert np.all((values[:,1]-values[:,2])*(-1)**n>=0)
        label(ax,250,top-8,f"{direction} at {count} inputs",8,False,"right",INK)
        for j,name in enumerate(["Rule","MLP","Display"]):
            y = top+12*j
            label(ax,1,y+5,name,8,j==2,"left",INK)
            states=values[:,j+1]
            edges=np.r_[0,np.flatnonzero(np.diff(states))+1,len(states)]
            for lo,hi in zip(edges[:-1],edges[1:]):
                state=states[lo]
                ax.add_patch(Rectangle((left+width*lo,y),width*(hi-lo),10,
                                       fc=shades[state],ec=INK,lw=.55 if j==2 else .36))
                label(ax,left+width*(lo+hi)/2,y+5,str(hi-lo),8,True,
                      color="white" if state==2 else INK)
        for i in range(0,101,20):
            x=left+(i+.5)*width
            ax.plot([x,x],[top+34,top+36.5],color=INK,lw=.6)
            label(ax,x,top+42,f"{i*step:,}",align="right" if i==100 else "center",color=INK)
        label(ax,1,top+42,"ppm",align="left",color=INK)
    save(fig,"fig6-alarm-ribbons")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh", action="store_true", help="rebuild plot data from the project checkout")
    args = parser.parse_args()
    if args.refresh or not CACHE.exists():
        export(PAPER.parent)
    with np.load(CACHE, allow_pickle=False) as data:
        distributions(data)
        ribbons(data)
