"""Parallel rule and model branches with a read-only explanation path."""
from print_style import page, card, label, arrow, wire, save, BLUE, MINT, CORAL, SAND, LILAC, INK


def draw():
    fig, ax = page(516, 104)
    label(ax,1,5,"(a)   Live alarm path",9,True,"left",INK)
    card(ax,1,14,92,34,"Validate packet","Node and time\n6 s freshness limit",BLUE)
    for y,title,scheme in [(1,"Channel rules",SAND),(30,"Eligible models",LILAC)]:
        card(ax,108,y,103,22,title,"Measured inputs" if y==1 else "Complete features",scheme)
        wire(ax,(93,31),(100,31),(100,y+11))
        arrow(ax,(100,y+11),(108,y+11))
        wire(ax,(211,y+11),(219,y+11),(219,31))
    arrow(ax,(219,31),(227,31))
    card(ax,227,14,92,34,"Reconcile","Highest priority\nDisagreement flag",CORAL)
    card(ax,334,14,81,34,"Snapshot","Readings, alerts\nand timestamp",BLUE)
    card(ax,430,14,85,34,"Operator view","Touchscreen and\nindustrial matrix",MINT)
    arrow(ax,(319,31),(334,31))
    arrow(ax,(415,31),(430,31))
    label(ax,1,61,"(b)   Asynchronous explanation",9,True,"left",INK)
    arrow(ax,(374.5,48),(374.5,69),True)
    label(ax,381,59,"Read-only copy",align="left",color=INK)
    card(ax,334,69,181,34,"Retrieve context","MiniLM and FAISS, top two passages\nOptional segment history",BLUE)
    card(ax,227,69,92,34,"Build prompt","Prioritize alarms\n1,024 tokens total",SAND)
    card(ax,108,69,103,34,"Local inference","Qwen2.5-7B Q4\nUp to 256 tokens",LILAC)
    card(ax,1,69,92,34,"Assistant panel","Text linked to the\nsample timestamp",MINT)
    for x in (334,227,108):
        arrow(ax,(x,86),(x-15 if x!=227 else 211,86))
    save(fig,"fig3-software")


if __name__ == "__main__":
    draw()
