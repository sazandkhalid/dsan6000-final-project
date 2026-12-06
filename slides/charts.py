import csv, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
R="/home/claude/repo"; T,G,E,INK,MUT="#1F7A8C","#9AA5B1","#D1495B","#16212F","#6B7A8F"
plt.rcParams.update({"font.family":["Carlito","DejaVu Sans"],"font.size":12,"axes.spines.top":False,"axes.spines.right":False,
 "axes.edgecolor":"#C9D1D9","axes.labelcolor":MUT,"xtick.color":MUT,"ytick.color":MUT,"axes.titlesize":14,"axes.titleweight":"bold","axes.titlecolor":INK,"axes.grid":True,"axes.axisbelow":True,"grid.color":"#E3E8ED","legend.frameon":False})
rd=lambda p:list(csv.DictReader(open(f"{R}/{p}",newline="")))
def save(fig,n): fig.savefig(f"{n}.png",dpi=200); plt.close(fig)
by=rd("results/by_year.csv"); yr=[int(r["year"]) for r in by]
f,a=plt.subplots(figsize=(6.6,4.6),layout="constrained"); v=[int(r["violent"])/1000 for r in by]; o=[(int(r["events"])-int(r["violent"]))/1000 for r in by]
a.bar(yr,v,color=E,label="Violent"); a.bar(yr,o,bottom=v,color=G,label="Other"); a.set_title("Events per year (thousands), 2025 through Sep 26"); a.legend(loc="upper left"); a.grid(axis="x",visible=False); save(f,"c1")
f,a=plt.subplots(figsize=(5.3,4.6),layout="constrained"); a.plot(yr,[int(r["countries"]) for r in by],color=T,marker="o",lw=3,ms=5); a.set_title("Countries and territories with records"); a.grid(axis="x",visible=False); save(f,"c2")
f,a=plt.subplots(figsize=(6.1,4.4),layout="constrained"); x=range(3); L=["All","Calm","Recent spike"]; r_=[.1721,.0142,.2607]; g_=[.3536,.1551,.3842]
b1=a.bar([i-.2 for i in x],r_,.4,color=G,label="Spike persists"); b2=a.bar([i+.2 for i in x],g_,.4,color=T,label="Boosted trees")
a.bar_label(b1,fmt="%.2f",padding=3); a.bar_label(b2,fmt="%.2f",padding=3); a.set_xticks(list(x),L); a.set_ylim(0,.45); a.set_title("Average precision by region history"); a.legend(loc="upper left"); a.grid(axis="x",visible=False); save(f,"c3")
f,a=plt.subplots(figsize=(5.8,4.4),layout="constrained"); h=[1,3,6]
for vals,c,l in [([.353,.289,.271],T,"Boosted trees"),([.172,.137,.131],G,"Spike persists")]:
    a.plot(h,vals,color=c,marker="o",lw=3,ms=7,label=l)
    for i,y in zip(h,vals): a.annotate(f"{y:.2f}",(i,y),textcoords="offset points",xytext=(0,9),ha="center",color=INK)
a.set_xticks(h); a.set_ylim(0,.45); a.set_xlabel("Months ahead"); a.set_title("Average precision by forecast horizon"); a.legend(loc="upper right"); a.grid(axis="x",visible=False); save(f,"c4")
f,a=plt.subplots(figsize=(12.1,4.7),layout="constrained"); n=["Protests, riots, strategic\ndevelopments only","Wider process set\n(adds activity and actor counts)","Both","Violence history only"]; vv=[.180,.278,.352,.351]
bb=a.barh(n,vv,color=T,height=.6); a.bar_label(bb,fmt="%.3f",padding=5); a.set_xlim(0,.42); a.set_title("Boosted trees, test average precision"); a.grid(axis="y",visible=False); save(f,"c5")
bk=rd("research_v2/results/v2/backtests.csv"); ys=[int(r["test_year"]) for r in bk]
f,a=plt.subplots(figsize=(12.1,4.7),layout="constrained")
a.plot(ys,[float(r["test_pr_auc"]) for r in bk],color=T,marker="o",lw=3,ms=7,label="Boosted trees"); a.plot(ys,[float(r["rule_pr_auc"]) for r in bk],color=G,marker="o",lw=3,ms=7,label="Spike persists")
a.set_xticks(ys); a.set_ylim(0,.45); a.set_title("Rolling backtest, test average precision"); a.legend(loc="lower right"); a.grid(axis="x",visible=False); save(f,"c6")
