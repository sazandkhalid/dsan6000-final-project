"""Builds the report figures from the CSVs in the repository (average precision everywhere)."""
import csv, sys, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
R = sys.argv[1] if len(sys.argv) > 1 else "/home/claude/repo"
T, G, E, N, INK, MUT = "#1F7A8C", "#9AA5B1", "#D1495B", "#30638E", "#16212F", "#6B7A8F"
plt.rcParams.update({"font.family": ["Carlito", "DejaVu Sans"], "font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
  "axes.edgecolor": "#C9D1D9", "axes.labelcolor": MUT, "xtick.color": MUT, "ytick.color": MUT, "axes.titleweight": "bold",
  "axes.titlecolor": INK, "axes.grid": True, "axes.axisbelow": True, "grid.color": "#E3E8ED", "legend.frameon": False})
rd = lambda p: list(csv.DictReader(open(f"{R}/{p}", newline="")))
def save(f, n): f.savefig(f"figures/{n}.png", dpi=200, bbox_inches="tight"); plt.close(f)

by = rd("results/by_year.csv"); yr = [int(r["year"]) for r in by]
f, (a, b) = plt.subplots(1, 2, figsize=(9, 3.4), layout="constrained")
v = [int(r["violent"]) / 1000 for r in by]; o = [(int(r["events"]) - int(r["violent"])) / 1000 for r in by]
a.bar(yr, v, color=E, label="Violent"); a.bar(yr, o, bottom=v, color=G, label="Other"); a.set_title("Events per year (thousands)"); a.legend(loc="upper left"); a.grid(axis="x", visible=False)
b.plot(yr, [int(r["countries"]) for r in by], color=T, marker="o", lw=2.5, ms=4); b.set_title("Countries and territories with records"); b.grid(axis="x", visible=False)
save(f, "coverage")

f, a = plt.subplots(figsize=(6.2, 3.6), layout="constrained"); x = range(3); L = ["All", "Calm", "Recent spike"]
r_, g_ = [.1721, .0142, .2607], [.3536, .1551, .3842]
b1 = a.bar([i - .2 for i in x], r_, .4, color=G, label="Spike persists"); b2 = a.bar([i + .2 for i in x], g_, .4, color=T, label="Boosted trees")
a.bar_label(b1, fmt="%.2f", padding=2); a.bar_label(b2, fmt="%.2f", padding=2); a.set_xticks(list(x), L); a.set_ylim(0, .45); a.set_ylabel("Average precision"); a.legend(loc="upper left"); a.grid(axis="x", visible=False)
save(f, "history")

f, a = plt.subplots(figsize=(5.6, 3.4), layout="constrained"); h = [1, 3, 6]
for vals, c, l in [([.353, .289, .271], T, "Boosted trees"), ([.172, .137, .131], G, "Spike persists")]:
    a.plot(h, vals, color=c, marker="o", lw=2.5, ms=6, label=l)
    for i, y in zip(h, vals): a.annotate(f"{y:.2f}", (i, y), textcoords="offset points", xytext=(0, 8), ha="center", color=INK)
a.set_xticks(h); a.set_ylim(0, .45); a.set_xlabel("Months ahead"); a.set_ylabel("Average precision"); a.legend(loc="upper right"); a.grid(axis="x", visible=False)
save(f, "horizons")

f, a = plt.subplots(figsize=(6.4, 3.0), layout="constrained")
n = ["Protests, riots, strategic\ndevelopments only", "Wider process set", "Violence history and process", "Violence history only"]; vv = [.180, .278, .352, .351]
bb = a.barh(n, vv, color=T, height=.6); a.bar_label(bb, fmt="%.3f", padding=4); a.set_xlim(0, .42); a.set_xlabel("Test average precision (boosted trees)"); a.grid(axis="y", visible=False)
save(f, "features")

bt = rd("research_v2/results/v2/bootstrap.csv"); labs = {"base+text minus base": "Text", "base+neighbours minus base": "Neighbours", "base+text+neighbours minus base": "Text + neighbours"}
cols = {"all": N, "calm": E, "recent spike": G}
f, a = plt.subplots(figsize=(6.6, 3.8), layout="constrained")
for i, k in enumerate(labs):
    for j, g in enumerate(cols):
        r = next(x for x in bt if x["compare"] == k and x["group"] == g); y = -(i * 4 + j)
        a.plot([float(r["ci_low"]), float(r["ci_high"])], [y, y], color=cols[g], lw=2.5, label=g if i == 0 else None)
        a.plot(float(r["diff"]), y, "o", color=cols[g], ms=6)
a.axvline(0, color=INK, lw=1.2); a.set_yticks([-(i * 4 + 1) for i in range(3)], list(labs.values())); a.set_xlabel("Change in test average precision against the base model (95% bootstrap interval)")
a.legend(loc="lower left"); a.grid(axis="y", visible=False)
save(f, "bootstrap")

bk = rd("research_v2/results/v2/backtests.csv"); ys = [int(r["test_year"]) for r in bk]
f, a = plt.subplots(figsize=(7.2, 3.4), layout="constrained")
a.plot(ys, [float(r["test_pr_auc"]) for r in bk], color=T, marker="o", lw=2.5, ms=6, label="Boosted trees"); a.plot(ys, [float(r["rule_pr_auc"]) for r in bk], color=G, marker="o", lw=2.5, ms=6, label="Spike persists")
a.set_xticks(ys); a.set_ylim(0, .45); a.set_ylabel("Average precision"); a.legend(loc="lower right"); a.grid(axis="x", visible=False)
save(f, "backtests")

f, a = plt.subplots(figsize=(6.0, 3.2), layout="constrained"); w = ["1", "2", "3"]; text = [508, 298, 189]; panel = [38, 28, 22]; fit = [106, 78, 61]
a.bar(w, text, color=E, label="Text topics"); a.bar(w, panel, bottom=text, color=G, label="Panel and features"); a.bar(w, fit, bottom=[t + p for t, p in zip(text, panel)], color=T, label="Model fit")
for i, t in enumerate([653, 404, 272]): a.annotate(f"{t} s", (i, t), textcoords="offset points", xytext=(0, 4), ha="center", color=INK)
a.set_xlabel("Workers (2 cores each)"); a.set_ylabel("Seconds"); a.legend(loc="upper right"); a.grid(axis="x", visible=False)
save(f, "scaling")
