"""Build the presentation deck from the saved result files.

research_v2/results/v2 (research runs), results/cluster_run (merged main), results/by_year.csv.
Every score in the deck is average precision (test_avg_precision), not Spark's areaUnderPR.
If results/cluster_run/tuning_best.csv exists, the model table includes tuned scores.
"""
import io, json, os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
V2, RUN = os.path.join(HERE, "..", "research_v2", "results", "v2"), os.path.join(RES, "cluster_run")
read = lambda d, n: pd.read_csv(os.path.join(d, n + ".csv"))
BLUE, RED, GREY = "#2166ac", "#b2182b", "#bdbdbd"
INK = RGBColor(0x14, 0x2A, 0x43)
plt.rcParams.update({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False})

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)


def text(slide, x, y, w, h, lines, size=20, bold=False, color=INK, bullet=False):
    tf = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h)).text_frame
    tf.word_wrap = True
    for i, line in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = ("•  " if bullet else "") + line
        p.font.size, p.font.bold, p.font.color.rgb = Pt(size), bold, color
        p.space_after = Pt(10)


def new(title, notes=""):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    text(s, 0.6, 0.35, 12.1, 1.0, [title], size=30, bold=True)
    if notes:
        s.notes_slide.notes_text_frame.text = notes
    return s


def table(slide, rows, x, y, widths, size=16):
    t = slide.shapes.add_table(len(rows), len(rows[0]), Inches(x), Inches(y), Inches(sum(widths)),
                               Inches(0.42 * len(rows))).table
    for j, w in enumerate(widths):
        t.columns[j].width = Inches(w)
    for i, row in enumerate(rows):
        for j, value in enumerate(row):
            cell = t.cell(i, j)
            cell.text = str(value)
            cell.text_frame.paragraphs[0].font.size = Pt(size)


def chart(slide, fig, x, y, w):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=200)
    plt.close(fig)
    buf.seek(0)
    slide.shapes.add_picture(buf, Inches(x), Inches(y), width=Inches(w))


features = read(V2, "feature_sets")
score = lambda name, group="all": features[(features.features == name) & (features.group == group)].iloc[0]
base, rule = score("base"), score("rule: spike persists")

# 1 title
s = prs.slides.add_slide(prs.slide_layouts[6])
text(s, 0.9, 2.2, 11.5, 1.8, ["Forecasting Conflict Escalation with ACLED"], size=40, bold=True)
text(s, 0.9, 4.1, 11.5, 1.2, ["DSAN 6000 Final Project", "Mohammad Yassin and Sazan Khalid"], size=22)

# 2 question
s = new("Can we see a spike in violence one month ahead?",
        "State the question and define a spike before showing any result.")
text(s, 0.7, 1.7, 11.8, 5, [
    "Unit: one admin1 region in one calendar month",
    "Spike: next month's violent events exceed the past 12 months' mean + 1 SD, and are at least 5",
    "Violent: battles, explosions/remote violence, violence against civilians",
    "Spikes are rare: about 6% of region-months in the test period",
    "Main research question: does the text of event notes help, especially in calm regions?"],
    size=22, bullet=True)

# 3 data
y = read(RES, "by_year")
s = new("2.78 million events, with coverage that grows over time",
        "Coverage jumps mean we compare each region with its own history.")
fig, (a, b) = plt.subplots(1, 2, figsize=(11.8, 4.3), layout="constrained")
a.bar(y.year, y.violent / 1000, color=RED, label="Violent")
a.bar(y.year, (y.events - y.violent) / 1000, bottom=y.violent / 1000, color=GREY, label="Other")
a.set_title("Events per year (thousands); 2025 through Sep 26")
a.legend(frameon=False)
b.plot(y.year, y.countries, color=BLUE, marker="o")
b.set_title("Countries and territories with records")
chart(s, fig, 0.7, 1.6, 11.9)
text(s, 0.7, 6.4, 12, 0.6, ["1997 to September 2025, 244 countries and territories"], size=18)

# 4 pipeline
run = json.load(open(os.path.join(V2, "features_run.json")))
s = new("The pipeline runs in Spark on EC2", "Walk left to right. Everything up to scoring is Spark.")
table(s, [["Step", "What it does"],
          ["Read", "Parquet on S3 through s3a with the instance role"],
          ["Aggregate", "Monthly counts per region; zero-fill missing months"],
          ["Window features", "Lags, 3- and 12-month statistics, rest-of-country violence"],
          ["Text", "Tokenize, count words, 20-topic LDA fitted on training-period notes only"],
          ["Neighbours", "Violence in the 5 nearest regions"],
          ["Models", "MLlib logistic regression, random forest, boosted trees"],
          ["Split by time", "Train to 2021, validate 2022, test Jan 2023 to Aug 2025"]],
      0.7, 1.7, [2.8, 9.1], size=18)
text(s, 0.7, 5.8, 12, 0.6, [f"Modelling table: {run['panel_rows']:,} region-months"], size=18)

# 5 model comparison
m = read(RUN, "model_metrics")
rows = [["Model (test 2023 to Aug 2025)", "PR-AUC", "ROC-AUC", "Precision", "Recall", "F1"]]
for r in m.itertuples():
    rows.append([r.model, f"{r.test_avg_precision:.3f}", f"{r.test_roc_auc:.3f}",
                 f"{r.precision:.2f}", f"{r.recall:.2f}", f"{r.f1:.2f}"])
tuned_path = os.path.join(RUN, "tuning_best.csv")
if os.path.exists(tuned_path):
    for r in pd.read_csv(tuned_path).itertuples():
        rows.append([r.model + " (tuned)", f"{r.test_avg_precision:.3f}", f"{r.test_roc_auc:.3f}",
                     f"{r.precision:.2f}", f"{r.recall:.2f}", f"{r.f1:.2f}"])
s = new("Learned models beat both rules and score close together",
        "PR-AUC here is average precision. Random ranking would score about 0.06.")
table(s, rows, 0.7, 1.7, [4.9, 1.4, 1.4, 1.4, 1.2, 1.0])
text(s, 0.7, 6.0, 12, 1.2, ["PR-AUC = average precision. A random ranking scores about 0.06.",
                            "Tuning: 72 candidates chosen on 2022; test PR-AUC moved by less than 0.005, "
                            "and class weights did not help on validation"], size=18)

# 6 calm and horizons (merged-main runs, average precision throughout)
cm = read(RUN, "calm_split_metrics")
cm = cm[(cm.definition.isin(["all", "no_spike_12m"]))]
def seg(model, segment):
    return cm[(cm.model == model) & (cm.segment == segment)].iloc[0]
RULE, GBT = "Baseline: spike persists", "Gradient-boosted trees"
segs = ["all", "calm", "violent"]
h = read(RUN, "horizons")
hg, hr = h[h.model == GBT], h[h.model == RULE]
s = new("Calm regions are the hard case; skill fades slowly with lead time",
        "Calm means no spike in the past 12 months. The rule cannot raise an alert there. "
        "All bars are average precision from results/cluster_run.")
fig, (a, b) = plt.subplots(1, 2, figsize=(11.8, 4.2), layout="constrained")
x = range(3)
a.bar([i - 0.2 for i in x], [seg(RULE, g).test_avg_precision for g in segs], 0.4, color=GREY, label="Spike persists")
a.bar([i + 0.2 for i in x], [seg(GBT, g).test_avg_precision for g in segs], 0.4, color=BLUE, label="Boosted trees")
a.set_xticks(list(x), ["All", "Calm", "Recent spike"])
a.set_title("Average precision by region history")
a.legend(frameon=False)
b.plot(hg.h, hg.test_avg_precision, marker="o", color=BLUE, label="Boosted trees")
b.plot(hr.h, hr.test_avg_precision, marker="o", color=GREY, label="Spike persists")
b.set_xticks(list(hg.h))
b.set_ylim(0, None)
b.set_xlabel("Months ahead")
b.set_title("Average precision by forecast horizon")
b.legend(frameon=False)
chart(s, fig, 0.7, 1.6, 11.9)
text(s, 0.7, 6.0, 12, 1.2, [f"Spike rate: {seg(GBT, 'calm').positive_rate:.1%} in calm region-months, "
                            f"{seg(GBT, 'violent').positive_rate:.1%} after a recent spike",
                            "Each script refits its models, so the same model differs by up to 0.006 between scripts"],
     size=18)

# 7 momentum vs process
sets = read(RUN, "feature_set_metrics")
sets = sets[(sets.definition == "all") & (sets.segment == "all") & (sets.model == "Gradient-boosted trees")
            ].set_index("feature_set").test_avg_precision
s = new("Violence history carries most of the signal",
        "The wider process set includes total activity and actor counts, which move with violence.")
fig, ax = plt.subplots(figsize=(11.5, 4.0), layout="constrained")
names = ["momentum", "both", "process", "process_narrow"]
labels = ["Violence history only", "Both", "Wider process set\n(adds activity and actor counts)",
          "Protests, riots,\nstrategic developments only"]
bars = ax.barh(labels[::-1], [sets[n] for n in names][::-1], color=BLUE)
ax.bar_label(bars, fmt="%.3f", padding=4)
ax.set_title("Boosted trees, test average precision")
chart(s, fig, 0.8, 1.7, 11.5)

# 8 text and neighbours
boot = read(V2, "bootstrap")
s = new("Text and neighbouring-region features did not improve the model",
        "This is our main negative result. In calm regions the interval includes zero.")
fig, ax = plt.subplots(figsize=(11.5, 4.3), layout="constrained")
short = {"base+text minus base": "Text", "base+neighbours minus base": "Neighbours",
         "base+text+neighbours minus base": "Text + neighbours"}
for k, (group, color) in enumerate([("all", BLUE), ("calm", RED), ("recent spike", GREY)]):
    d = boot[boot.group == group]
    ys = [i + (k - 1) * 0.22 for i in range(len(d))]
    ax.errorbar(d["diff"], ys, xerr=[d["diff"] - d.ci_low, d.ci_high - d["diff"]], fmt="o", color=color,
                capsize=4, label=group)
ax.set_yticks(range(3), [short[c] for c in boot[boot.group == "all"]["compare"]])
ax.invert_yaxis()
ax.axvline(0, color="black", lw=0.8)
ax.set_xlabel("Change in test PR-AUC against the base model (95% bootstrap interval over regions)")
ax.legend(frameon=False)
chart(s, fig, 0.8, 1.6, 11.5)
text(s, 0.7, 6.4, 12, 0.7, [f"Text only, with no counts: PR-AUC {score('text only').test_pr_auc:.3f} "
                            f"against {base.test_pr_auc:.3f} for the base model"], size=18)

# 9 backtests
back = read(V2, "backtests")
s = new("The model beat \"spike persists\" in every test year, 2015 to 2025",
        "Each year is trained on data up to two years earlier. 2025 covers January to August.")
fig, ax = plt.subplots(figsize=(11.5, 4.3), layout="constrained")
ax.plot(back.test_year, back.test_pr_auc, marker="o", color=BLUE, label="Boosted trees")
ax.plot(back.test_year, back.rule_pr_auc, marker="o", color=GREY, label="Spike persists")
ax.set_xticks(back.test_year)
ax.set_ylim(0, None)
ax.set_title("Rolling backtest, test PR-AUC")
ax.legend(frameon=False)
chart(s, fig, 0.8, 1.6, 11.5)

# 10 scaling
sc = [json.load(open(os.path.join(V2, f"scaling_{c}_r1.json"))) for c in (2, 4, 6)]
s = new("Three workers ran the pipeline 2.4 times faster than one",
        "One run per cluster size on m5.large workers, so treat timings as indicative.")
rows = [["Workers", "Text (s)", "Panel (s)", "Model fit (s)", "Total (s)", "Speed-up", "Efficiency"]]
for r in sc:
    speed = sc[0]["total_s"] / r["total_s"]
    rows.append([r["workers"], f"{r['text_s']:.0f}", f"{r['panel_s']:.0f}", f"{r['gbt_fit_s']:.0f}",
                 f"{r['total_s']:.0f}", f"{speed:.2f}x", f"{speed / r['workers']:.0%}"])
table(s, rows, 0.7, 1.8, [1.5, 1.7, 1.7, 2.0, 1.7, 1.6, 1.7], size=18)
text(s, 0.7, 4.1, 12, 2.8, [
    "Applying the text model to every note is the largest stage",
    "Spark's default PR curve interpolation overstated a yes/no baseline, so we report average precision",
    "TrainValidationSplit only splits at random, so tuning uses our own time-based loop"],
    size=20, bullet=True)

# 11 limitations
e = read(RUN, "errors_metrics").iloc[0]
s = new("What the model cannot do yet", "Be direct about false alarms.")
text(s, 0.7, 1.7, 11.8, 5, [
    f"About {1 - e.precision:.0%} of alerts are false alarms; it misses {1 - e.recall:.0%} of spikes",
    "In calm regions it finds fewer than 1 in 5 spikes",
    "Reporting coverage changes over time and differs by country",
    "The spike definition (1 SD, at least 5 events) is one choice among many",
    "Topics may partly encode place names; notes are written after the events"], size=22, bullet=True)

# 12 future work
s = new("Future work", "Close on what would change the answer.")
text(s, 0.7, 1.7, 11.8, 5, [
    "Predict a risk range (more than 5, 20 or 100 events) instead of yes or no",
    "Compare against regions with similar histories",
    "Move to district by week for earlier warnings",
    "Try richer text representations than 20 topics",
    "Benchmark a language model on the same region-month summaries"], size=22, bullet=True)

out = os.path.join(HERE, "ACLED_slides.pptx")
prs.save(out)
print("saved", out, len(prs.slides), "slides")
