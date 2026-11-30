"""Build the two 1-page PDF progress reports from the cluster outputs in results/."""
import io, json, os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import SimpleDocTemplate, Paragraph, Table, Image, Spacer

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
R, R1, OUT = (os.path.join(ROOT, d) for d in ["results", "results_run1", "reports"])
os.makedirs(OUT, exist_ok=True)
csv = lambda n: pd.read_csv(f"{R}/{n}.csv")
js = lambda n, d=R: json.load(open(f"{d}/{n}.json"))

BODY = ParagraphStyle("b", fontName="Helvetica", fontSize=9, leading=11.2, spaceAfter=3)
H1 = ParagraphStyle("h1", parent=BODY, fontName="Helvetica-Bold", fontSize=14, leading=17)
H2 = ParagraphStyle("h2", parent=BODY, fontName="Helvetica-Bold", fontSize=10.5, leading=13, spaceBefore=4)
P = lambda t: Paragraph(t, BODY)
H = lambda t: Paragraph(t, H2)
B = lambda items: [Paragraph(i, ParagraphStyle("li", parent=BODY, leftIndent=11, bulletIndent=2, spaceAfter=1),
                             bulletText="•") for i in items]


def table(rows, widths, bold_row=None):
    style = [("FONT", (0, 0), (-1, -1), "Helvetica", 8), ("FONT", (0, 0), (-1, 0), "Helvetica-Bold", 8),
             ("LINEBELOW", (0, 0), (-1, 0), 0.8, colors.black),
             ("LINEBELOW", (0, -1), (-1, -1), 0.4, colors.grey),
             ("ALIGN", (1, 0), (-1, -1), "RIGHT"),
             ("TOPPADDING", (0, 0), (-1, -1), 1), ("BOTTOMPADDING", (0, 0), (-1, -1), 1.5)]
    if bold_row:
        style.append(("FONT", (0, bold_row), (-1, bold_row), "Helvetica-Bold", 8))
    return Table(rows, colWidths=widths, style=style)


def figure(fig, width, height):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=220)
    plt.close(fig)
    buf.seek(0)
    return Image(buf, width=width, height=height)


def build(name, title, story):
    doc = SimpleDocTemplate(f"{OUT}/{name}", pagesize=letter, leftMargin=44, rightMargin=44,
                            topMargin=32, bottomMargin=28, title=title,
                            author="Mohammad Yassin, Sazan Khalid")
    head = [Paragraph(title, H1),
            P("DSAN 6000 Final Project · Mohammad Yassin and Sazan Khalid · November 29, 2026")]
    doc.build(head + story)
    print(name, "pages:", doc.page)


plt.rcParams.update({"font.size": 7, "axes.spines.top": False, "axes.spines.right": False})
o = js("eda_overview")

# exact region-month 99th percentile, from the independent pandas check
import ast, re
log = open(f"{ROOT}/logs/verify.log").read()
q99 = ast.literal_eval(re.search(r"region-months \d+ (\{.*\})", log).group(1))[0.99]

# ---------------- EDA report ----------------
y = csv("by_year")
fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.1), layout="constrained")
a.bar(y.year, y.violent / 1000, color="#b2182b", label="Violent")
a.bar(y.year, (y.events - y.violent) / 1000, bottom=y.violent / 1000, color="#bdbdbd", label="Other")
a.set_title("Events per year, thousands (2025 through Sep 26)")
a.legend(frameon=False)
b.plot(y.year, y.countries, color="#2166ac", marker="o", ms=2.5)
b.set_title("Countries/territories with any record")

et = csv("by_event_type")
rows = [["Event type", "Events", "Share", "Fatalities"]] + [
    [r.event_type, f"{r.events:,}", f"{r.events / o['rows']:.1%}", f"{r.fatalities:,}"] for r in et.itertuples()]
tc = csv("top_countries").head(6)
rows2 = [["Country (top 6)", "Violent events"]] + [[r.country.replace("Democratic Republic of Congo", "DR Congo"),
                                                    f"{r.violent:,}"] for r in tc.itertuples()]
side = Table([[table(rows, [128, 52, 36, 52]), table(rows2, [110, 66])]], colWidths=[290, 200],
             style=[("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 0)])
miss = csv("missing_share").iloc[0]
q = o["violent_per_region_month_quantiles"]
bal = csv("class_balance").set_index("split")

build("EDA_Progress_Report.pdf", "Progress Report (EDA): Forecasting Conflict Escalation with ACLED", [
    P("<b>Track:</b> scientific finding. <b>Question:</b> can recent event history predict a spike in violent "
      "events in a sub-national region over the next month? We ran this EDA in PySpark on a standalone cluster "
      "(2 worker instances) over the full table. This report was due November 22 and is being submitted late."),
    H("Data at a glance (s3://dsan6000-data/acled-events/, Parquet partitioned by year)"),
    P(f"<b>{o['rows']:,}</b> events (all IDs unique), {o['first_date']} to {o['last_date']}, "
      f"{o['countries']} countries/territories, {o['admin1_regions']:,} country-admin1 regions. "
      f"{o['violent_events']:,} events ({o['violent_events'] / o['rows']:.1%}) are violent (battles, "
      f"explosions/remote violence, violence against civilians), with {o['fatalities']:,} reported fatalities "
      f"across all events. Notes average {o['avg_note_chars']:.0f} characters."),
    figure(fig, 520, 151), side,
    H("What we learned"),
    *B([f"<b>Coverage changes over time.</b> Records come from {y.countries.iloc[0]} countries in 1997 and "
        f"{int(y.countries.max())} at the peak, with jumps in 2010, 2018 and 2020. Raw growth in event counts is partly "
        "new coverage, so we compare each region with its own history instead of using global totals.",
        f"<b>Heavy tails.</b> {o['share_zero_fatality']:.1%} of events report no fatalities; the 99th percentile "
        f"is {o['fatality_quantiles']['0.99']:.0f} and the maximum {o['max_fatalities']:,}. Among region-months "
        f"with any event, the median has {q['0.5']:.0f} violent events, the 90th percentile {q['0.9']:.0f} and the "
        f"99th {q99:.0f}. We log-transform counts.",
        f"<b>Data quality.</b> actor2 is missing in {miss.actor2:.1%} of rows and admin2 in {miss.admin2:.1%}; "
        "date, country, event type, fatalities and notes have none; admin1 is missing in "
        f"8 rows, relabelled “(national)”. {o['share_exact_day']:.1%} of events are dated to the exact day. "
        "September 2025 is partial and is excluded from modelling.",
        f"<b>Spikes are rare.</b> With a spike defined as next month's violent events above the trailing 12-month "
        f"mean + 1 SD and at least 5 events, the positive rate among modelled region-months (violence in the past year) is {bal.loc['train', 'spike_rate']:.1%} (training "
        f"period) and {bal.loc['test', 'spike_rate']:.1%} (2023–Aug 2025). We will judge models on PR-AUC, "
        "precision and recall, not accuracy."]),
    H("Size, and next steps"),
    P(f"The table is about 0.44 GB as Parquet ({o['cached_mem_bytes'] / 1e9:.2f} GB for our 16 selected and "
      "derived columns cached in Spark). That is smaller than our proposal implied and could fit on a large laptop. "
      "All code is written in Spark so it scales with more data or text features. Next: region-month features, "
      "time-based splits and MLlib models (see the Spark report)."),
    P("<b>Question for staff:</b> is this size acceptable if we add Spark NLP features from the notes field, "
      "or would you prefer that we scale the analysis another way?"),
])

# ---------------- Spark report ----------------
m = csv("model_metrics")
run, run0 = js("model_run"), js("model_run", R1)
s2, s4 = js("scaling_2"), js("scaling_4")
status = js("master_status")
apps = [a["duration"] / 1000 for a in status["completedapps"] if a["name"] == "acled-model"]
best = m.iloc[m.val_pr_auc.idxmax()]
best_row = int(m.val_pr_auc.idxmax()) + 1
base = m.iloc[0].copy()
# Spark joins PR points with straight lines, which inflates the area for a yes/no score.
# Report average precision (step function) for that baseline instead.
prev = csv("class_balance").set_index("split").loc["test", "spike_rate"]
base.test_pr_auc = base.precision * base.recall + prev * (1 - base.recall)
m.loc[0, "test_pr_auc"] = base.test_pr_auc
rule2 = m.iloc[1]
rows = [["Model (test: Jan 2023 – Aug 2025)", "PR-AUC", "ROC-AUC", "Precision", "Recall", "F1", "Fit (s)"]]
for r in m.itertuples():
    rows.append([r.model, f"{r.test_pr_auc:.3f}", f"{r.test_roc_auc:.3f}", f"{r.precision:.3f}",
                 f"{r.recall:.3f}", f"{r.f1:.3f}", "-" if r.fit_seconds == 0 else f"{r.fit_seconds:.1f}"])
tasks = lambda d: " / ".join(f"{e['tasks']:,}" for e in d["executors"])
fit_sum = lambda d: pd.read_csv(f"{d}/model_metrics.csv").fit_seconds.sum()

imp = js("importance_gradient-boosted")[:8]
labels = {"log_mean12": "12-month mean violent", "log_mean3": "3-month mean violent",
          "log_violent": "Violent this month", "ratio": "This month / 12-month mean",
          "log_sd12": "12-month SD", "log_lag1": "Violent last month", "log_strategic": "Strategic developments",
          "is_spike_now": "Spike this month", "moy": "Month of year"}
fig, ax = plt.subplots(figsize=(3.4, 1.65), layout="constrained")
ax.barh([labels.get(k, k) for k, _ in imp][::-1], [v for _, v in imp][::-1], color="#2166ac")
fig.suptitle("Boosted trees: feature importance", fontsize=7)
spark_side = Table([[figure(fig, 245, 119), [
    table([["Read + shuffle aggregation", "Median (s)"],
           ["2 executor cores (1 worker)", f"{s2['median_s']:.2f}"],
           ["4 executor cores (2 workers)", f"{s4['median_s']:.2f}"],
           ["Speed-up", f"{s2['median_s'] / s4['median_s']:.2f}x"]], [140, 60]),
    Spacer(1, 3),
    P("Three timed runs each, after one warm-up run (excluded).")]]], colWidths=[260, 240],
    style=[("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("LEFTPADDING", (0, 0), (-1, -1), 0)])

build("Spark_Progress_Report.pdf", "Progress Report (Spark Cluster Usage): ACLED Escalation Forecasting", [
    H("Cluster and pipeline"),
    P("Spark 4.3.0 standalone cluster on EC2 (AWS lab account): master and driver on our t2.large instance, "
      "plus <b>2 t2.large worker instances</b> (2 cores and 5 GB executor memory each) reading Parquet from S3 "
      "through s3a with the instance role. Workers are launched by script and install Spark at boot."),
    *B([f"<b>Aggregate:</b> {o['rows']:,} events to monthly counts per country-admin1 (event types, fatalities, "
        "distinct actors, civilian targeting).",
        "<b>Panel:</b> zero-fill every region-month from the start of its country's coverage; window functions "
        "build lags, 3- and 12-month statistics and the country's activity outside the region.",
        f"<b>Label and split:</b> spike next month (&gt; mean + 1 SD of the last 12 months and ≥ 5 events), "
        f"for regions with violence in the past year: {run['panel_rows']:,} rows, {run['features']} features. "
        "Train on target months through 2021, validate on 2022 (threshold chosen there), test on 2023 onward.",
        "<b>Models:</b> two rule baselines, then MLlib logistic regression, random forest (100 trees, depth 8) "
        "and gradient-boosted trees (50 iterations, depth 4). No hyperparameter tuning yet."]),
    H("Early results"),
    table(rows, [168, 48, 50, 50, 44, 40, 40], bold_row=best_row),
    P(f"{best.model} (best on validation, bold) reaches test PR-AUC {best.test_pr_auc:.3f}, against "
      f"{rule2.test_pr_auc:.3f} for the better rule baseline and about 0.06 for random ranking. The F1 gain over "
      f"“spike persists” is small ({base.f1:.3f} to {best.f1:.3f}), and at the chosen threshold roughly "
      f"{1 - best.precision:.0%} of alerts are false alarms. Tree models are close to each other."),
    spark_side,
    H("Wrestling with Spark"),
    *B(["<b>Metric correction.</b> Spark’s area under the PR curve interpolates linearly and gave the yes/no "
        "“spike persists” rule 0.270; its average precision is 0.172, which the table reports.",
        f"<b>Uneven executors.</b> In our first model run the two executors completed {tasks(run0)} tasks. We "
        "suspected data-locality waiting on cached partitions and set spark.locality.wait=0s. The rerun split "
        f"tasks {tasks(run)}; application time went from {max(apps):.0f} s to {min(apps):.0f} s and summed model "
        f"fit time from {fit_sum(R1):.0f} s to {fit_sum(R):.0f} s (one run each, so timing is indicative). "
        "Metrics moved only slightly between runs; the table shows the rerun.",
        f"<b>Small data.</b> The raw table (about 0.44 GB Parquet, {o['input_partitions']} read partitions) and the "
        "modelling panel are modest for a cluster. The pipeline has no pandas step before the final summaries, "
        "so a larger input can be dropped in."]),
    H("Next steps and questions"),
    P("Next: tune the tree models with time-ordered validation, track runs in MLflow, test Spark NLP features "
      "from notes, check errors by region, and try other spike thresholds. <b>Questions:</b> (1) Is mean + 1 SD "
      "with a 5-event floor a reasonable definition of escalation? (2) Is the current data scale acceptable?"),
])
