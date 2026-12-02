"""Error analysis of the GBT alerts on the test period, by region, country and month (issue #18).

    python error_analysis.py            # full model (same GBT settings as model.py)
    python error_analysis.py --quick    # fewer trees, for a local test run

Fits the GBT as in model.py, takes the decision threshold that evaluate() picks on
validation, labels every test row TP / FP / FN / TN and writes to OUT (common.py):

    errors_by_region.csv    one row per (country, admin1), worst regions first, with the
                            average event latitude/longitude for mapping
    errors_by_country.csv   same counts per country
    errors_by_month.csv     same counts per target month
    errors_by_history.csv   calm vs already violent regions (see below)
    errors_metrics.csv      the evaluate() row for this fit (threshold, PR-AUC, ...)
    errors_map.png          false alarms and missed spikes per region (needs matplotlib)

"Calm" = the region had no spike month in the 12 months up to and including the feature
month t (sum of is_spike_now over t-11..t is 0). "Violent" = at least one spike month.
"""
import argparse, time
import pandas as pd
from pyspark.sql import functions as F, Window
from pyspark.ml import Pipeline
from pyspark.ml.feature import VectorAssembler, StandardScaler
from pyspark.ml.classification import GBTClassifier
from pyspark.ml.functions import vector_to_array
from common import get_spark, load_events, OUT
from panel import build_panel, FEATURES
from evaluation import evaluate, prf

KEYS = ["country", "admin1", "month", "target_month", "label", "spikes12", "violent"]
RED, BLUE = "#b2182b", "#2166ac"      # same two colours as the report figures


def add_spike_history(panel):
    """Spike months in t-11..t. Runs on the zero-filled panel, before the row filter."""
    w12 = Window.partitionBy("country", "admin1").orderBy("month").rowsBetween(-11, 0)
    return panel.withColumn("spikes12", F.coalesce(F.sum("is_spike_now").over(w12), F.lit(0.0)))


def count_errors(df, by):
    """TP/FP/FN/TN counts per group, split by calm / violent history, as a pandas table."""
    n = lambda cond: F.sum(cond.cast("int"))
    is_ = lambda o: F.col("outcome") == o
    calm = F.col("calm")
    t = df.groupBy(*by).agg(
        F.count("*").alias("rows"), n(F.col("label") == 1).alias("spikes"),
        n(F.col("alert")).alias("alerts"),
        n(is_("TP")).alias("hits"), n(is_("FP")).alias("false_alarms"),
        n(is_("FN")).alias("missed_spikes"), n(is_("TN")).alias("true_negatives"),
        n(is_("FP") & calm).alias("false_alarms_calm"),
        n(is_("FP") & ~calm).alias("false_alarms_violent"),
        n(is_("FN") & calm).alias("missed_spikes_calm"),
        n(is_("FN") & ~calm).alias("missed_spikes_violent"),
        n(calm).alias("calm_rows"), F.avg("score").alias("mean_score")).toPandas()
    return add_rates(t)


def add_rates(t):
    """precision/recall are blank (NaN) where there were no alerts / no spikes."""
    t["errors"] = t.false_alarms + t.missed_spikes
    t["precision"] = (t.hits / t.alerts.where(t.alerts > 0)).round(4)
    t["recall"] = (t.hits / t.spikes.where(t.spikes > 0)).round(4)
    t["false_alarm_share"] = (t.false_alarms / t.alerts.where(t.alerts > 0)).round(4)
    t["mean_score"] = t.mean_score.round(4)
    return t


def plot_map(region, path):
    """Two panels on the same axes: false alarms and missed spikes per region."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed: skipping", path)
        return
    r = region.dropna(subset=["latitude", "longitude"])
    if r.empty:
        print("no coordinates: skipping", path)
        return
    biggest = max(r.false_alarms.max(), r.missed_spikes.max(), 1)
    size = lambda n: 12 + 260 * n / biggest          # same size scale in both panels
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharex=True, sharey=True)
    for ax, col, colour, title in [(axes[0], "false_alarms", RED, "False alarms"),
                                   (axes[1], "missed_spikes", BLUE, "Missed spikes")]:
        none, some = r[r[col] == 0], r[r[col] > 0].sort_values(col, ascending=False)
        ax.scatter(none.longitude, none.latitude, s=5, color="#bdbdbd", linewidths=0)
        ax.scatter(some.longitude, some.latitude, s=size(some[col]), color=colour, alpha=0.6,
                   edgecolors="white", linewidths=0.6)
        for _, row in some.head(3).iterrows():       # name only the three worst
            ax.annotate(f"{row.admin1}, {row.country} ({int(row[col])})",
                        (row.longitude, row.latitude), xytext=(5, 5),
                        textcoords="offset points", fontsize=7, color="#333333")
        ax.set_title(f"{title} per region (test period): {int(r[col].sum()):,} in total",
                     fontsize=10, loc="left")
        ax.set_xlabel("Longitude")
        ax.grid(color="#e5e5e5", linewidth=0.5)
        ax.set_axisbelow(True)
        for s in ["top", "right"]:
            ax.spines[s].set_visible(False)
        steps = sorted({1, max(1, int(biggest) // 2), int(biggest)})
        ax.legend(handles=[ax.scatter([], [], s=size(k), color=colour, alpha=0.6,
                                      edgecolors="white", linewidths=0.6, label=str(k))
                           for k in steps] +
                          [ax.scatter([], [], s=5, color="#bdbdbd", label="0")],
                  title="Errors in the region", fontsize=7, title_fontsize=7,
                  loc="upper left", bbox_to_anchor=(0, -0.14), ncol=4, frameon=False,
                  columnspacing=2.5, handletextpad=1.2)
    axes[0].set_ylabel("Latitude")
    fig.suptitle("Dot = region at its average event location, area = number of errors",
                 fontsize=9, x=0.01, ha="left", color="#555555")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print("wrote", path)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--quick", action="store_true", help="10 trees instead of 50 (testing)")
    args = ap.parse_args()

    spark = get_spark("acled-error-analysis")
    panel = build_panel(spark, extra=add_spike_history).repartition(8).cache()
    parts = {s: panel.filter(F.col("split") == s) for s in ["train", "val", "test"]}

    # same pipeline and GBT settings as model.py
    asm = VectorAssembler(inputCols=FEATURES, outputCol="raw_features")
    scale = StandardScaler(inputCol="raw_features", outputCol="features", withMean=True)
    gbt = GBTClassifier(maxIter=10 if args.quick else 50, maxDepth=4, stepSize=0.1, seed=6000)
    t = time.time()
    m = Pipeline(stages=[asm, scale, gbt]).fit(parts["train"])
    fit_s = round(time.time() - t, 1)
    score = lambda d: m.transform(d).select(
        *KEYS, vector_to_array("probability")[1].alias("score")).cache()
    val, test = score(parts["val"]), score(parts["test"])

    # threshold: the one evaluate() chooses on validation (best validation F1)
    res = evaluate("Gradient-boosted trees", val.select("label", "score"),
                   test.select("label", "score"), fit_s)
    thr = res["threshold"]
    alert, spike = F.col("score") >= thr, F.col("label") == 1
    rows = (test.withColumn("alert", alert)
            .withColumn("outcome", F.when(alert & spike, "TP").when(alert, "FP")
                        .when(spike, "FN").otherwise("TN"))
            .withColumn("calm", F.col("spikes12") == 0).cache())

    # average event location per region, from the raw events (all event types, all years)
    ev = load_events(spark)
    if {"latitude", "longitude"} <= set(ev.columns):
        geo = ev.groupBy("country", "admin1").agg(
            F.round(F.avg(F.col("latitude").cast("double")), 4).alias("latitude"),
            F.round(F.avg(F.col("longitude").cast("double")), 4).alias("longitude")).toPandas()
    else:
        print("no latitude/longitude columns in the events: region table has no coordinates")
        geo = pd.DataFrame(columns=["country", "admin1", "latitude", "longitude"])

    worst_first = ["errors", "false_alarms", "missed_spikes"]
    region = count_errors(rows, ["country", "admin1"]).merge(geo, on=["country", "admin1"], how="left")
    region = region.sort_values(worst_first + ["country", "admin1"],
                                ascending=[False] * 3 + [True] * 2)
    country = count_errors(rows, ["country"])
    country.insert(1, "regions", country.country.map(region.groupby("country").size()))
    country = country.sort_values(worst_first + ["country"], ascending=[False] * 3 + [True])
    month = count_errors(rows.withColumn("target_month", F.col("target_month").cast("string")),
                         ["target_month"]).sort_values("target_month")
    history = count_errors(rows.withColumn(
        "history", F.when(F.col("calm"), "calm (no spike in past 12 months)")
        .otherwise("violent (spike in past 12 months)")), ["history"]).sort_values("history")
    history = history.drop(columns=[c for c in history if c.endswith(("_calm", "_violent"))]
                           + ["calm_rows"])

    # the row labels must add up to what evaluate() reported
    tot = region[["hits", "false_alarms", "missed_spikes"]].sum()
    prec, rec, _ = prf(test.select("label", "score"), thr)
    assert abs(tot.hits / max(tot.hits + tot.false_alarms, 1) - prec) < 1e-9, "precision mismatch"
    assert abs(tot.hits / max(tot.hits + tot.missed_spikes, 1) - rec) < 1e-9, "recall mismatch"

    first = ["country", "admin1", "latitude", "longitude"]
    region = region[first + [c for c in region if c not in first]]
    for name, table in [("errors_by_region", region), ("errors_by_country", country),
                        ("errors_by_month", month), ("errors_by_history", history)]:
        table.to_csv(f"{OUT}/{name}.csv", index=False)
        print("wrote", f"{OUT}/{name}.csv", f"({len(table)} rows)")
    pd.DataFrame([dict(res, quick=args.quick, test_rows=int(region.rows.sum()),
                       hits=int(tot.hits), false_alarms=int(tot.false_alarms),
                       missed_spikes=int(tot.missed_spikes))]
                 ).to_csv(f"{OUT}/errors_metrics.csv", index=False)

    show = ["rows", "spikes", "alerts", "hits", "false_alarms", "missed_spikes",
            "precision", "recall"]
    pd.set_option("display.width", 200)
    print(f"\nthreshold {thr:.4f}: {int(tot.false_alarms)} false alarms, "
          f"{int(tot.missed_spikes)} missed spikes, {int(tot.hits)} hits")
    print("\nCalm vs violent history:\n", history[["history"] + show].to_string(index=False))
    print("\nWorst 10 regions:\n", region[["country", "admin1"] + show].head(10).to_string(index=False))
    plot_map(region, f"{OUT}/errors_map.png")
    spark.stop()


if __name__ == "__main__":
    main()
