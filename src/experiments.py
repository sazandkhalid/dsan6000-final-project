"""Experiments on the region-month panel: calm vs already-violent rows, and feature sets.

    python experiments.py            # full run (model.py's settings)
    python experiments.py --quick    # fewer trees/iterations, for local testing

1. Calm vs already-violent (issue #13). Each test row gets a `calm` flag computed from
   months <= t only, and every model is scored separately on calm and non-calm rows.
   Three definitions (CALM_DEFS): no spike in the past 12 months (the main one), no spike in
   the past 6 months (looser), and under one violent event a month over the past year.
2. Momentum vs process features (issue #14). Logistic regression and GBT are trained on
   each feature set in FEATURE_SETS and scored overall and on the calm/violent segments.

The decision threshold is always the one chosen on the whole validation set, so
precision/recall/F1 for a segment answer "how does the deployed model do on these rows".

Metrics: test_pr_auc is Spark's areaUnderPR, which joins PR points with straight lines and
inflates yes/no baselines. test_avg_precision is average precision (step function, same as
model.py and horizons.py); quote that one. Both are kept so the difference is visible.

Outputs in $ACLED_OUT: calm_split_counts.csv, calm_split_metrics.csv,
feature_set_metrics.csv, feature_set_importance.csv, experiments_run.json,
test_scores.csv.gz (every model's test-period score per region-month, to recompute any metric)
"""
import argparse, json, time
import pandas as pd
from pyspark.sql import functions as F, Window
from pyspark.ml import Pipeline
from pyspark.ml.feature import VectorAssembler, StandardScaler
from pyspark.ml.classification import LogisticRegression, RandomForestClassifier, GBTClassifier
from pyspark.ml.functions import vector_to_array
import evaluation as ev
from common import get_spark, OUT
from panel import build_panel, FEATURES

# ---- calm definitions: column -> (description, function of the pre-filter panel) ----------
CALM_DEFS = {
    "no_spike_12m": "no spike in months t-11..t",
    "no_spike_6m": "no spike in months t-5..t (looser)",
    "low_violence_12m": "fewer than 12 violent events in months t-11..t (mean12 < 1)",
}

# ---- feature sets ---------------------------------------------------------------------------
PROCESS_BASE = ["protests", "riots", "strategic", "total", "actors", "civ_target", "country_other"]
NARROW_BASE = ["protests", "riots", "strategic"]        # issue #14 as first written
LAGS = [1, 2, 3]
lagged = lambda cols: [f"log_{c}_lag{k}" for c in cols for k in LAGS]

MOMENTUM = ["log_" + c for c in ["violent", "lag1", "lag2", "mean3", "mean12", "sd12", "battles",
                                 "explosions", "vac", "fatalities", "fat3"]] + ["ratio", "is_spike_now"]
PROCESS = ["log_" + c for c in PROCESS_BASE] + ["log_total12"] + lagged(PROCESS_BASE)
PROCESS_NARROW = ["log_" + c for c in NARROW_BASE] + lagged(NARROW_BASE)
# moy (month of year of the target) is in every set: seasonality belongs to neither side
FEATURE_SETS = {
    "momentum": MOMENTUM + ["moy"],
    "process": PROCESS + ["moy"],
    "process_narrow": PROCESS_NARROW + ["moy"],
    "both": MOMENTUM + PROCESS + ["moy"],
}
assert set(FEATURES) <= set(FEATURE_SETS["both"]), "both must contain model.py's features"
assert not set(MOMENTUM) & set(PROCESS)


def feature_group(f):
    return "momentum" if f in MOMENTUM else "process" if f in PROCESS else "calendar"


def add_columns(panel):
    """`extra` hook for build_panel: runs on the full zero-filled panel, before the row filter.

    Every window ends at the current row (month t), so nothing here sees the target month.
    """
    w = Window.partitionBy("country", "admin1").orderBy("month")
    spike = F.coalesce(F.col("is_spike_now"), F.lit(0.0))   # null only in a region's first month
    panel = (panel
        .withColumn("spikes12", F.sum(spike).over(w.rowsBetween(-11, 0)))
        .withColumn("spikes6", F.sum(spike).over(w.rowsBetween(-5, 0)))
        .withColumn("no_spike_12m", (F.col("spikes12") == 0).cast("int"))
        .withColumn("no_spike_6m", (F.col("spikes6") == 0).cast("int"))
        .withColumn("low_violence_12m", (F.col("active12") < 12).cast("int")))
    for c in PROCESS_BASE:
        for k in LAGS:
            panel = panel.withColumn(f"log_{c}_lag{k}", F.log1p(F.lag(c, k).over(w)))
    return panel


def segment_rows(name, thr, test, overall):
    """Metric rows for one scored model: overall, then calm/violent under each definition.

    test: cached DataFrame with label, score and the CALM_DEFS columns.
    overall: the dict returned by evaluation.evaluate (threshold chosen on validation).
    """
    def row(definition, segment, df, m=None):
        n, pos = df.agg(F.count("*"), F.sum("label")).first()
        pos = int(pos or 0)
        if m is None:
            # AUCs are undefined when a segment has one class only
            both = 0 < pos < n
            prec, rec, f1 = ev.prf(df, thr)
            m = dict(test_pr_auc=ev.pr_auc(df) if both else float("nan"),
                     test_avg_precision=ev.avg_precision(df) if pos else float("nan"),
                     test_roc_auc=ev.roc_auc(df) if both else float("nan"),
                     precision=prec, recall=rec, f1=f1)
        rate = pos / n if n else float("nan")
        return dict(model=name, definition=definition, segment=segment, rows=n, positives=pos,
                    positive_rate=rate, test_pr_auc=m["test_pr_auc"],
                    test_avg_precision=m["test_avg_precision"],
                    pr_auc_over_rate=m["test_pr_auc"] / rate if pos else float("nan"),
                    ap_over_rate=m["test_avg_precision"] / rate if pos else float("nan"),
                    test_roc_auc=m["test_roc_auc"], precision=m["precision"],
                    recall=m["recall"], f1=m["f1"], threshold=thr)

    rows = [row("all", "all", test, overall)]
    for d in CALM_DEFS:
        rows.append(row(d, "calm", test.filter(F.col(d) == 1)))
        rows.append(row(d, "violent", test.filter(F.col(d) == 0)))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--quick", action="store_true", help="small models, to test the wiring")
    args = ap.parse_args()
    q = args.quick
    make = {   # same settings as model.py unless --quick
        "Logistic regression": lambda: LogisticRegression(maxIter=10 if q else 100, regParam=0.001),
        "Random forest": lambda: RandomForestClassifier(numTrees=10 if q else 100,
                                                        maxDepth=4 if q else 8, seed=6000),
        "Gradient-boosted trees": lambda: GBTClassifier(maxIter=5 if q else 50,
                                                        maxDepth=3 if q else 4, stepSize=0.1, seed=6000),
    }
    spark = get_spark("acled-experiments")
    t0 = time.time()
    flags = list(CALM_DEFS)
    panel = build_panel(spark, extra=add_columns).repartition(8).cache()
    parts = {s: panel.filter(F.col("split") == s) for s in ["train", "val", "test"]}

    # ---- counts: how many rows and spikes fall in each segment -------------------------------
    counts = []
    for d in flags:
        c = (panel.groupBy("split", F.when(F.col(d) == 1, "calm").otherwise("violent").alias("segment"))
             .agg(F.count("*").alias("rows"), F.sum("label").cast("long").alias("positives")).toPandas())
        c.insert(0, "definition", d)
        counts.append(c)
    counts = pd.concat(counts).sort_values(["definition", "split", "segment"])
    tot = counts.groupby(["definition", "split"])[["rows", "positives"]].transform("sum")
    counts["positive_rate"] = counts.positives / counts.rows
    counts["share_of_rows"] = counts.rows / tot.rows
    counts["share_of_positives"] = counts.positives / tot.positives
    counts["description"] = counts.definition.map(CALM_DEFS)
    counts.to_csv(f"{OUT}/calm_split_counts.csv", index=False)
    print(counts.drop(columns="description").to_string(index=False), flush=True)
    panel_s = round(time.time() - t0, 1)

    keys = ["country", "admin1", "month"]
    saved = {}   # model label -> test scores, sorted by keys; written to test_scores.csv.gz

    def run(name, score_of, fit_s=0.0):
        """Score val and test, pick the threshold on validation, return segment metric rows."""
        val = score_of(parts["val"], ["label"])
        test = score_of(parts["test"], ["label"] + flags + keys).cache()
        saved[name] = test.toPandas().sort_values(keys).reset_index(drop=True)
        overall = ev.evaluate(name, val, test.select("label", "score"), fit_s)
        rows = segment_rows(name, overall["threshold"], test, overall)
        for r in rows:
            r["fit_seconds"] = fit_s
        test.unpersist()
        return rows

    def fit(est, features):
        t = time.time()
        m = Pipeline(stages=[
            VectorAssembler(inputCols=features, outputCol="raw_features"),
            StandardScaler(inputCol="raw_features", outputCol="features", withMean=True),
            est]).fit(parts["train"])
        score_of = lambda d, keep: m.transform(d).select(
            *keep, vector_to_array("probability")[1].alias("score"))
        return m.stages[-1], score_of, round(time.time() - t, 1)

    # ---- 1. calm vs already-violent, model.py's baselines and models -------------------------
    calm = []
    for name, col in [("Baseline: spike persists", F.col("is_spike_now")),
                      ("Baseline: recent/threshold ratio",
                       F.col("violent") / (F.col("threshold") + 1))]:
        calm += run(name, lambda d, keep, col=col: d.select(*keep, col.cast("double").alias("score")))
    for name in make:
        _, score_of, fit_s = fit(make[name](), FEATURES)
        calm += run(name, score_of, fit_s)
    pd.DataFrame(calm).to_csv(f"{OUT}/calm_split_metrics.csv", index=False)

    # ---- 2. momentum vs process feature sets ---------------------------------------------------
    sets, imps = [], []
    for set_name, features in FEATURE_SETS.items():
        for name in ["Logistic regression", "Gradient-boosted trees"]:
            last, score_of, fit_s = fit(make[name](), features)
            for r in run(f"{name} [{set_name}]", score_of, fit_s):
                sets.append({"feature_set": set_name, "n_features": len(features), **r, "model": name})
            lr = name.startswith("Logistic")
            values = last.coefficients if lr else last.featureImportances
            imps += [dict(feature_set=set_name, model=name,
                          kind="standardised coefficient" if lr else "importance",
                          feature=f, group=feature_group(f), value=float(v))
                     for f, v in zip(features, values.toArray())]
    pd.DataFrame(sets).to_csv(f"{OUT}/feature_set_metrics.csv", index=False)

    # one row per test region-month; one score column per model / feature set
    names = list(saved)
    base = saved[names[0]][keys + ["label"] + flags].copy()
    for n in names:
        assert saved[n][keys].equals(base[keys]) and saved[n].label.equals(base.label), n
        base["score: " + n] = saved[n].score.round(6)
    base.to_csv(f"{OUT}/test_scores.csv.gz", index=False)
    imps = pd.DataFrame(imps)
    imps["abs_rank"] = (imps.value.abs().groupby([imps.feature_set, imps.model])
                        .rank(ascending=False, method="first").astype(int))
    imps.sort_values(["feature_set", "model", "abs_rank"]).to_csv(
        f"{OUT}/feature_set_importance.csv", index=False)

    both = imps[(imps.feature_set == "both") & (imps.model == "Gradient-boosted trees")]
    print(both.groupby("group").value.sum().to_string(), flush=True)
    json.dump(dict(quick=q, panel_build_s=panel_s, total_s=round(time.time() - t0, 1),
                   panel_rows=int(counts[counts.definition == flags[0]].rows.sum()),
                   calm_definitions=CALM_DEFS, feature_sets=FEATURE_SETS),
              open(f"{OUT}/experiments_run.json", "w"), indent=2)
    spark.stop()


if __name__ == "__main__":
    main()
