"""Longer forecast horizons: persistence baseline and GBT for h = 1, 3 and 6 months (issue #19).

    python horizons.py                    # h = 1, 3, 6 with the model.py GBT settings
    python horizons.py --quick            # fewer trees, for a local test run
    python horizons.py --horizons 1 2 3   # other horizons
    python horizons.py --purge            # also drop val/test rows that overlap training (below)

For each h the label is "spike in month t+h" (build_panel(spark, horizon=h)); features still
use months <= t. Writes to OUT (common.py):

    horizons.csv          one row per (h, model): test PR-AUC, ROC-AUC, precision, recall, F1,
                          positive rate, plus threshold and row counts
    horizons_pr_auc.png   test PR-AUC against horizon (needs matplotlib)

Leakage checks, run for every h before fitting (the script stops if one fails):
  1. target_month is exactly month + h, so the feature month is h months before the target.
  2. The split follows the target month: train targets end by TRAIN_END, validation targets
     are the 12 months after it, test targets come after VAL_END. No training target month
     is inside the validation or test period.
  3. The label really is month t+h: next_violent equals the region's own violent count in
     target_month (checked by a self-join on the panel).
Feature columns are all built in panel.py from windows that end at month t (lags, 3- and
12-month windows, same-month country total) and `moy`, the calendar month of the target,
which is known in advance.

What the split does NOT rule out: for h > 1 the first h-1 target months of validation (and
of test) have a feature month t that is before the end of the previous period, so the model
was trained on labels that were not yet known at month t. No label is shared, but those
rows sit next to training rows in time. `--purge` drops them (no effect at h = 1); the
default keeps build_panel's split so that h = 1 matches model.py.

The spike threshold stays mean + 1 SD of months t-11..t for every h, and the persistence
baseline scores "spike now (month t)" against the label at t+h.
"""
import argparse, time
import pandas as pd
from pyspark.sql import functions as F
from pyspark.ml import Pipeline
from pyspark.ml.feature import VectorAssembler, StandardScaler
from pyspark.ml.classification import GBTClassifier
from pyspark.ml.functions import vector_to_array
from common import get_spark, OUT
from panel import build_panel, FEATURES, TRAIN_END, VAL_END
from evaluation import evaluate

BASELINE, GBT = "Baseline: spike persists", "Gradient-boosted trees"
RED, BLUE = "#b2182b", "#2166ac"      # same two colours as the report figures


def check_no_leakage(panel, h):
    """Stop if the label or the split of this panel looks into the wrong months."""
    bad = panel.filter(F.col("target_month") != F.add_months("month", h)).count()
    assert bad == 0, f"h={h}: {bad} rows where target_month != month + {h}"

    r = {x["split"]: x for x in panel.groupBy("split").agg(
        F.min("target_month").cast("string").alias("t_from"),
        F.max("target_month").cast("string").alias("t_to"),
        F.max("month").cast("string").alias("feat_to"), F.count("*").alias("rows")).collect()}
    assert set(r) == {"train", "val", "test"}, f"h={h}: splits found: {sorted(r)}"
    assert r["train"]["t_to"] <= TRAIN_END, f"h={h}: train target month after {TRAIN_END}"
    assert TRAIN_END < r["val"]["t_from"] and r["val"]["t_to"] <= VAL_END, f"h={h}: val range"
    assert r["test"]["t_from"] > VAL_END, f"h={h}: test target month not after {VAL_END}"
    for s in r:   # features stop at month t, at least h months before the target
        assert r[s]["feat_to"] < r[s]["t_to"], f"h={h}: {s} feature month reaches the target"

    truth = panel.select("country", "admin1", F.col("month").alias("target_month"),
                         F.col("violent").alias("violent_at_target"))
    j = panel.join(truth, ["country", "admin1", "target_month"])   # targets inside the panel
    wrong = j.filter(F.col("next_violent") != F.col("violent_at_target")).count()
    assert j.count() > 0 and wrong == 0, f"h={h}: {wrong} labels are not the count at t+{h}"
    for s in ["train", "val", "test"]:
        print(f"h={h} {s:5s} target months {r[s]['t_from']} to {r[s]['t_to']}, "
              f"last feature month {r[s]['feat_to']}, {r[s]['rows']:,} rows", flush=True)
    print(f"h={h} leakage checks passed", flush=True)


def purge(panel, h):
    """Drop val/test rows whose feature month is not after the previous period's last target."""
    ok = ((F.col("split") == "train")
          | ((F.col("split") == "val") & (F.col("month") > F.lit(TRAIN_END).cast("date")))
          | ((F.col("split") == "test") & (F.col("month") > F.lit(VAL_END).cast("date"))))
    return panel.filter(ok)


def average_precision_binary(test):
    """Average precision of a yes/no score (Spark's PR-AUC interpolates and overstates it)."""
    r = test.agg(F.sum(((F.col("score") == 1) & (F.col("label") == 1)).cast("int")).alias("tp"),
                 F.sum((F.col("score") == 1).cast("int")).alias("p"),
                 F.sum("label").alias("pos"), F.count("*").alias("n")).first()
    if not r.p or not r.pos:
        return float("nan")
    prec1, rec1 = r.tp / r.p, r.tp / r.pos
    return rec1 * prec1 + (1 - rec1) * (r.pos / r.n)


def run_horizon(spark, h, trees, do_purge):
    panel = build_panel(spark, horizon=h).repartition(8).cache()
    check_no_leakage(panel, h)
    if do_purge:
        panel = purge(panel, h)
    parts = {s: panel.filter(F.col("split") == s) for s in ["train", "val", "test"]}
    info = {x["split"]: x for x in panel.groupBy("split").agg(
        F.count("*").alias("rows"), F.avg("label").alias("rate")).collect()}
    common = dict(h=h, positive_rate=info["test"]["rate"], train_rows=info["train"]["rows"],
                  val_rows=info["val"]["rows"], test_rows=info["test"]["rows"],
                  train_positive_rate=info["train"]["rate"], purged=do_purge)
    out = []

    scored = {s: parts[s].select("label", F.col("is_spike_now").cast("double").alias("score"))
              for s in ["val", "test"]}
    res = evaluate(BASELINE, scored["val"], scored["test"], 0.0)
    out.append(dict(common, **res, test_avg_precision=average_precision_binary(scored["test"])))

    asm = VectorAssembler(inputCols=FEATURES, outputCol="raw_features")
    scale = StandardScaler(inputCol="raw_features", outputCol="features", withMean=True)
    gbt = GBTClassifier(maxIter=trees, maxDepth=4, stepSize=0.1, seed=6000)   # as in model.py
    t = time.time()
    m = Pipeline(stages=[asm, scale, gbt]).fit(parts["train"])
    fit_s = round(time.time() - t, 1)
    score = lambda d: m.transform(d).select(
        "label", vector_to_array("probability")[1].alias("score"))
    res = evaluate(GBT, score(parts["val"]), score(parts["test"]), fit_s)
    out.append(dict(common, **res, test_avg_precision=res["test_pr_auc"]))
    panel.unpersist()
    return out


def plot(df, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed: skipping", path)
        return
    fig, ax = plt.subplots(figsize=(6.4, 4))
    series = [(GBT, "test_pr_auc", BLUE, "o", "-", "Gradient-boosted trees"),
              (BASELINE, "test_avg_precision", RED, "s", "-", "Baseline: spike persists"),
              (GBT, "positive_rate", "#757575", None, "--", "Spike rate (a random score)")]
    for model, col, colour, marker, style, label in series:
        d = df[df.model == model].sort_values("h")
        ax.plot(d.h, d[col], color=colour, marker=marker, ms=6, lw=2 if marker else 1.2,
                ls=style, label=label)
        if marker:
            for x, y in zip(d.h, d[col]):
                ax.annotate(f"{y:.3f}", (x, y), xytext=(0, 7), textcoords="offset points",
                            ha="center", fontsize=8, color="#333333")
    ax.set_xticks(sorted(df.h.unique()))
    ax.set_xlabel("Forecast horizon h (months ahead)")
    ax.set_ylabel("Test PR-AUC")
    ax.set_ylim(0, max(0.05, df[["test_pr_auc", "test_avg_precision"]].max().max() * 1.25))
    ax.set_title("Test PR-AUC by forecast horizon", fontsize=11, loc="left")
    ax.grid(axis="y", color="#e5e5e5", linewidth=0.5)
    ax.set_axisbelow(True)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    ax.legend(fontsize=8, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print("wrote", path)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--quick", action="store_true", help="10 trees instead of 50 (testing)")
    ap.add_argument("--horizons", type=int, nargs="+", default=[1, 3, 6], metavar="H")
    ap.add_argument("--purge", action="store_true",
                    help="drop val/test rows whose feature month overlaps the previous period")
    args = ap.parse_args()
    assert all(h >= 1 for h in args.horizons), "horizons must be >= 1"

    spark = get_spark("acled-horizons")
    rows = []
    for h in sorted(set(args.horizons)):
        rows += run_horizon(spark, h, 10 if args.quick else 50, args.purge)
    df = pd.DataFrame(rows)
    first = ["h", "model", "test_pr_auc", "test_avg_precision", "test_roc_auc", "precision",
             "recall", "f1", "positive_rate"]
    df = df[first + [c for c in df if c not in first]]
    df["quick"] = args.quick
    df.to_csv(f"{OUT}/horizons.csv", index=False)
    pd.set_option("display.width", 200)
    print(df[first].round(4).to_string(index=False))
    print("wrote", f"{OUT}/horizons.csv")
    plot(df, f"{OUT}/horizons_pr_auc.png")
    spark.stop()


if __name__ == "__main__":
    main()
