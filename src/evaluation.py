"""Scoring helpers: PR-AUC, ROC-AUC, threshold chosen on validation, precision/recall/F1."""
from pyspark.sql import functions as F, Window
from pyspark.ml.evaluation import BinaryClassificationEvaluator


def pr_auc(df):
    return BinaryClassificationEvaluator(rawPredictionCol="score", metricName="areaUnderPR",
                                         numBins=0).evaluate(df)


def roc_auc(df):
    return BinaryClassificationEvaluator(rawPredictionCol="score", metricName="areaUnderROC",
                                         numBins=0).evaluate(df)


def avg_precision(df):
    """Average precision: the non-interpolated (step-function) area under the PR curve.

    AP = sum over distinct scores s, highest first, of (recall(s) - recall(previous)) * precision(s).
    Spark's areaUnderPR joins the PR points with straight lines instead, which inflates the
    area when there are few distinct scores (see README, "Persistence baseline PR-AUC").
    Returns NaN if df has no positive rows.
    """
    by_score = df.groupBy("score").agg(F.sum((F.col("label") == 1).cast("long")).alias("pos"),
                                       F.count("*").alias("n"))
    # running totals over one row per distinct score, so the single-partition window stays small
    above = Window.orderBy(F.col("score").desc()).rowsBetween(Window.unboundedPreceding, 0)
    r = by_score.select("pos", F.sum("pos").over(above).alias("tp"),
                        F.sum("n").over(above).alias("predicted")).agg(
        F.sum(F.col("pos") * F.col("tp") / F.col("predicted")).alias("s"),
        F.sum("pos").alias("pos")).first()
    return r.s / r.pos if r.pos else float("nan")


def prf_many(df, thrs):
    """(precision, recall, F1) at each threshold in thrs, from one Spark aggregation."""
    p, y = [F.col("score") >= t for t in thrs], F.col("label") == 1
    count = lambda cond, name: F.sum(cond.cast("int")).alias(name)
    r = df.agg(*[c for i, pi in enumerate(p) for c in (
        count(pi & y, f"tp{i}"), count(pi & ~y, f"fp{i}"), count(~pi & y, f"fn{i}"))]).first()
    out = []
    for i in range(len(thrs)):
        tp, fp, fn = r[f"tp{i}"] or 0, r[f"fp{i}"] or 0, r[f"fn{i}"] or 0
        prec, rec = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
        out.append((prec, rec, 2 * prec * rec / max(prec + rec, 1e-12)))
    return out


def prf(df, thr):
    return prf_many(df, [thr])[0]


def best_threshold(val):
    """Validation threshold with the best F1 among the 50th-99th score percentiles.

    All candidates are scored in one aggregation (was one Spark job per candidate).
    Ties go to the lowest threshold, as before.
    """
    qs = sorted(set(val.approxQuantile("score", [i / 100 for i in range(50, 100, 1)], 0.0005)))
    f1s = [f1 for _, _, f1 in prf_many(val, qs)]
    return qs[f1s.index(max(f1s))]


def evaluate(name, val, test, fit_s):
    """val/test: DataFrames with columns label, score."""
    val, test = val.cache(), test.cache()
    thr = best_threshold(val)   # decision threshold is chosen on validation only
    prec, rec, f1 = prf(test, thr)
    res = dict(model=name, val_pr_auc=pr_auc(val), test_pr_auc=pr_auc(test),
               test_roc_auc=roc_auc(test), threshold=thr, precision=prec,
               recall=rec, f1=f1, fit_seconds=fit_s,
               val_avg_precision=avg_precision(val), test_avg_precision=avg_precision(test))
    print(res, flush=True)
    return res
