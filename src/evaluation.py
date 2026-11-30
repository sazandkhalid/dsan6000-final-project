"""Scoring helpers: PR-AUC, ROC-AUC, threshold chosen on validation, precision/recall/F1."""
from pyspark.sql import functions as F
from pyspark.ml.evaluation import BinaryClassificationEvaluator



def pr_auc(df):
    return BinaryClassificationEvaluator(rawPredictionCol="score", metricName="areaUnderPR",
                                         numBins=0).evaluate(df)


def roc_auc(df):
    return BinaryClassificationEvaluator(rawPredictionCol="score", metricName="areaUnderROC",
                                         numBins=0).evaluate(df)


def prf(df, thr):
    r = df.select((F.col("score") >= thr).alias("p"), (F.col("label") == 1).alias("y")).agg(
        F.sum((F.col("p") & F.col("y")).cast("int")).alias("tp"),
        F.sum((F.col("p") & ~F.col("y")).cast("int")).alias("fp"),
        F.sum((~F.col("p") & F.col("y")).cast("int")).alias("fn")).first()
    tp, fp, fn = r.tp or 0, r.fp or 0, r.fn or 0
    prec, rec = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return prec, rec, 2 * prec * rec / max(prec + rec, 1e-12)


def evaluate(name, val, test, fit_s):
    """val/test: DataFrames with columns label, score."""
    val, test = val.cache(), test.cache()
    # decision threshold is chosen on validation only
    qs = val.approxQuantile("score", [i / 100 for i in range(50, 100, 1)], 0.0005)
    thr = max(sorted(set(qs)), key=lambda x: prf(val, x)[2])
    prec, rec, f1 = prf(test, thr)
    res = dict(model=name, val_pr_auc=pr_auc(val), test_pr_auc=pr_auc(test),
               test_roc_auc=roc_auc(test), threshold=thr, precision=prec,
               recall=rec, f1=f1, fit_seconds=fit_s)
    print(res, flush=True)
    return res
