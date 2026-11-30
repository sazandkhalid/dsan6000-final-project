"""Stage 2: region-month panel in Spark, then MLlib escalation models.

Unit: (country, admin1, month). Features use months <= t; label is month t+1.
Spike: violent events in t+1 > mean + 1 SD of months t-11..t, and >= MIN_EVENTS.
"""
import json, time
from pyspark.sql import functions as F, Window
from pyspark.ml import Pipeline
from pyspark.ml.feature import VectorAssembler, StandardScaler
from pyspark.ml.classification import LogisticRegression, RandomForestClassifier, GBTClassifier
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.ml.functions import vector_to_array
from common import get_spark, load_events, executors, OUT

MIN_EVENTS = 5
LAST_FULL_MONTH = "2025-08-01"            # data end 2025-09-26, September is partial
TRAIN_END, VAL_END = "2021-12-01", "2022-12-01"   # by target month
timing = {}
spark = get_spark("acled-model")
t = time.time()

ev = load_events(spark).filter(F.col("month") <= F.lit(LAST_FULL_MONTH).cast("date"))
is_type = lambda name: F.sum((F.col("event_type") == name).cast("int"))
monthly = ev.groupBy("country", "admin1", "month").agg(
    F.sum("violent").alias("violent"), F.count("*").alias("total"),
    is_type("Battles").alias("battles"), is_type("Explosions/Remote violence").alias("explosions"),
    is_type("Violence against civilians").alias("vac"), is_type("Protests").alias("protests"),
    is_type("Riots").alias("riots"), is_type("Strategic developments").alias("strategic"),
    F.sum("fatalities").alias("fatalities"), F.countDistinct("actor1").alias("actors"),
    F.sum(F.col("civilian_targeting").isNotNull().cast("int")).alias("civ_target"))

# zero-filled panel: every region gets every month since its country's coverage began
start = ev.groupBy("country").agg(F.min("month").alias("start"))
panel = (monthly.select("country", "admin1").distinct().join(start, "country")
         .withColumn("month", F.explode(F.expr(
             f"sequence(start, date'{LAST_FULL_MONTH}', interval 1 month)")))
         .join(monthly, ["country", "admin1", "month"], "left").fillna(0))

w = Window.partitionBy("country", "admin1").orderBy("month")
w3, w12 = w.rowsBetween(-2, 0), w.rowsBetween(-11, 0)
cm = Window.partitionBy("country", "month")
panel = (panel
    .withColumn("history", F.row_number().over(w))
    .withColumn("lag1", F.lag("violent", 1).over(w))
    .withColumn("lag2", F.lag("violent", 2).over(w))
    .withColumn("mean3", F.avg("violent").over(w3))
    .withColumn("mean12", F.avg("violent").over(w12))
    .withColumn("sd12", F.stddev_pop("violent").over(w12))
    .withColumn("active12", F.sum("violent").over(w12))
    .withColumn("fat3", F.sum("fatalities").over(w3))
    .withColumn("total12", F.avg("total").over(w12))
    .withColumn("country_other", F.sum("violent").over(cm) - F.col("violent"))
    .withColumn("threshold", F.col("mean12") + F.col("sd12"))
    .withColumn("ratio", F.col("violent") / (F.col("mean12") + 1))
    .withColumn("is_spike_now", ((F.col("violent") > F.lag("threshold", 1).over(w)) &
                                 (F.col("violent") >= MIN_EVENTS)).cast("double"))
    .withColumn("next_violent", F.lead("violent", 1).over(w))
    .withColumn("target_month", F.add_months("month", 1))
    .withColumn("moy", F.month("target_month"))
    .filter("history >= 13 AND active12 > 0 AND next_violent IS NOT NULL")
    .withColumn("label", ((F.col("next_violent") > F.col("threshold")) &
                          (F.col("next_violent") >= MIN_EVENTS)).cast("double")))

COUNTS = ["violent", "lag1", "lag2", "mean3", "mean12", "sd12", "total", "total12", "battles",
          "explosions", "vac", "protests", "riots", "strategic", "fatalities", "fat3",
          "actors", "civ_target", "country_other"]
for c in COUNTS:   # counts are heavy-tailed
    panel = panel.withColumn("log_" + c, F.log1p(c))
FEATURES = ["log_" + c for c in COUNTS] + ["ratio", "is_spike_now", "moy"]

split = (F.when(F.col("target_month") <= F.lit(TRAIN_END).cast("date"), "train")
          .when(F.col("target_month") <= F.lit(VAL_END).cast("date"), "val").otherwise("test"))
panel = panel.withColumn("split", split).repartition(8).cache()
balance = panel.groupBy("split").agg(
    F.count("*").alias("rows"), F.avg("label").alias("spike_rate"),
    F.min("target_month").cast("string").alias("from"),
    F.max("target_month").cast("string").alias("to")).toPandas()
timing["panel_build_s"] = round(time.time() - t, 1)
balance.to_csv(f"{OUT}/class_balance.csv", index=False)
print(balance)
parts = {s: panel.filter(F.col("split") == s) for s in ["train", "val", "test"]}

pr = BinaryClassificationEvaluator(rawPredictionCol="score", metricName="areaUnderPR", numBins=0)
roc = BinaryClassificationEvaluator(rawPredictionCol="score", metricName="areaUnderROC", numBins=0)


def prf(df, thr):
    r = df.select((F.col("score") >= thr).alias("p"), (F.col("label") == 1).alias("y")).agg(
        F.sum((F.col("p") & F.col("y")).cast("int")).alias("tp"),
        F.sum((F.col("p") & ~F.col("y")).cast("int")).alias("fp"),
        F.sum((~F.col("p") & F.col("y")).cast("int")).alias("fn")).first()
    tp, fp, fn = r.tp or 0, r.fp or 0, r.fn or 0
    prec, rec = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return prec, rec, 2 * prec * rec / max(prec + rec, 1e-12)


def evaluate(name, val, test, fit_s):
    val, test = val.cache(), test.cache()
    # decision threshold is chosen on validation only
    qs = val.approxQuantile("score", [i / 100 for i in range(50, 100, 1)], 0.0005)
    thr = max(sorted(set(qs)), key=lambda x: prf(val, x)[2])
    prec, rec, f1 = prf(test, thr)
    res = dict(model=name, val_pr_auc=pr.evaluate(val), test_pr_auc=pr.evaluate(test),
               test_roc_auc=roc.evaluate(test), threshold=thr, precision=prec,
               recall=rec, f1=f1, fit_seconds=fit_s)
    print(res, flush=True)
    return res


results = []
# naive baselines (no fitting)
for name, col in [("Baseline: spike persists", F.col("is_spike_now")),
                  ("Baseline: recent/threshold ratio",
                   F.col("violent") / (F.col("threshold") + 1))]:
    scored = {s: parts[s].select("label", col.cast("double").alias("score")) for s in ["val", "test"]}
    results.append(evaluate(name, scored["val"], scored["test"], 0.0))

asm = VectorAssembler(inputCols=FEATURES, outputCol="raw_features")
scale = StandardScaler(inputCol="raw_features", outputCol="features", withMean=True)
models = {
    "Logistic regression": LogisticRegression(maxIter=100, regParam=0.001),
    "Random forest": RandomForestClassifier(numTrees=100, maxDepth=8, seed=6000),
    "Gradient-boosted trees": GBTClassifier(maxIter=50, maxDepth=4, stepSize=0.1, seed=6000),
}
for name, est in models.items():
    t = time.time()
    m = Pipeline(stages=[asm, scale, est]).fit(parts["train"])
    fit_s = round(time.time() - t, 1)
    score = lambda d: m.transform(d).select(
        "label", vector_to_array("probability")[1].alias("score"))
    results.append(evaluate(name, score(parts["val"]), score(parts["test"]), fit_s))
    last = m.stages[-1]
    values = last.coefficients if name.startswith("Logistic") else last.featureImportances
    imp = sorted(zip(FEATURES, [float(v) for v in values.toArray()]), key=lambda x: -abs(x[1]))
    json.dump(imp, open(f"{OUT}/importance_{name.split()[0].lower()}.json", "w"), indent=1)

import pandas as pd
pd.DataFrame(results).to_csv(f"{OUT}/model_metrics.csv", index=False)
timing.update(
    panel_rows=int(balance.rows.sum()), features=len(FEATURES),
    executors=[{"id": e["id"], "host": e["hostPort"], "cores": e["totalCores"],
                "tasks": e["completedTasks"], "task_ms": e["totalDuration"],
                "shuffle_read_bytes": e["totalShuffleRead"],
                "shuffle_write_bytes": e["totalShuffleWrite"]} for e in executors(spark)])
json.dump(timing, open(f"{OUT}/model_run.json", "w"), indent=2)
print(json.dumps(timing, indent=2))
spark.stop()
