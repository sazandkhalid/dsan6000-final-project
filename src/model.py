"""Stage 2: MLlib escalation models on the region-month panel (built in panel.py).

Unit: (country, admin1, month). Features use months <= t; label is month t+1.
Spike: violent events in t+1 > mean + 1 SD of months t-11..t, and >= MIN_EVENTS.
"""
import json, time
from pyspark.sql import functions as F
from pyspark.ml import Pipeline
from pyspark.ml.feature import VectorAssembler, StandardScaler
from pyspark.ml.classification import LogisticRegression, RandomForestClassifier, GBTClassifier
from pyspark.ml.functions import vector_to_array
from common import get_spark, executors, OUT
from panel import build_panel, FEATURES, MIN_EVENTS, TRAIN_END, VAL_END
from evaluation import evaluate
from tracking import log_run, estimator_params

timing = {}
spark = get_spark("acled-model")
t = time.time()

panel = build_panel(spark).repartition(8).cache()
balance = panel.groupBy("split").agg(
    F.count("*").alias("rows"), F.avg("label").alias("spike_rate"),
    F.min("target_month").cast("string").alias("from"),
    F.max("target_month").cast("string").alias("to")).toPandas()
timing["panel_build_s"] = round(time.time() - t, 1)
balance.to_csv(f"{OUT}/class_balance.csv", index=False)
print(balance)
parts = {s: panel.filter(F.col("split") == s) for s in ["train", "val", "test"]}

results = []
rows = dict(zip(balance["split"], balance["rows"]))
shared = dict(features=len(FEATURES), min_events=MIN_EVENTS, train_end=TRAIN_END, val_end=VAL_END,
              **{f"{s}_rows": int(rows.get(s, 0)) for s in ["train", "val", "test"]})
tags = {"spark_master": spark.sparkContext.master, "spark_app_id": spark.sparkContext.applicationId}
# naive baselines (no fitting)
for name, col in [("Baseline: spike persists", F.col("is_spike_now")),
                  ("Baseline: recent/threshold ratio",
                   F.col("violent") / (F.col("threshold") + 1))]:
    scored = {s: parts[s].select("label", col.cast("double").alias("score")) for s in ["val", "test"]}
    results.append(evaluate(name, scored["val"], scored["test"], 0.0))
    log_run(name, dict(shared, kind="baseline"), results[-1], tags)   # no-op without MLflow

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
    log_run(name, dict(shared, kind=type(est).__name__, **estimator_params(est)), results[-1], tags)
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
