"""Issue 5: time the pipeline on 1, 2 and 3 workers.

Usage: python scaling.py <executor cores: 2, 4 or 6> [repeat number]
Stages: (a) apply the fitted text model to every note and aggregate,
(b) build the window-feature panel, (c) fit gradient-boosted trees.
Partitions are fixed at 18 so every cluster size does the same work.
"""
import os, sys, time
os.environ.setdefault("PARTITIONS", "18")
from pyspark.sql import functions as F
from pyspark.ml import PipelineModel
from pyspark.ml.functions import vector_to_array
from common import get_spark, load_events, save_json, WORK
from experiments_common import load_panel, fit_score, DEFAULTS, TEXT
import panel as P

cores = int(sys.argv[1])
rep = sys.argv[2] if len(sys.argv) > 2 else "1"
spark = get_spark(f"acled-scaling-{cores}", cores_max=cores)
load_events(spark).groupBy("year").count().collect()           # warm-up, not timed
res = {"cores": cores, "workers": cores // 2, "repeat": int(rep)}


def noop(d):
    d.write.format("noop").mode("overwrite").save()


def timed(name, fn):
    t = time.time()
    fn()
    res[name] = round(time.time() - t, 1)
    print(name, res[name], flush=True)


ev = load_events(spark).filter(F.col("month") <= F.lit(P.LAST_FULL_MONTH).cast("date"))
model = PipelineModel.load(WORK + "/text_model")
timed("text_s", lambda: noop(
    model.transform(ev.select(*P.KEYS, "month", "notes").repartition(18))
    .select(*P.KEYS, "month", vector_to_array("topicDistribution").alias("t"))
    .groupBy(*P.KEYS, "month").agg(*[F.avg(F.col("t")[i]) for i in range(20)])))
timed("panel_s", lambda: noop(P.finish(P.window_features(ev))))
train = load_panel(spark).filter("split = 'train'")
timed("gbt_fit_s", lambda: fit_score("gbt", DEFAULTS["gbt"], P.BASE + TEXT, train, []))
res["total_s"] = round(res["text_s"] + res["panel_s"] + res["gbt_fit_s"], 1)
save_json(res, f"scaling_{cores}_r{rep}")
spark.stop()
