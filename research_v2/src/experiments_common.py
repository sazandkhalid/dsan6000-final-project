"""Fit and score one model on the saved panel."""
import time
from pyspark import StorageLevel
from pyspark.sql import functions as F
from pyspark.ml import Pipeline
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.classification import LogisticRegression, RandomForestClassifier, GBTClassifier
from pyspark.ml.functions import vector_to_array
from common import WORK
import panel as P

TEXT = [f"topic_{i}" for i in range(20)] + [f"topic3_{i}" for i in range(20)]
KEEP = [*P.KEYS, "month", "calm", "is_spike_now"]
ESTIMATORS = {"gbt": GBTClassifier, "rf": RandomForestClassifier, "lr": LogisticRegression}
DEFAULTS = {"gbt": {"maxIter": 50, "maxDepth": 4, "stepSize": 0.1, "seed": 6000},
            "rf": {"numTrees": 100, "maxDepth": 8, "seed": 6000},
            "lr": {"maxIter": 100, "regParam": 0.001}}


def load_panel(spark):
    df = spark.read.parquet(WORK + "/panel").repartition(18).persist(StorageLevel.MEMORY_AND_DISK)
    df.count()
    return df


def fit_score(kind, params, features, train, parts, label="label_1", weight=False):
    """Return (one pandas frame per part with label and score, fit seconds, fitted model)."""
    kw = dict(params, featuresCol="features", labelCol="label")
    train = train.withColumn("label", F.col(label))
    if weight:   # classes get equal total weight
        kw["weightCol"] = "w"
        rate = train.agg(F.avg("label")).first()[0]
        train = train.withColumn("w", F.when(F.col("label") == 1, 0.5 / rate).otherwise(0.5 / (1 - rate)))
    pipe = Pipeline(stages=[VectorAssembler(inputCols=features, outputCol="features"),
                            ESTIMATORS[kind](**kw)])
    t = time.time()
    model = pipe.fit(train)
    seconds = round(time.time() - t, 1)
    out = []
    for df in parts:
        scored = model.transform(df.withColumn("label", F.col(label)))
        out.append(scored.select(*KEEP, "label", vector_to_array("probability")[1].alias("score")).toPandas())
    return out, seconds, model
