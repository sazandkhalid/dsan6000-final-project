"""Issues 3, 4, 15, 17: text topics, neighbour features, checkpointed panel.

Writes the panel once to S3 so every later experiment reads the same table.
The text model is fitted on training-period notes only (no look-ahead).
"""
import time
from pyspark.sql import functions as F, Window
from pyspark.ml import Pipeline
from pyspark.ml.feature import RegexTokenizer, StopWordsRemover, CountVectorizer
from pyspark.ml.clustering import LDA
from pyspark.ml.functions import vector_to_array
from common import get_spark, load_events, save_json, executors, WORK, OUT
import panel as P

K = 20
FIT_FRACTION = 0.2
NEIGHBOURS = 5
timing = {}
spark = get_spark("acled-features")
t0 = time.time()


def mark(name):
    global t0
    timing[name] = round(time.time() - t0, 1)
    print(name, timing[name], flush=True)
    t0 = time.time()


ev = load_events(spark).filter(F.col("month") <= F.lit(P.LAST_FULL_MONTH).cast("date"))
timing["read_partitions"] = ev.rdd.getNumPartitions()

# ---- text topics (issue 15) ----
months = ["january", "february", "march", "april", "may", "june", "july", "august",
          "september", "october", "november", "december"]
docs = ev.select(*P.KEYS, "month", "notes")
stages = [RegexTokenizer(inputCol="notes", outputCol="tokens", pattern="[^a-z]+", minTokenLength=3),
          StopWordsRemover(inputCol="tokens", outputCol="words",
                           stopWords=StopWordsRemover.loadDefaultStopWords("english") + months),
          CountVectorizer(inputCol="words", outputCol="tf", vocabSize=5000, minDF=20),
          LDA(featuresCol="tf", k=K, maxIter=30, seed=6000, optimizer="online", subsamplingRate=0.05)]
train_docs = (docs.filter(F.col("month") <= F.lit(P.TRAIN_END).cast("date"))
              .sample(FIT_FRACTION, seed=6000).repartition(18).cache())
timing["lda_fit_docs"] = train_docs.count()
text_model = Pipeline(stages=stages).fit(train_docs)
train_docs.unpersist()
text_model.write().overwrite().save(WORK + "/text_model")
vocab = text_model.stages[2].vocabulary
topics = [{"topic": r.topic, "words": [vocab[i] for i in r.termIndices]}
          for r in text_model.stages[3].describeTopics(10).collect()]
save_json(topics, "lda_topics")
mark("lda_fit_s")

scored = text_model.transform(docs).select(
    *P.KEYS, "month", vector_to_array("topicDistribution").alias("t"))
(scored.groupBy(*P.KEYS, "month").agg(*[F.avg(F.col("t")[i]).alias(f"topic_{i}") for i in range(K)])
 .write.mode("overwrite").parquet(WORK + "/topic_shares"))
shares = spark.read.parquet(WORK + "/topic_shares")
mark("text_transform_s")

# ---- neighbours (issue 17): 5 nearest region centroids ----
cent = (ev.groupBy(*P.KEYS).agg(F.avg("latitude").alias("lat"), F.avg("longitude").alias("lon"))
        .filter("lat IS NOT NULL AND lon IS NOT NULL")).cache()
cent.toPandas().to_csv(f"{OUT}/region_centroids.csv", index=False)
other = cent.select(*[F.col(c).alias("nb_" + c) for c in cent.columns])
km = 2 * 6371 * F.asin(F.sqrt(
    F.pow(F.sin(F.radians(F.col("nb_lat") - F.col("lat")) / 2), 2) +
    F.cos(F.radians("lat")) * F.cos(F.radians("nb_lat")) *
    F.pow(F.sin(F.radians(F.col("nb_lon") - F.col("lon")) / 2), 2)))
nearest = Window.partitionBy(*P.KEYS).orderBy("km", "nb_country", "nb_admin1")
pairs = (cent.crossJoin(F.broadcast(other))
         .filter((F.col("country") != F.col("nb_country")) | (F.col("admin1") != F.col("nb_admin1")))
         .withColumn("km", km)
         .withColumn("rank", F.row_number().over(nearest))
         .filter(F.col("rank") <= NEIGHBOURS)
         .select(*P.KEYS, "nb_country", "nb_admin1", "km")).cache()
timing["median_neighbour_km"] = pairs.approxQuantile("km", [0.5], 0.001)[0]
mark("neighbour_pairs_s")

full = P.window_features(ev).checkpoint()          # issue 4: cut the long lineage
mark("panel_checkpoint_s")
nb_values = full.select(F.col("country").alias("nb_country"), F.col("admin1").alias("nb_admin1"),
                        "month", "violent", "mean3", "is_spike_now")
nb = (pairs.join(nb_values, ["nb_country", "nb_admin1"]).groupBy(*P.KEYS, "month")
      .agg(F.sum("violent").alias("nb_violent"), F.sum("mean3").alias("nb_mean3"),
           F.sum("is_spike_now").alias("nb_spikes")))
# 3-month mean topic share (months with no events count as zero)
w3 = Window.partitionBy(*P.KEYS).orderBy("month").rowsBetween(-2, 0)
wide = (full.select(*P.KEYS, "month").join(shares, [*P.KEYS, "month"], "left")
        .fillna(0, subset=[f"topic_{i}" for i in range(K)]))
wide = wide.select(*P.KEYS, "month", *[F.col(f"topic_{i}") for i in range(K)],
                   *[F.avg(f"topic_{i}").over(w3).alias(f"topic3_{i}") for i in range(K)])
table = (full.join(nb, [*P.KEYS, "month"], "left").join(wide, [*P.KEYS, "month"], "left")
         .fillna(0, subset=["nb_violent", "nb_mean3", "nb_spikes"]))
table = P.finish(table).withColumn("split", P.split_col(1))
table.repartition(18).write.mode("overwrite").parquet(WORK + "/panel")
mark("join_write_s")

table = spark.read.parquet(WORK + "/panel")
balance = (table.groupBy("split").agg(F.count("*").alias("rows"), F.avg("label_1").alias("spike_rate"),
           F.avg("calm").alias("calm_share")).toPandas())
print(balance)
balance.to_csv(f"{OUT}/class_balance.csv", index=False)
timing["panel_rows"] = int(balance.rows.sum())
timing["executors"] = [{"id": e["id"], "tasks": e["completedTasks"]} for e in executors(spark)]
save_json(timing, "features_run")
print(timing)
spark.stop()
