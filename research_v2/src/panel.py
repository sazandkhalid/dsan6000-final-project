"""Region-month panel: counts, window features and labels.

Unit: (country, admin1, month). Features use months <= t. label_h is a spike in
month t+h: violent events > mean + 1 SD of months t-11..t, and >= MIN_EVENTS.
"""
from pyspark.sql import functions as F, Window

MIN_EVENTS = 5
LAST_FULL_MONTH = "2025-08-01"            # data end 2025-09-26, September is partial
TRAIN_END, VAL_END = "2021-12-01", "2022-12-01"   # by target month
HORIZONS = [1, 3, 6]
KEYS = ["country", "admin1"]

COUNTS = ["violent", "lag1", "lag2", "mean3", "mean12", "sd12", "total", "total12", "battles",
          "explosions", "vac", "protests", "riots", "strategic", "fatalities", "fat3",
          "actors", "civ_target", "country_other"]
LAGGED = [f"{c}_l{k}" for c in ["protests", "riots", "strategic"] for k in [1, 2]]
BASE = ["log_" + c for c in COUNTS] + ["ratio", "is_spike_now", "moy"]
MOMENTUM = ["log_" + c for c in ["violent", "lag1", "lag2", "mean3", "mean12", "sd12"]] + ["ratio", "is_spike_now"]
PROCESS = ["log_" + c for c in ["protests", "riots", "strategic"] + LAGGED]
NEIGHBOUR = ["log_nb_violent", "log_nb_mean3", "nb_spikes"]


def monthly_counts(ev):
    is_type = lambda name: F.sum((F.col("event_type") == name).cast("int"))
    return ev.groupBy(*KEYS, "month").agg(
        F.sum("violent").alias("violent"), F.count("*").alias("total"),
        is_type("Battles").alias("battles"), is_type("Explosions/Remote violence").alias("explosions"),
        is_type("Violence against civilians").alias("vac"), is_type("Protests").alias("protests"),
        is_type("Riots").alias("riots"), is_type("Strategic developments").alias("strategic"),
        F.sum("fatalities").alias("fatalities"), F.countDistinct("actor1").alias("actors"),
        F.sum(F.col("civilian_targeting").isNotNull().cast("int")).alias("civ_target"))


def window_features(ev):
    """Zero-filled panel (every region, every month of its country's coverage)."""
    monthly = monthly_counts(ev)
    start = ev.groupBy("country").agg(F.min("month").alias("start"))
    panel = (monthly.select(*KEYS).distinct().join(start, "country")
             .withColumn("month", F.explode(F.expr(
                 f"sequence(start, date'{LAST_FULL_MONTH}', interval 1 month)")))
             .join(monthly, [*KEYS, "month"], "left").fillna(0))
    w = Window.partitionBy(*KEYS).orderBy("month")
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
        .withColumn("is_spike_now", F.coalesce(
            ((F.col("violent") > F.lag("threshold", 1).over(w)) &
             (F.col("violent") >= MIN_EVENTS)).cast("double"), F.lit(0.0))))
    for c in ["protests", "riots", "strategic"]:
        for k in [1, 2]:
            panel = panel.withColumn(f"{c}_l{k}", F.coalesce(F.lag(c, k).over(w), F.lit(0)))
    # "calm": no spike in the past 12 months, including the current one
    panel = panel.withColumn("calm", (F.max("is_spike_now").over(w12) == 0).cast("int"))
    for h in HORIZONS:
        nxt = F.lead("violent", h).over(w)
        panel = (panel
            .withColumn(f"label_{h}", F.when(nxt.isNotNull(),
                        ((nxt > F.col("threshold")) & (nxt >= MIN_EVENTS)).cast("double")))
            .withColumn(f"target_{h}", F.add_months("month", h)))
    return panel


def finish(panel):
    """Row filter (after all joins that need the full panel) and log features."""
    panel = (panel.filter("history >= 13 AND active12 > 0 AND label_1 IS NOT NULL")
             .withColumn("moy", F.month("target_1")))
    logs = COUNTS + LAGGED + [c for c in ["nb_violent", "nb_mean3"] if c in panel.columns]
    return panel.withColumns({"log_" + c: F.log1p(c) for c in logs})


def split_col(h=1):
    t = F.col(f"target_{h}")
    return (F.when(t <= F.lit(TRAIN_END).cast("date"), "train")
             .when(t <= F.lit(VAL_END).cast("date"), "val").otherwise("test"))
