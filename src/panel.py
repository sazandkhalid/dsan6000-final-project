"""Region-month panel, features, label and time split (shared by model.py and experiments).

Unit: (country, admin1, month). Features use months <= t; label is month t+horizon.
Spike: violent events in t+horizon > mean + 1 SD of months t-11..t, and >= MIN_EVENTS.
"""
from pyspark.sql import functions as F, Window
from common import load_events

MIN_EVENTS = 5
LAST_FULL_MONTH = "2025-08-01"            # data end 2025-09-26, September is partial
TRAIN_END, VAL_END = "2021-12-01", "2022-12-01"   # by target month

COUNTS = ["violent", "lag1", "lag2", "mean3", "mean12", "sd12", "total", "total12", "battles",
          "explosions", "vac", "protests", "riots", "strategic", "fatalities", "fat3",
          "actors", "civ_target", "country_other"]
FEATURES = ["log_" + c for c in COUNTS] + ["ratio", "is_spike_now", "moy"]


def monthly_counts(ev):
    is_type = lambda name: F.sum((F.col("event_type") == name).cast("int"))
    return ev.groupBy("country", "admin1", "month").agg(
        F.sum("violent").alias("violent"), F.count("*").alias("total"),
        is_type("Battles").alias("battles"), is_type("Explosions/Remote violence").alias("explosions"),
        is_type("Violence against civilians").alias("vac"), is_type("Protests").alias("protests"),
        is_type("Riots").alias("riots"), is_type("Strategic developments").alias("strategic"),
        F.sum("fatalities").alias("fatalities"), F.countDistinct("actor1").alias("actors"),
        F.sum(F.col("civilian_targeting").isNotNull().cast("int")).alias("civ_target"))


def build_panel(spark, horizon=1, min_events=MIN_EVENTS, extra=None):
    """Return the labelled region-month panel with a `split` column (train/val/test).

    horizon: months ahead for the label (1 = next month).
    extra:   optional function(panel) -> panel, applied before the row filter, to add columns
             that need the full zero-filled history (e.g. more lags).
    """
    ev = load_events(spark).filter(F.col("month") <= F.lit(LAST_FULL_MONTH).cast("date"))
    monthly = monthly_counts(ev)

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
                                     (F.col("violent") >= min_events)).cast("double"))
        .withColumn("next_violent", F.lead("violent", horizon).over(w))
        .withColumn("target_month", F.add_months("month", horizon))
        .withColumn("moy", F.month("target_month")))
    if extra is not None:
        panel = extra(panel)
    panel = (panel
        .filter("history >= 13 AND active12 > 0 AND next_violent IS NOT NULL")
        .withColumn("label", ((F.col("next_violent") > F.col("threshold")) &
                              (F.col("next_violent") >= min_events)).cast("double")))

    for c in COUNTS:   # counts are heavy-tailed
        panel = panel.withColumn("log_" + c, F.log1p(c))

    split = (F.when(F.col("target_month") <= F.lit(TRAIN_END).cast("date"), "train")
              .when(F.col("target_month") <= F.lit(VAL_END).cast("date"), "val").otherwise("test"))
    return panel.withColumn("split", split)
