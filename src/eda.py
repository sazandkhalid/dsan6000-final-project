"""Stage 1 (EDA): distributions and data quality of the full ACLED table."""
import json, time
from pyspark.sql import functions as F
from common import get_spark, load_events, executors, OUT

t0 = time.time()
spark = get_spark("acled-eda")
ev = load_events(spark).select(
    "event_id_cnty", "date", "month", "year", "event_type", "violent", "fatalities",
    "region", "country", "admin1", "admin2", "actor1", "actor2", "notes",
    "time_precision", "geo_precision").cache()


def save(df, name):
    df.toPandas().to_csv(f"{OUT}/{name}.csv", index=False)


n = ev.count()
overview = ev.agg(
    F.countDistinct("event_id_cnty").alias("unique_ids"),
    F.countDistinct("country").alias("countries"),
    F.countDistinct("country", "admin1").alias("admin1_regions"),
    F.min("date").cast("string").alias("first_date"),
    F.max("date").cast("string").alias("last_date"),
    F.sum("violent").alias("violent_events"),
    F.sum("fatalities").alias("fatalities"),
    F.avg(F.length("notes")).alias("avg_note_chars"),
).first().asDict()
overview["rows"] = n

save(ev.select([F.avg(F.col(c).isNull().cast("int")).alias(c) for c in ev.columns]), "missing_share")
save(ev.groupBy("year").agg(F.count("*").alias("events"), F.sum("violent").alias("violent"),
     F.sum("fatalities").alias("fatalities"), F.countDistinct("country").alias("countries")).orderBy("year"), "by_year")
save(ev.groupBy("event_type").agg(F.count("*").alias("events"), F.sum("fatalities").alias("fatalities"))
     .orderBy(F.desc("events")), "by_event_type")
save(ev.groupBy("region").agg(F.count("*").alias("events"), F.sum("violent").alias("violent"),
     F.min("year").alias("first_year")).orderBy(F.desc("events")), "by_region")
save(ev.groupBy("country").agg(F.count("*").alias("events"), F.sum("violent").alias("violent"),
     F.sum("fatalities").alias("fatalities")).orderBy(F.desc("violent")).limit(15), "top_countries")

q = [0.5, 0.75, 0.9, 0.99, 0.999]
overview["fatality_quantiles"] = dict(zip(map(str, q), ev.approxQuantile("fatalities", q, 0.0001)))
overview["share_zero_fatality"] = ev.filter("fatalities = 0").count() / n
overview["max_fatalities"] = ev.agg(F.max("fatalities")).first()[0]
overview["share_exact_day"] = ev.filter("time_precision = 1").count() / n

# how skewed is activity across admin1-months? (drives the modelling unit)
rm = ev.groupBy("country", "admin1", "month").agg(F.sum("violent").alias("v"))
overview["active_region_months"] = rm.count()
overview["violent_per_region_month_quantiles"] = dict(zip(map(str, q), rm.approxQuantile("v", q, 0.0001)))

overview["executors"] = [{"id": e["id"], "host": e["hostPort"], "cores": e["totalCores"],
                          "tasks": e["completedTasks"], "input_bytes": e["totalInputBytes"],
                          "shuffle_write_bytes": e["totalShuffleWrite"]} for e in executors(spark)]
overview["input_partitions"] = spark.read.parquet("s3a://dsan6000-data/acled-events/").rdd.getNumPartitions()
store = spark.sparkContext._jsc.sc().getRDDStorageInfo()
overview["cached_mem_bytes"] = sum(r.memSize() for r in store)
overview["cached_disk_bytes"] = sum(r.diskSize() for r in store)
overview["runtime_seconds"] = round(time.time() - t0, 1)
json.dump(overview, open(f"{OUT}/eda_overview.json", "w"), indent=2)
print(json.dumps(overview, indent=2))
spark.stop()
