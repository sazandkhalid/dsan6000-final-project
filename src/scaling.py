"""Time the same S3 read + shuffle aggregation with 2 vs 4 executor cores."""
import json, sys, time
from pyspark.sql import functions as F
from common import get_spark, load_events, OUT

cores = int(sys.argv[1])
spark = get_spark(f"acled-scaling-{cores}", cores_max=cores)
times = []
for i in range(4):   # first run includes warm-up and is reported separately
    t = time.time()
    (load_events(spark).repartition(16, "country", "admin1")
        .groupBy("country", "admin1", "month")
        .agg(F.count("*"), F.sum("violent"), F.sum("fatalities"),
             F.countDistinct("actor1"), F.sum(F.length("notes")))
        .write.format("noop").mode("overwrite").save())
    times.append(round(time.time() - t, 2))
res = {"cores": cores, "warmup_s": times[0], "runs_s": times[1:],
       "median_s": sorted(times[1:])[1]}
print(res)
json.dump(res, open(f"{OUT}/scaling_{cores}.json", "w"))
spark.stop()
