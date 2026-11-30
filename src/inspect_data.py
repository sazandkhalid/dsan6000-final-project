"""Quick schema check (local mode on the main instance)."""
from pyspark.sql import SparkSession, functions as F

spark = (SparkSession.builder.master("local[2]").appName("acled-inspect")
         .config("spark.jars.packages", "org.apache.hadoop:hadoop-aws:3.5.0")
         .config("spark.hadoop.fs.s3a.aws.credentials.provider",
                 "software.amazon.awssdk.auth.credentials.InstanceProfileCredentialsProvider")
         .getOrCreate())
spark.sparkContext.setLogLevel("ERROR")
for uri in ["s3a://dsan6000-data/acled_events.parquet", "s3a://dsan6000-data/acled-events/"]:
    df = spark.read.parquet(uri)
    print(uri, df.count(), df.rdd.getNumPartitions())
    df.printSchema()
    df.show(3, truncate=60, vertical=True)
    df.agg(F.min("event_date"), F.max("event_date")).show() if "event_date" in df.columns else None
spark.stop()
