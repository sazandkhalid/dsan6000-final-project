"""Shared Spark setup and cleaning for the ACLED project."""
import json, os, socket, time, urllib.request
from pyspark.sql import SparkSession, functions as F

DATA_URI = os.environ.get("ACLED_DATA", "s3a://dsan6000-data/acled-events/")  # partitioned by year
LOCAL = os.environ.get("SPARK_LOCAL") == "1"   # local[*] test mode, e.g. with synthetic.py data
VIOLENT = ["Battles", "Explosions/Remote violence", "Violence against civilians"]
OUT = os.environ.get("ACLED_OUT", os.path.join(os.path.dirname(__file__), "..", "results"))
os.makedirs(OUT, exist_ok=True)


def get_spark(name, cores_max=4):
    if LOCAL:   # laptop / CI test run: no cluster, no S3
        spark = (SparkSession.builder.appName(name).master("local[*]")
                 .config("spark.sql.shuffle.partitions", 8).getOrCreate())
        spark.sparkContext.setLogLevel("ERROR")
        return spark
    ip = socket.gethostbyname(socket.gethostname())
    spark = (SparkSession.builder.appName(name)
             .master(f"spark://{ip}:7077")
             .config("spark.cores.max", cores_max)
             .config("spark.executor.cores", 2)
             .config("spark.executor.memory", "5g")
             .config("spark.sql.shuffle.partitions", 16)
             .config("spark.locality.wait", os.environ.get("LOCALITY_WAIT", "0s"))
             .config("spark.jars.packages", "org.apache.hadoop:hadoop-aws:3.5.0")
             .config("spark.hadoop.fs.s3a.aws.credentials.provider",
                     "software.amazon.awssdk.auth.credentials.InstanceProfileCredentialsProvider")
             .getOrCreate())
    spark.sparkContext.setLogLevel("ERROR")
    # wait until all requested executors have registered
    want = cores_max // 2
    for _ in range(60):
        if len(executors(spark)) >= want:
            break
        time.sleep(2)
    assert len(executors(spark)) >= want, "executors did not register"
    return spark


def executors(spark):
    """Worker executors (driver excluded), from the Spark UI REST API."""
    if LOCAL:
        return []
    url = f"{spark.sparkContext.uiWebUrl}/api/v1/applications/{spark.sparkContext.applicationId}/executors"
    data = json.load(urllib.request.urlopen(url, timeout=10))
    return [e for e in data if e["id"] != "driver"]


def load_events(spark):
    df = spark.read.parquet(DATA_URI)
    return (df.withColumn("date", F.to_date("event_date"))
              .withColumn("month", F.trunc("date", "month"))
              .withColumn("admin1", F.coalesce("admin1", F.lit("(national)")))
              .withColumn("violent", F.col("event_type").isin(VIOLENT).cast("int")))
