"""Shared Spark setup and cleaning for the ACLED project."""
import json, os, socket, time, urllib.request
from pyspark.sql import SparkSession, functions as F

DATA_URI = "s3a://dsan6000-data/acled-events/"  # partitioned by year
# writable S3 prefix for checkpoints, the text model and feature tables
WORK = os.environ.get("ACLED_WORK", "s3a://dsan6000-my677/acled-project")
VIOLENT = ["Battles", "Explosions/Remote violence", "Violence against civilians"]
OUT = os.environ.get("ACLED_OUT", os.path.join(os.path.dirname(__file__), "..", "results", "v2"))
EVENT_LOGS = os.path.expanduser("~/spark-events")
os.makedirs(OUT, exist_ok=True)
os.makedirs(EVENT_LOGS, exist_ok=True)


def get_spark(name, cores_max=None):
    cores_max = cores_max or int(os.environ.get("CORES_MAX", 6))
    partitions = int(os.environ.get("PARTITIONS", 3 * cores_max))  # 2-3x total cores
    ip = socket.gethostbyname(socket.gethostname())
    spark = (SparkSession.builder.appName(name)
             .master(f"spark://{ip}:7077")
             .config("spark.driver.memory", "3g")
             .config("spark.cores.max", cores_max)
             .config("spark.executor.cores", 2)
             .config("spark.executor.memory", "5g")
             .config("spark.sql.shuffle.partitions", partitions)
             .config("spark.sql.files.maxPartitionBytes", "32m")
             .config("spark.locality.wait", os.environ.get("LOCALITY_WAIT", "0s"))
             .config("spark.eventLog.enabled", "true")
             .config("spark.eventLog.dir", "file://" + EVENT_LOGS)
             .config("spark.jars.packages", "org.apache.hadoop:hadoop-aws:3.5.0")
             .config("spark.hadoop.fs.s3a.aws.credentials.provider",
                     "software.amazon.awssdk.auth.credentials.InstanceProfileCredentialsProvider")
             .getOrCreate())
    spark.sparkContext.setLogLevel("ERROR")
    spark.sparkContext.setCheckpointDir(WORK + "/checkpoints")
    # wait until all requested executors have registered
    want = cores_max // 2
    for _ in range(90):
        if len(executors(spark)) >= want:
            break
        time.sleep(2)
    assert len(executors(spark)) >= want, "executors did not register"
    return spark


def executors(spark):
    """Worker executors (driver excluded), from the Spark UI REST API."""
    url = f"{spark.sparkContext.uiWebUrl}/api/v1/applications/{spark.sparkContext.applicationId}/executors"
    data = json.load(urllib.request.urlopen(url, timeout=10))
    return [e for e in data if e["id"] != "driver"]


def load_events(spark):
    df = spark.read.parquet(DATA_URI)
    return (df.withColumn("date", F.to_date("event_date"))
              .withColumn("month", F.trunc("date", "month"))
              .withColumn("admin1", F.coalesce("admin1", F.lit("(national)")))
              .withColumn("violent", F.col("event_type").isin(VIOLENT).cast("int")))


def save_json(obj, name):
    with open(f"{OUT}/{name}.json", "w") as f:
        json.dump(obj, f, indent=2, default=float)
