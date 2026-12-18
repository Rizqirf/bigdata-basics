import os
import sys

os.environ["PYSPARK_PYTHON"] = sys.executable
os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable

import pyspark
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import BooleanType, LongType, StringType, StructField, StructType

# Match connector artifact to your installed PySpark version (Spark 4.x -> Scala 2.13)
major_ver = int(pyspark.__version__.split(".")[0])
scala_ver = "2.13" if major_ver >= 4 else "2.12"
kafka_pkg = f"org.apache.spark:spark-sql-kafka-0-10_{scala_ver}:{pyspark.__version__}"

# Lower shuffle partitions from 200 -> 4 so local micro-batches stay snappy
spark = (
    SparkSession.builder.appName("Lesson4WikiStreaming")
    .master("local[*]")
    .config("spark.jars.packages", kafka_pkg)
    .config("spark.sql.shuffle.partitions", "4")
    .getOrCreate()
)
spark.sparkContext.setLogLevel("WARN")

# 1. Read raw messages from Kafka (key/value arrive as binary bytes)
raw_stream = (
    spark.readStream.format("kafka")
    .option("kafka.bootstrap.servers", "localhost:9092")
    .option("subscribe", "wiki-edits")
    .option("startingOffsets", "earliest")  # Used only when checkpoint dir is empty
    .load()
)

# 2. Parse JSON value using an explicit schema (streaming does not infer JSON schemas)
schema = StructType(
    [
        StructField("wiki", StringType(), True),
        StructField("title", StringType(), True),
        StructField("user", StringType(), True),
        StructField("bot", BooleanType(), True),
        StructField("type", StringType(), True),
        StructField("timestamp", LongType(), True),
    ]
)

events = (
    raw_stream.select(F.from_json(F.col("value").cast("string"), schema).alias("data"))
    .select("data.*")
    .withColumn("event_time", F.timestamp_seconds(F.col("timestamp")))
    .filter(F.col("event_time").isNotNull() & F.col("wiki").isNotNull())
)

# 3. 2-minute sliding window (slides every 1 minute) + 2-minute watermark
# Note: sorting (orderBy) is NOT allowed in update or append output modes
windowed_counts = (
    events.withWatermark("event_time", "2 minutes")
    .groupBy(
        F.window(F.col("event_time"), "2 minutes", "1 minute"),
        F.col("wiki"),
    )
    .agg(
        F.count("*").alias("edit_count"),
        F.sum(F.when(F.col("bot"), 1).otherwise(0)).alias("bot_edits"),
    )
)

# 4. Write updated window counts to console every 10 seconds with checkpointing
checkpoint_dir = os.path.abspath("checkpoints/wiki_counts")
query = (
    windowed_counts.writeStream.outputMode("update")
    .format("console")
    .option("truncate", "false")
    .option("numRows", "20")
    .option("checkpointLocation", checkpoint_dir)
    .trigger(processingTime="10 seconds")
    .start()
)

print(f"Streaming started using {kafka_pkg}. Press Ctrl+C to stop...")
try:
    query.awaitTermination()
except KeyboardInterrupt:
    print("\nStopping streaming query...")
    query.stop()
finally:
    spark.stop()
