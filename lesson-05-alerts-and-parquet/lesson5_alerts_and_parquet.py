import os
import sys

os.environ["PYSPARK_PYTHON"] = sys.executable
os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable

import pyspark
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import BooleanType, LongType, StringType, StructField, StructType

BOOTSTRAP = "localhost:9092"
INPUT_TOPIC = "wiki-edits"
ALERT_TOPIC = "wiki-alerts"
PARQUET_OUT = "out_wiki_windows"
CHECKPOINT_DIR = os.path.abspath("checkpoints/wiki_alerts_parquet")
SPIKE_THRESHOLD = 15  # Edits per wiki per 1-minute window

major_ver = int(pyspark.__version__.split(".")[0])
scala_ver = "2.13" if major_ver >= 4 else "2.12"
kafka_pkg = f"org.apache.spark:spark-sql-kafka-0-10_{scala_ver}:{pyspark.__version__}"

spark = (
    SparkSession.builder.appName("Lesson5AlertsAndParquet")
    .master("local[*]")
    .config("spark.jars.packages", kafka_pkg)
    .config("spark.sql.shuffle.partitions", "4")
    .config("spark.sql.session.timeZone", "UTC")
    .getOrCreate()
)
spark.sparkContext.setLogLevel("WARN")

# 1. Read live edit stream from Kafka
raw_stream = (
    spark.readStream.format("kafka")
    .option("kafka.bootstrap.servers", BOOTSTRAP)
    .option("subscribe", INPUT_TOPIC)
    .option("startingOffsets", "earliest")
    .load()
)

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
    .withColumn("is_bot", F.coalesce(F.col("bot"), F.lit(False)))
    .filter(F.col("event_time").isNotNull() & F.col("wiki").isNotNull())
)

# 2. 1-minute tumbling window + 1-minute watermark (finalizes once window_end < watermark)
finalized_windows = (
    events.withWatermark("event_time", "1 minute")
    .groupBy(
        F.window(F.col("event_time"), "1 minute"),
        F.col("wiki"),
    )
    .agg(
        F.count("*").alias("edit_count"),
        F.sum(F.when(F.col("is_bot"), 1).otherwise(0)).alias("bot_edits"),
        F.sum(F.when(~F.col("is_bot"), 1).otherwise(0)).alias("human_edits"),
    )
    .select(
        F.col("window.start").alias("window_start"),
        F.col("window.end").alias("window_end"),
        "wiki",
        "edit_count",
        "bot_edits",
        "human_edits",
    )
)


# 3. Write each finalized micro-batch to BOTH Parquet archive and Kafka alert topic
def process_batch(batch_df, batch_id):
    batch_df.persist()
    try:
        row_count = batch_df.count()
        if row_count == 0:
            print(
                f"[Batch {batch_id}] 0 finalized rows (waiting for watermark to close a 1-min window...)"
            )
            return

        # Sink A: Archive all finalized windows to Parquet (coalesce(1) limits tiny files locally)
        batch_df.coalesce(1).write.mode("append").parquet(PARQUET_OUT)

        # Sink B: Push edit spikes to Kafka 'wiki-alerts' topic as JSON
        spikes = batch_df.filter(F.col("edit_count") >= SPIKE_THRESHOLD)
        spike_count = spikes.count()
        if spike_count > 0:
            (
                spikes.select(
                    F.col("wiki").cast("string").alias("key"),
                    F.to_json(
                        F.struct(
                            "window_start",
                            "window_end",
                            "wiki",
                            "edit_count",
                            "bot_edits",
                            "human_edits",
                        )
                    ).alias("value"),
                )
                .write.format("kafka")
                .option("kafka.bootstrap.servers", BOOTSTRAP)
                .option("topic", ALERT_TOPIC)
                .save()
            )

        print(
            f"[Batch {batch_id}] archived {row_count} windows -> {PARQUET_OUT}/ | sent {spike_count} spike alert(s)"
        )
    finally:
        batch_df.unpersist()


query = (
    finalized_windows.writeStream.outputMode("append")
    .foreachBatch(process_batch)
    .option("checkpointLocation", CHECKPOINT_DIR)
    .trigger(processingTime="15 seconds")
    .start()
)

print(f"Lesson 5 running with {kafka_pkg} (Ctrl+C to stop)...")
try:
    query.awaitTermination()
except KeyboardInterrupt:
    print("\nStopping streaming query...")
    query.stop()
finally:
    spark.stop()
