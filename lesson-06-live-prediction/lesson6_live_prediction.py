import os
import sys

os.environ["PYSPARK_PYTHON"] = sys.executable
os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable

import pyspark
from pyspark.ml import PipelineModel
from pyspark.ml.functions import vector_to_array
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import (
    BooleanType,
    DoubleType,
    LongType,
    StringType,
    StructField,
    StructType,
)

BOOTSTRAP = "localhost:9092"
INPUT_TOPIC = "live-reviews"
ALERT_TOPIC = "review-alerts"
MODEL_DIR = os.path.abspath("models/sentiment_pipeline")
PARQUET_OUT = os.path.abspath("out_live_predictions")
CHECKPOINT_DIR = os.path.abspath("checkpoints/live_predictions")
ALERT_THRESHOLD = 0.60  # Flag reviews where P(negative 1-2 star) >= 0.60

major_ver = int(pyspark.__version__.split(".")[0])
scala_ver = "2.13" if major_ver >= 4 else "2.12"
kafka_pkg = f"org.apache.spark:spark-sql-kafka-0-10_{scala_ver}:{pyspark.__version__}"

spark = (
    SparkSession.builder.appName("Lesson6LivePrediction")
    .master("local[*]")
    .config("spark.jars.packages", kafka_pkg)
    .config("spark.sql.shuffle.partitions", "4")
    .getOrCreate()
)
spark.sparkContext.setLogLevel("WARN")

# 1. Load pre-trained PipelineModel once on driver (broadcast to workers during execution)
if not os.path.exists(MODEL_DIR):
    raise FileNotFoundError(
        f"{MODEL_DIR} not found. Run train_and_save_model.py first."
    )
model = PipelineModel.load(MODEL_DIR)
print(f"Loaded PipelineModel from {MODEL_DIR}")

# 2. Read live JSON review stream from Kafka
raw_stream = (
    spark.readStream.format("kafka")
    .option("kafka.bootstrap.servers", BOOTSTRAP)
    .option("subscribe", INPUT_TOPIC)
    .option("startingOffsets", "earliest")
    .load()
)

schema = StructType(
    [
        StructField("review_id", StringType(), True),
        StructField("rating", DoubleType(), True),
        StructField("title", StringType(), True),
        StructField("text", StringType(), True),
        StructField("verified_purchase", BooleanType(), True),
        StructField("helpful_vote", LongType(), True),
        StructField("ingested_ts", LongType(), True),
    ]
)

# 3. Rebuild the EXACT same feature columns used during training (no label leakage)
events = (
    raw_stream.select(F.from_json(F.col("value").cast("string"), schema).alias("data"))
    .filter(F.col("data").isNotNull())
    .select("data.*")
    .withColumn(
        "full_text",
        F.concat_ws(
            " ",
            F.coalesce(F.col("title"), F.lit("")),
            F.coalesce(F.col("text"), F.lit("")),
        ),
    )
    .filter(F.length(F.trim("full_text")) > 0)
    .withColumn(
        "verified_num",
        F.coalesce(F.col("verified_purchase").cast("double"), F.lit(0.0)),
    )
    .withColumn(
        "helpful_log",
        F.log1p(F.greatest(F.coalesce(F.col("helpful_vote"), F.lit(0)), F.lit(0))),
    )
)

# 4. Run real-time inference on the streaming DataFrame
scored_stream = (
    model.transform(events)
    .withColumn("p_negative", F.round(vector_to_array(F.col("probability"))[1], 4))
    .withColumn(
        "actual_neg", F.when(F.col("rating") <= 2.0, F.lit(1.0)).otherwise(F.lit(0.0))
    )
    .withColumn("is_correct", F.col("prediction") == F.col("actual_neg"))
    .withColumn(
        "snippet", F.substring(F.regexp_replace("full_text", r"[\r\n]+", " "), 1, 55)
    )
    .withColumn("scored_at", F.current_timestamp())
    .select(
        "review_id",
        "rating",
        "actual_neg",
        F.col("prediction").alias("pred_neg"),
        "p_negative",
        "is_correct",
        "snippet",
        "scored_at",
    )
)


# 5. Per micro-batch: display live table, archive to Parquet, emit urgent Kafka alerts
def process_batch(batch_df, batch_id):
    batch_df.persist()
    try:
        count = batch_df.count()
        if count == 0:
            return

        acc = batch_df.agg(
            F.avg(F.col("is_correct").cast("double")).alias("acc")
        ).first()["acc"]
        alerts = batch_df.filter(F.col("p_negative") >= ALERT_THRESHOLD)
        alert_count = alerts.count()

        print(
            f"\n[Batch {batch_id}] scored {count} reviews | batch accuracy={acc:.1%} | alerts={alert_count}"
        )
        batch_df.select(
            "review_id", "rating", "pred_neg", "p_negative", "is_correct", "snippet"
        ).show(12, truncate=False)

        # Sink A: Archive scored predictions to Parquet
        batch_df.coalesce(1).write.mode("append").parquet(PARQUET_OUT)

        # Sink B: Push high-confidence negative review alerts to Kafka
        if alert_count > 0:
            (
                alerts.select(
                    F.col("review_id").cast("string").alias("key"),
                    F.to_json(
                        F.struct(
                            "review_id", "rating", "p_negative", "snippet", "scored_at"
                        )
                    ).alias("value"),
                )
                .write.format("kafka")
                .option("kafka.bootstrap.servers", BOOTSTRAP)
                .option("topic", ALERT_TOPIC)
                .save()
            )
    finally:
        batch_df.unpersist()


query = (
    scored_stream.writeStream.outputMode("append")
    .foreachBatch(process_batch)
    .option("checkpointLocation", CHECKPOINT_DIR)
    .trigger(processingTime="5 seconds")
    .start()
)

print(
    f"Live prediction running (alert threshold p_neg >= {ALERT_THRESHOLD}). Press Ctrl+C to stop..."
)
try:
    query.awaitTermination()
except KeyboardInterrupt:
    print("\nStopping live prediction query...")
    query.stop()
finally:
    spark.stop()
