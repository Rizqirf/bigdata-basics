import math
import os
import sys

os.environ["PYSPARK_PYTHON"] = sys.executable
os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable

import pyspark
from pyspark.ml import PipelineModel
from pyspark.ml.functions import vector_to_array
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import BooleanType, LongType, StringType, StructField, StructType

BOOTSTRAP = "localhost:9092"
INPUT_TOPIC = "wiki-edits"
MODEL_DIR = os.path.abspath("models/sentiment_pipeline")
PARQUET_OUT = os.path.abspath("out_wiki_domain_shift")
CHECKPOINT_DIR = os.path.abspath("checkpoints/wiki_domain_shift")

# Start with English Wikipedia for apples-to-apples text shift; set False to add multilingual shift
ENWIKI_ONLY = True

major_ver = int(pyspark.__version__.split(".")[0])
scala_ver = "2.13" if major_ver >= 4 else "2.12"
kafka_pkg = f"org.apache.spark:spark-sql-kafka-0-10_{scala_ver}:{pyspark.__version__}"

spark = (
    SparkSession.builder.appName("Lesson6WikiDomainShift")
    .master("local[*]")
    .config("spark.jars.packages", kafka_pkg)
    .config("spark.sql.shuffle.partitions", "4")
    .getOrCreate()
)
spark.sparkContext.setLogLevel("WARN")

if not os.path.exists(MODEL_DIR):
    raise FileNotFoundError(
        f"{MODEL_DIR} not found. Run train_and_save_model.py first."
    )

# 1. Load Lesson 6's saved PipelineModel & extract vocabulary + LR weights for diagnostics
model = PipelineModel.load(MODEL_DIR)
cv_model = model.stages[2]  # CountVectorizerModel
lr_model = model.stages[-1]  # LogisticRegressionModel

vocab = cv_model.vocabulary
vocab_set = set(vocab)
coefs = lr_model.coefficients.toArray()
intercept = float(lr_model.intercept)
z0 = max(-50.0, min(50.0, intercept))
empty_prior = 1.0 / (1.0 + math.exp(-z0))

print(
    f"Loaded model | vocab={len(vocab):,} words | "
    f"empty-text + missing-metadata P(negative) prior={empty_prior:.2%}"
)
print(
    f"Metadata weights -> verified_num: {coefs[-2]:+.3f}, helpful_log: {coefs[-1]:+.3f} "
    f"(both forced to 0.0 on Wikipedia edits)"
)

# 2. Read live Wikipedia edits from Kafka ('latest' skips old pre-comment messages)
raw_stream = (
    spark.readStream.format("kafka")
    .option("kafka.bootstrap.servers", BOOTSTRAP)
    .option("subscribe", INPUT_TOPIC)
    .option("startingOffsets", "latest")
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
        StructField("comment", StringType(), True),
    ]
)

events = (
    raw_stream.select(F.from_json(F.col("value").cast("string"), schema).alias("data"))
    .filter(F.col("data").isNotNull())
    .select("data.*")
    .filter(F.length(F.trim(F.coalesce(F.col("comment"), F.lit("")))) > 0)
)

if ENWIKI_ONLY:
    events = events.filter(F.col("wiki") == "enwiki")

# Map edit comment into the Amazon Pipeline's exact expected input columns
events = (
    events.withColumn("full_text", F.col("comment"))
    .withColumn("verified_num", F.lit(0.0))
    .withColumn("helpful_log", F.lit(0.0))
)

# 3. Score with the unchanged Amazon reviews PipelineModel
scored_stream = (
    model.transform(events)
    .withColumn("p_negative", F.round(vector_to_array(F.col("probability"))[1], 4))
    .withColumn("scored_at", F.current_timestamp())
)


def top_trigger_term(tf_vec):
    """Return (word, linear_contribution) pushing the prediction furthest from 0."""
    best_word, best_contrib = "(none)", 0.0
    if hasattr(tf_vec, "indices"):
        for idx, val in zip(tf_vec.indices, tf_vec.values):
            c = float(val) * float(coefs[int(idx)])
            if abs(c) > abs(best_contrib):
                best_word, best_contrib = vocab[int(idx)], c
    return best_word, best_contrib


# 4. Inspect OOV rate & spurious trigger words per micro-batch, and archive to Parquet
def process_batch(batch_df, batch_id):
    batch_df.persist()
    try:
        total = batch_df.count()
        if total == 0:
            return

        # Archive compact predictions for post-run comparison against Amazon test set
        (
            batch_df.select(
                "wiki",
                "type",
                "bot",
                "comment",
                "p_negative",
                F.col("prediction").alias("pred_neg"),
                "scored_at",
            )
            .coalesce(1)
            .write.mode("append")
            .parquet(PARQUET_OUT)
        )

        rows = (
            batch_df.select(
                "wiki",
                "type",
                "bot",
                "comment",
                "filtered_tokens",
                "text_features",
                "p_negative",
                "prediction",
            )
            .limit(200)
            .collect()
        )

        enriched = []
        oov_rates = []
        neg_flags = 0

        for r in rows:
            uniq_tokens = set(r["filtered_tokens"] or [])
            if uniq_tokens:
                oov_cnt = sum(1 for t in uniq_tokens if t not in vocab_set)
                oov_pct = 100.0 * oov_cnt / len(uniq_tokens)
                oov_rates.append(oov_pct)
            else:
                oov_pct = None

            word, contrib = top_trigger_term(r["text_features"])
            if r["prediction"] == 1.0:
                neg_flags += 1

            enriched.append(
                {
                    "wiki": r["wiki"],
                    "bot": bool(r["bot"]),
                    "p_neg": float(r["p_negative"]),
                    "oov": oov_pct,
                    "trigger": (
                        f"{word} ({contrib:+.2f})" if word != "(none)" else "(no match)"
                    ),
                    "comment": (r["comment"] or "")
                    .replace("\n", " ")
                    .replace("\r", " ")[:48],
                }
            )

        avg_oov = sum(oov_rates) / len(oov_rates) if oov_rates else 0.0
        flag_rate = 100.0 * neg_flags / len(rows)

        print(
            f"\n[Batch {batch_id}] edits={total} (inspected={len(rows)}) | "
            f"avg_OOV={avg_oov:.1f}% | flagged_neg={flag_rate:.1f}%"
        )
        print(
            f"  {'wiki':<10} {'bot':<5} {'p_neg':>6} {'OOV':>5}  {'top_trigger':<22} comment"
        )
        print("  " + "-" * 96)

        # Show highest p_negative edits first so false alarms pop to the top
        for item in sorted(enriched, key=lambda x: x["p_neg"], reverse=True)[:10]:
            oov_str = f"{item['oov']:4.0f}%" if item["oov"] is not None else " n/a "
            print(
                f"  {item['wiki']:<10} {str(item['bot']):<5} {item['p_neg']:6.3f} {oov_str}  "
                f"{item['trigger']:<22} {item['comment']!r}"
            )
    finally:
        batch_df.unpersist()


query = (
    scored_stream.writeStream.outputMode("append")
    .foreachBatch(process_batch)
    .option("checkpointLocation", CHECKPOINT_DIR)
    .trigger(processingTime="10 seconds")
    .start()
)

print(
    f"Scoring live Wikipedia edits (ENWIKI_ONLY={ENWIKI_ONLY}). Press Ctrl+C to stop..."
)
try:
    query.awaitTermination()
except KeyboardInterrupt:
    print("\nStopping domain-shift monitor...")
    query.stop()
finally:
    spark.stop()
