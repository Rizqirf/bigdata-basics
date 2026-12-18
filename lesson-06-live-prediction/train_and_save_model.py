import json
import os
import sys
from pathlib import Path

os.environ["PYSPARK_PYTHON"] = sys.executable
os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable

from pyspark.ml import Pipeline
from pyspark.ml.classification import LogisticRegression
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.ml.feature import (
    CountVectorizer,
    IDF,
    RegexTokenizer,
    StopWordsRemover,
    VectorAssembler,
)
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

PARQUET_PATH = Path("data/all_beauty_parquet")
MODEL_DIR = os.path.abspath("models/sentiment_pipeline")
REPLAY_PATH = Path("data/live_reviews_replay.jsonl")
REPLAY_COUNT = 500


def main():
    if not PARQUET_PATH.exists():
        raise FileNotFoundError(
            "data/all_beauty_parquet not found. Run lesson-03-mllib-sentiment/lesson3_mllib_sentiment.py first."
        )

    spark = (
        SparkSession.builder.appName("Lesson6TrainAndSave")
        .master("local[*]")
        .config("spark.driver.memory", "4g")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")

    # 1. Load Lesson 3 Parquet cache and match the exact feature definitions
    raw_df = spark.read.parquet(str(PARQUET_PATH))
    df = (
        raw_df.filter(F.col("rating").isin(1.0, 2.0, 4.0, 5.0))
        .withColumn(
            "label", F.when(F.col("rating") <= 2.0, F.lit(1.0)).otherwise(F.lit(0.0))
        )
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

    train, test = df.randomSplit([0.8, 0.2], seed=42)
    train.cache()
    test.cache()

    # 2. Same Pipeline stages as Lesson 3
    pipeline = Pipeline(
        stages=[
            RegexTokenizer(
                inputCol="full_text",
                outputCol="tokens",
                pattern=r"\W+",
                minTokenLength=2,
            ),
            StopWordsRemover(inputCol="tokens", outputCol="filtered_tokens"),
            CountVectorizer(
                inputCol="filtered_tokens",
                outputCol="raw_tf",
                vocabSize=15000,
                minDF=5.0,
            ),
            IDF(inputCol="raw_tf", outputCol="text_features", minDocFreq=5),
            VectorAssembler(
                inputCols=["text_features", "verified_num", "helpful_log"],
                outputCol="features",
            ),
            LogisticRegression(
                featuresCol="features", labelCol="label", maxIter=20, regParam=0.05
            ),
        ]
    )

    print("Training PipelineModel...")
    model = pipeline.fit(train)

    preds = model.transform(test)
    bc = BinaryClassificationEvaluator(
        labelCol="label", rawPredictionCol="rawPrediction"
    )
    auc_pr = bc.evaluate(preds, {bc.metricName: "areaUnderPR"})
    auc_roc = bc.evaluate(preds, {bc.metricName: "areaUnderROC"})
    print(f"Held-out Test Metrics -> AUC-ROC: {auc_roc:.4f} | PR-AUC: {auc_pr:.4f}")

    # 3. Save entire fitted PipelineModel to disk (for Structured Streaming to load)
    model.write().overwrite().save(MODEL_DIR)
    print(f"Saved PipelineModel -> {MODEL_DIR}")

    # 4. Export 500 random UNSEEN test reviews as JSONL for live Kafka replay (no 'label' field sent)
    sample_rows = (
        test.select("rating", "title", "text", "verified_purchase", "helpful_vote")
        .orderBy(F.rand(seed=7))
        .limit(REPLAY_COUNT)
        .collect()
    )
    REPLAY_PATH.parent.mkdir(parents=True, exist_ok=True)
    with REPLAY_PATH.open("w", encoding="utf-8") as f:
        for idx, row in enumerate(sample_rows, start=1):
            record = {
                "review_id": f"rev_{idx:05d}",
                "rating": float(row["rating"]),
                "title": row["title"] or "",
                "text": row["text"] or "",
                "verified_purchase": (
                    bool(row["verified_purchase"])
                    if row["verified_purchase"] is not None
                    else False
                ),
                "helpful_vote": (
                    int(row["helpful_vote"]) if row["helpful_vote"] is not None else 0
                ),
            }
            f.write(json.dumps(record) + "\n")

    print(f"Saved {len(sample_rows)} unseen replay reviews -> {REPLAY_PATH}")

    train.unpersist()
    test.unpersist()
    spark.stop()


if __name__ == "__main__":
    main()
