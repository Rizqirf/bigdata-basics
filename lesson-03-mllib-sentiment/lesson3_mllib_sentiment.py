import os
import sys
from pathlib import Path

os.environ["PYSPARK_PYTHON"] = sys.executable
os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable

from pyspark.ml import Pipeline
from pyspark.ml.classification import LogisticRegression
from pyspark.ml.evaluation import (
    BinaryClassificationEvaluator,
    MulticlassClassificationEvaluator,
)
from pyspark.ml.feature import (
    CountVectorizer,
    IDF,
    RegexTokenizer,
    StopWordsRemover,
    VectorAssembler,
)
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

spark = (
    SparkSession.builder.appName("Lesson3MLlibSentiment")
    .master("local[*]")
    .config("spark.driver.memory", "4g")
    .getOrCreate()
)
spark.sparkContext.setLogLevel("WARN")

raw_gz = "data/All_Beauty.jsonl.gz"
pq_path = Path("data/all_beauty_parquet")

# 1. Convert non-splittable .jsonl.gz -> 4-partition Parquet once
if not pq_path.exists():
    print("First run: converting All_Beauty.jsonl.gz to Parquet...")
    raw_json = spark.read.json(raw_gz)
    print(f"Raw .jsonl.gz partitions: {raw_json.rdd.getNumPartitions()}")
    (
        raw_json.select("rating", "title", "text", "verified_purchase", "helpful_vote")
        .repartition(4)
        .write.mode("overwrite")
        .parquet(str(pq_path))
    )

raw_df = spark.read.parquet(str(pq_path))
print(f"Total reviews loaded from Parquet: {raw_df.count():,}")

# 2. Label 1-2 stars as 1.0 (negative/flagged), 4-5 stars as 0.0 (positive); drop 3-star neutral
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
    .select("label", "full_text", "verified_num", "helpful_log")
)

print("\n--- Class Distribution (1.0 = negative 1-2 star, 0.0 = positive 4-5 star) ---")
df.groupBy("label").count().orderBy("label").show()

# 3. Split and cache (iterative algorithms re-scan train every epoch)
train, test = df.randomSplit([0.8, 0.2], seed=42)
train.cache()
test.cache()
print(f"Train rows: {train.count():,} | Test rows: {test.count():,}")

# 4. Build MLlib Pipeline: text TF-IDF + structured metadata -> Logistic Regression
tokenizer = RegexTokenizer(
    inputCol="full_text", outputCol="tokens", pattern=r"\W+", minTokenLength=2
)
remover = StopWordsRemover(inputCol="tokens", outputCol="filtered_tokens")
cv = CountVectorizer(
    inputCol="filtered_tokens", outputCol="raw_tf", vocabSize=15000, minDF=5.0
)
idf = IDF(inputCol="raw_tf", outputCol="text_features", minDocFreq=5)
assembler = VectorAssembler(
    inputCols=["text_features", "verified_num", "helpful_log"],
    outputCol="features",
)
lr = LogisticRegression(
    featuresCol="features", labelCol="label", maxIter=20, regParam=0.05
)

pipeline = Pipeline(stages=[tokenizer, remover, cv, idf, assembler, lr])

print("\nTraining pipeline...")
model = pipeline.fit(train)

# 5. Evaluate on held-out test set
preds = model.transform(test).cache()

mc = MulticlassClassificationEvaluator(labelCol="label", predictionCol="prediction")
bc = BinaryClassificationEvaluator(labelCol="label", rawPredictionCol="rawPrediction")

accuracy = mc.evaluate(preds, {mc.metricName: "accuracy"})
neg_prec = mc.evaluate(preds, {mc.metricName: "precisionByLabel", mc.metricLabel: 1.0})
neg_rec = mc.evaluate(preds, {mc.metricName: "recallByLabel", mc.metricLabel: 1.0})
neg_f1 = mc.evaluate(preds, {mc.metricName: "fMeasureByLabel", mc.metricLabel: 1.0})
auc_roc = bc.evaluate(preds, {bc.metricName: "areaUnderROC"})
auc_pr = bc.evaluate(preds, {bc.metricName: "areaUnderPR"})

print("\n--- Test Set Metrics (focus on minority negative class = 1.0) ---")
print(f"Accuracy (misleading on imbalanced data): {accuracy:.4f}")
print(f"Negative Precision (label=1.0):           {neg_prec:.4f}")
print(f"Negative Recall    (label=1.0):           {neg_rec:.4f}")
print(f"Negative F1        (label=1.0):           {neg_f1:.4f}")
print(f"AUC-ROC:                                  {auc_roc:.4f}")
print(f"PR-AUC (areaUnderPR):                     {auc_pr:.4f}")

print("\n--- Confusion Matrix ---")
preds.groupBy("label", "prediction").count().orderBy("label", "prediction").show()

# 6. Inspect learned NLP signal: top words for negative vs positive reviews
cv_model = model.stages[2]
lr_model = model.stages[-1]
vocab = cv_model.vocabulary
text_coefs = lr_model.coefficients.toArray()[: len(vocab)]
word_weights = sorted(zip(vocab, text_coefs), key=lambda x: x[1], reverse=True)

print("\nTop 10 words predicting NEGATIVE (1-2 star) reviews:")
for word, w in word_weights[:10]:
    print(f"  {word:<18} {w:+.3f}")

print("\nTop 10 words predicting POSITIVE (4-5 star) reviews:")
for word, w in reversed(word_weights[-10:]):
    print(f"  {word:<18} {w:+.3f}")

train.unpersist()
test.unpersist()
preds.unpersist()
spark.stop()
