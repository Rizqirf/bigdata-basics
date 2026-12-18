# Big Data Foundations — PySpark & Apache Kafka

Hands-on progression covering Apache Spark (DataFrames, partitioning, MLlib Pipelines, Structured Streaming) and Apache Kafka 4.x (KRaft mode, no ZooKeeper), built locally on macOS (Apple Silicon).

## Repository Layout

- `lesson-01-files-and-joins/` — CSV vs. Parquet storage, `SortMergeJoin` vs. `BroadcastHashJoin`, Spark UI inspection
- `lesson-02-nyc-partitioning/` — Cleaning ~3.5M real NYC Yellow Taxi trips, two-phase-safe aggregations, `repartition()` vs. `partitionBy()`, partition pruning
- `lesson-03-mllib-sentiment/` — Scalable sentiment classification on Amazon Reviews 2023 (`All_Beauty`) using Spark MLlib TF-IDF + metadata `Pipeline`
- `lesson-04-kafka-streaming/` — Wikimedia live SSE producer (`wiki_producer.py`) + PySpark Structured Streaming sliding window & watermarking (`lesson4_spark_streaming.py`)
- `lesson-05-alerts-and-parquet/` — Multi-sink `append` + `foreachBatch` pipeline writing finalized 1-minute windows to Parquet and edit-spike alerts to Kafka (`wiki-alerts`), plus idempotent Python consumer (`alert_consumer.py`)

## Prerequisites

- **Java 17, 21, or 25** (required for PySpark 4.x)
- **Python 3.11+**
- **Docker Desktop** (for Kafka 4.4.0 in Lessons 4–5)

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

For Lessons 4–5, create a local `.env` with a generated KRaft cluster UUID and start Kafka:

```bash
echo "CLUSTER_ID=$(docker run --rm apache/kafka:4.4.0 /opt/kafka/bin/kafka-storage.sh random-uuid)" > .env
docker compose up -d
```

Create the Kafka topics:

```bash
docker exec kafka /opt/kafka/bin/kafka-topics.sh --bootstrap-server localhost:9092 --create --if-not-exists --topic wiki-edits --partitions 3 --replication-factor 1
docker exec kafka /opt/kafka/bin/kafka-topics.sh --bootstrap-server localhost:9092 --create --if-not-exists --topic wiki-alerts --partitions 3 --replication-factor 1
```

## Datasets (Downloaded Locally, Not Committed)

- **Lesson 2 (NYC TLC Yellow Taxi Jan 2025 + Zone Lookup):**
  ```bash
  mkdir -p data
  curl -L -o data/yellow_tripdata_2025-01.parquet [https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2025-01.parquet](https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2025-01.parquet)
  curl -L -o data/taxi_zone_lookup.csv [https://d37ci6vzurychx.cloudfront.net/misc/taxi_zone_lookup.csv](https://d37ci6vzurychx.cloudfront.net/misc/taxi_zone_lookup.csv)
  ```
- **Lesson 3 (Amazon Reviews 2023 — All Beauty):**
  ```bash
  curl -L -o data/All_Beauty.jsonl.gz [https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw/review_categories/All_Beauty.jsonl.gz](https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw/review_categories/All_Beauty.jsonl.gz)
  ```

## Running the Lessons

Always run commands from the **repository root** so shared `data/`, `checkpoints/`, and output paths resolve consistently:

```bash
# Lesson 1: CSV vs Parquet & join plans
python3 lesson-01-files-and-joins/lesson1_files_and_joins.py

# Lesson 2: NYC Taxi partitioning & pruning
python3 lesson-02-nyc-partitioning/lesson2_nyc_partitioning.py

# Lesson 3: MLlib TF-IDF sentiment classifier
python3 lesson-03-mllib-sentiment/lesson3_mllib_sentiment.py

# Lesson 4: Live streaming console monitor (2 terminals)
python3 lesson-04-kafka-streaming/wiki_producer.py
python3 lesson-04-kafka-streaming/lesson4_spark_streaming.py

# Lesson 5: Multi-sink Parquet archive + Kafka alerts (3 terminals)
python3 lesson-04-kafka-streaming/wiki_producer.py
python3 lesson-05-alerts-and-parquet/alert_consumer.py
python3 lesson-05-alerts-and-parquet/lesson5_alerts_and_parquet.py
```

## Clean Shutdown

```bash
docker compose down      # Keeps Kafka data volume
docker compose down -v   # Wipes Kafka data volume
```

## Lesson 6 — Live Prediction & Domain Shift Experiment

Combines the **Lesson 3** Spark MLlib sentiment pipeline (`CountVectorizer` + `IDF` + `LogisticRegression` trained on Amazon Reviews 2023 `All_Beauty`) with **Lessons 4–5** Kafka 4.x KRaft + PySpark Structured Streaming to serve real-time predictions and test out-of-domain robustness.

### Files (`lesson-06-live-prediction/`)

- `train_and_save_model.py` — Fits and saves the full `PipelineModel` to `models/sentiment_pipeline/` (keeping training-serving preprocessing identical) and exports 500 unseen held-out test reviews to `data/live_reviews_replay.jsonl`
- `review_producer.py` — Replays unseen test reviews into Kafka topic `live-reviews` (~2 reviews/sec)
- `lesson6_live_prediction.py` — Loads the saved `PipelineModel`, scores live reviews, archives results to `out_live_predictions/`, and emits high-confidence negative alerts (`p_negative >= 0.60`) to `review-alerts`
- `review_alert_consumer.py` — Idempotent consumer that flags true negatives vs. false alarms in real time
- `lesson6_wiki_domain_shift.py` — Reuses the unchanged Amazon `PipelineModel` on live Wikimedia edit comments (`wiki-edits`, requiring the updated `lesson-04-kafka-streaming/wiki_producer.py`) to measure vocabulary and metadata shift

### Domain Shift Setup (Amazon Reviews → Wikipedia Edit Comments)

1. **Vocabulary shift:** MediaWiki edit summaries contain markup (`/* References */`), abbreviations (`rv`, `wp:npov`, `cat`), and (when `ENWIKI_ONLY = False`) non-English tokens absent from beauty product reviews, raising the Out-of-Vocabulary (OOV) rate.
2. **Metadata shift:** Wikipedia edits lack `verified_purchase` and `helpful_vote`, so `verified_num` and `helpful_log` are forced to `0.0`, pulling predictions toward the unverified/zero-vote prior.
3. **Spurious triggers:** Neutral editorial words (`removed`, `missing`, `wrong`, `broken`, `reverted`) carry negative weights learned from angry product reviews.

### Running Lesson 6

```bash
# Create Lesson 6 Kafka topics (with Kafka running via docker compose up -d)
docker exec kafka /opt/kafka/bin/kafka-topics.sh --bootstrap-server localhost:9092 --create --if-not-exists --topic live-reviews --partitions 3 --replication-factor 1
docker exec kafka /opt/kafka/bin/kafka-topics.sh --bootstrap-server localhost:9092 --create --if-not-exists --topic review-alerts --partitions 3 --replication-factor 1

# 1. Train and save the pipeline once
python3 lesson-06-live-prediction/train_and_save_model.py

# 2. In-domain live prediction (3 terminals)
python3 lesson-06-live-prediction/review_alert_consumer.py
python3 lesson-06-live-prediction/lesson6_live_prediction.py
python3 lesson-06-live-prediction/review_producer.py

# 3. Domain-shift stream on live Wikipedia comments (2 terminals)
python3 lesson-04-kafka-streaming/wiki_producer.py
python3 lesson-06-live-prediction/lesson6_wiki_domain_shift.py
```

### Results Summary

| Dataset                                          | `n` | Mean `p_neg` | Median `p_neg` | Flagged Neg (`pred_neg = 1`) | Alert Rate (`p_neg >= 0.60`) | Avg Batch OOV / Notes                                          |
| :----------------------------------------------- | :-: | :----------: | :------------: | :--------------------------: | :--------------------------: | :------------------------------------------------------------- |
| Amazon Reviews (`All_Beauty`, in-domain)         | 305 |    0.244     |     0.095      |         20.7% (~63)          |         16.7% (~51)          | Baseline held-out replay                                       |
| Wikipedia Edits (`enwiki`, shifted)              | 284 |    0.283     |     0.269      |          4.6% (~13)          |          3.5% (~10)          | TBD (add `avg_OOV` & top spurious triggers from terminal logs) |
| Wikipedia Edits (all wikis, `ENWIKI_ONLY=False`) | TBD |     TBD      |      TBD       |             TBD              |             TBD              | Optional multilingual run                                      |

### Distribution Spread & Shift Calculations (`Amazon` → `enwiki`)

| Metric                                  | Amazon Reviews (`n = 305`) | Wikipedia Edits (`n = 284`) | Shift                          |
| :-------------------------------------- | :------------------------: | :-------------------------: | :----------------------------- |
| Mean `p_neg`                            |           0.244            |            0.283            | +0.039 (+16.0%)                |
| Median `p_neg` (`p50`)                  |           0.095            |            0.269            | +0.174 (2.8× higher)           |
| Mean − Median (skew gap)                |           0.149            |            0.014            | −0.135 (10.6× narrower)        |
| SD                                      |           0.298            |            0.118            | −0.180 (−60.4%, 2.5× narrower) |
| `p10` (positive tail)                   |           0.017            |            0.159            | +0.142 (9.4× higher)           |
| `p90` (negative tail)                   |           0.816            |            0.400            | −0.416 (−51.0%)                |
| `p90 − p10` (middle 80% span)           |           0.799            |            0.241            | −0.558 (−69.8%, 3.3× narrower) |
| Flagged Neg (`pred_neg = 1`, `>= 0.50`) |        20.7% (~63)         |         4.6% (~13)          | −16.1 pp (4.5× lower)          |
| Alert Rate (`p_neg >= 0.60`)            |        16.7% (~51)         |         3.5% (~10)          | −13.2 pp (4.8× lower)          |

_Raw counts in parentheses are rounded estimates computed from the reported percentages and sample sizes (`n = 305`, `n = 284`). Assumed `enwiki` from default `ENWIKI_ONLY = True`._

### Key Takeaways & Production Mitigations

- **Abstain on high OOV%:** Suppress alerts when the fraction of unseen tokens crosses a threshold instead of trusting the fallback prior.
- **Monitor drift continuously:** Track rolling `mean_p_neg`, OOV rate, and alert rate as early warning signals when no ground-truth labels exist at inference time.
- **Adapt representations:** Static TF-IDF pipelines are brittle across domains; pretrained/domain-adapted NLP models handle jargon and context far better (bridging into NLP coursework).
