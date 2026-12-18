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
