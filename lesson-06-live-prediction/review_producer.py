import json
import time
from pathlib import Path
from confluent_kafka import Producer

TOPIC = "live-reviews"
BOOTSTRAP = "localhost:9092"
REPLAY_PATH = Path("data/live_reviews_replay.jsonl")
INTERVAL_SECONDS = 0.5  # ~2 reviews/sec; lower for higher throughput


def on_delivery(err, msg):
    if err is not None:
        print(f"[ERROR] {err}")


def main():
    if not REPLAY_PATH.exists():
        raise FileNotFoundError(
            "data/live_reviews_replay.jsonl not found. Run train_and_save_model.py first."
        )

    producer = Producer({"bootstrap.servers": BOOTSTRAP})
    with REPLAY_PATH.open("r", encoding="utf-8") as f:
        reviews = [json.loads(line) for line in f if line.strip()]

    print(
        f"Streaming {len(reviews)} unseen reviews -> Kafka '{TOPIC}' (~{1 / INTERVAL_SECONDS:.1f}/sec)..."
    )
    try:
        for i, review in enumerate(reviews, start=1):
            review["ingested_ts"] = int(time.time())
            producer.produce(
                topic=TOPIC,
                key=review["review_id"].encode("utf-8"),
                value=json.dumps(review).encode("utf-8"),
                callback=on_delivery,
            )
            producer.poll(0)
            if i % 10 == 0 or i == 1:
                snippet = (review["title"] or review["text"])[:45].replace("\n", " ")
                print(
                    f"[SENT {i:>3}/{len(reviews)}] {review['review_id']} rating={review['rating']} | {snippet!r}"
                )
            time.sleep(INTERVAL_SECONDS)
    except KeyboardInterrupt:
        print("\nStopping producer...")
    finally:
        producer.flush(timeout=10)
        print("Done flushing messages.")


if __name__ == "__main__":
    main()
