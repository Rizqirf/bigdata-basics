import json
from confluent_kafka import Consumer, KafkaError, KafkaException

TOPIC = "wiki-alerts"
BOOTSTRAP = "localhost:9092"


def main():
    consumer = Consumer(
        {
            "bootstrap.servers": BOOTSTRAP,
            "group.id": "wiki-alert-monitor",
            "auto.offset.reset": "earliest",
        }
    )
    consumer.subscribe([TOPIC])
    # In-memory dedup for at-least-once replay safety (use Redis/DB in production)
    seen = set()
    print(f"Listening for spike alerts on '{TOPIC}' (Ctrl+C to stop)...")

    try:
        while True:
            msg = consumer.poll(timeout=1.0)
            if msg is None:
                continue
            if msg.error():
                if msg.error().code() == KafkaError._PARTITION_EOF:
                    continue
                raise KafkaException(msg.error())

            alert = json.loads(msg.value().decode("utf-8"))
            dedup_key = (alert["wiki"], alert["window_start"])
            if dedup_key in seen:
                continue
            seen.add(dedup_key)

            print(
                f"[ALERT] p={msg.partition()} | {alert['wiki']:<14} | "
                f"{alert['window_start']} -> {alert['window_end']} | "
                f"total={alert['edit_count']} (human={alert['human_edits']}, bot={alert['bot_edits']})"
            )
    except KeyboardInterrupt:
        print("\nStopping alert consumer...")
    finally:
        consumer.close()


if __name__ == "__main__":
    main()
