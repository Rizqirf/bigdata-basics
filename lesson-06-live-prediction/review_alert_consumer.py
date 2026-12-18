import json
from confluent_kafka import Consumer, KafkaError, KafkaException

TOPIC = "review-alerts"
BOOTSTRAP = "localhost:9092"


def main():
    consumer = Consumer(
        {
            "bootstrap.servers": BOOTSTRAP,
            "group.id": "review-alert-monitor",
            "auto.offset.reset": "earliest",
        }
    )
    consumer.subscribe([TOPIC])
    seen_ids = set()
    print(
        f"Listening for high-confidence negative review alerts on '{TOPIC}' (Ctrl+C to stop)..."
    )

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
            rid = alert["review_id"]
            if rid in seen_ids:
                continue
            seen_ids.add(rid)

            flag = "TRUE NEG" if alert["rating"] <= 2.0 else "FALSE ALARM"
            print(
                f"[ALERT] {rid} | p_neg={alert['p_negative']:.2f} | "
                f"actual_rating={alert['rating']:.0f} ({flag}) | {alert['snippet']}"
            )
    except KeyboardInterrupt:
        print("\nStopping alert consumer...")
    finally:
        consumer.close()


if __name__ == "__main__":
    main()
