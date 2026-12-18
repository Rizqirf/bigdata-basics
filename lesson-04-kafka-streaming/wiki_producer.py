import json
import time
from confluent_kafka import Producer
from requests_sse import EventSource

TOPIC = "wiki-edits"
BOOTSTRAP = "localhost:9092"
URL = "https://stream.wikimedia.org/v2/stream/recentchange"
# Replace with your own contact email if you run this long-term
HEADERS = {"User-Agent": "MonashBigDataStudy/0.1 (local-student-project)"}

sent_count = 0


def on_delivery(err, msg):
    global sent_count
    if err is not None:
        print(f"[ERROR] {err}")
    else:
        sent_count += 1
        if sent_count % 20 == 1:
            key = msg.key().decode("utf-8") if msg.key() else None
            data = json.loads(msg.value().decode("utf-8"))
            snippet = (data.get("comment") or "")[:40].replace("\n", " ")
            print(
                f"[SENT #{sent_count}] p={msg.partition()} offset={msg.offset()} "
                f"wiki={key} | comment={snippet!r}"
            )


def main():
    producer = Producer({"bootstrap.servers": BOOTSTRAP})
    print(f"Streaming Wikimedia edits -> Kafka topic '{TOPIC}' (Ctrl+C to stop)...")

    try:
        while True:
            try:
                # Wikimedia closes SSE connections after ~15 minutes, so reconnect in a loop
                with EventSource(URL, headers=HEADERS) as stream:
                    for sse_event in stream:
                        if sse_event.type != "message" or not sse_event.data:
                            continue
                        try:
                            change = json.loads(sse_event.data)
                        except ValueError:
                            continue

                        # Skip Wikimedia's artificial health-check canary events
                        if change.get("meta", {}).get("domain") == "canary":
                            continue

                        wiki = change.get("wiki", "unknown")
                        payload = {
                            "wiki": wiki,
                            "title": change.get("title"),
                            "user": change.get("user"),
                            "bot": bool(change.get("bot", False)),
                            "type": change.get("type"),
                            "timestamp": change.get("timestamp"),
                            "comment": change.get("comment") or "",
                        }
                        producer.produce(
                            topic=TOPIC,
                            key=wiki.encode("utf-8"),
                            value=json.dumps(payload).encode("utf-8"),
                            callback=on_delivery,
                        )
                        producer.poll(0)
            except Exception as exc:
                print(f"[RECONNECT] Stream interrupted ({exc}); retrying in 3s...")
                time.sleep(3)
    except KeyboardInterrupt:
        print("\nStopping producer and flushing buffered events...")
    finally:
        producer.flush(timeout=10)


if __name__ == "__main__":
    main()
