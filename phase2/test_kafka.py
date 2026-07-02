from kafka import KafkaConsumer, TopicPartition
import json

print("Starting test...")

consumer = KafkaConsumer(
    bootstrap_servers="localhost:9092",
    consumer_timeout_ms=10000,
    value_deserializer=lambda v: json.loads(v.decode("utf-8")),
)

tp = TopicPartition("secopsai-flows", 0)

consumer.assign([tp])

print("Beginning:", consumer.beginning_offsets([tp]))
print("End:", consumer.end_offsets([tp]))

consumer.seek(tp, 0)

msgs = consumer.poll(timeout_ms=15000)

print("RESULT:")
print(msgs)

consumer.close()