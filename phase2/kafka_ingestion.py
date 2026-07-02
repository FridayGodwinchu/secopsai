"""
SecOpsAI — Phase 2, Step 2
Kafka producer: reads CICIDS2017 CSV rows and publishes to Kafka topic.
Kafka consumer: reads batches and returns a validated DataFrame.

If you are using Redis Streams instead of Kafka, see redis_ingestion.py.

Requirements:
    pip install kafka-python pandas

Run producer: python kafka_ingestion.py --mode produce
Run consumer: python kafka_ingestion.py --mode consume
"""

import argparse
import json
import hashlib
import time
import pandas as pd
from pathlib import Path

# ── Config ──────────────────────────────────────────────────────────────────

KAFKA_BROKER = "localhost:9092"
TOPIC_NAME   = "secopsai-flows"
DATA_DIR     = Path("data/raw")
BATCH_SIZE   = 50        # rows per Kafka message batch
MAX_ROWS     = 5_000     # cap for dev/testing; set None for full dataset


# ── Column normalisation ─────────────────────────────────────────────────────
# CICIDS2017 column names have leading spaces — strip them on load

def load_cicids_csv(path: Path, max_rows=None) -> pd.DataFrame:
    """Load a CICIDS2017 CSV file, normalise column names, drop NaN/Inf."""
    df = pd.read_csv(
        path,
        nrows=max_rows,
        low_memory=False,
        encoding="latin1"
    )
    df.columns = df.columns.str.strip()
    df = df.replace([float("inf"), float("-inf")], pd.NA)
    df = df.dropna()
    df["source_file"] = path.name
    return df

# ── Tamper-evident batch hashing ─────────────────────────────────────────────

def hash_batch(records: list) -> str:
    """SHA-256 hash of a serialised batch — for integrity logging."""
    payload = json.dumps(records, sort_keys=True).encode()
    return hashlib.sha256(payload).hexdigest()


# ── Kafka producer ────────────────────────────────────────────────────────────

def produce(csv_files: list):
    """
    Reads CSV files and publishes rows in batches to Kafka.
    Each message contains:
        - 'batch_id'   : sequential counter
        - 'records'    : list of row dicts
        - 'batch_hash' : SHA-256 of records for integrity check
        - 'timestamp'  : unix epoch
    """
    try:
        from kafka import KafkaProducer
    except ImportError:
        print("kafka-python not installed. Run: pip install kafka-python")
        return

    producer = KafkaProducer(
        bootstrap_servers=KAFKA_BROKER,
        value_serializer=lambda v: json.dumps(v).encode("utf-8"),
        acks="all",                # wait for all replicas — durability
        retries=3,
    )

    batch_id = 0
    total_sent = 0

    for csv_path in csv_files:
        print(f"\n[PRODUCER] Loading {csv_path.name}")
        df = load_cicids_csv(csv_path, max_rows=MAX_ROWS)
        print(f"  Rows: {len(df):,}")

        records_buffer = []
        for _, row in df.iterrows():
            records_buffer.append(row.to_dict())

            if len(records_buffer) >= BATCH_SIZE:
                batch_hash = hash_batch(records_buffer)
                message = {
                    "batch_id":   batch_id,
                    "records":    records_buffer,
                    "batch_hash": batch_hash,
                    "timestamp":  time.time(),
                }
                producer.send(TOPIC_NAME, value=message)
                print(f"  Sent batch {batch_id} ({len(records_buffer)} rows) hash={batch_hash[:12]}...")
                total_sent += len(records_buffer)
                records_buffer = []
                batch_id += 1

        # Send any remaining rows
        if records_buffer:
            batch_hash = hash_batch(records_buffer)
            message = {
                "batch_id":   batch_id,
                "records":    records_buffer,
                "batch_hash": batch_hash,
                "timestamp":  time.time(),
            }
            producer.send(TOPIC_NAME, value=message)
            total_sent += len(records_buffer)
            batch_id += 1

    producer.flush()
    print(f"\n[PRODUCER] Done. Total rows sent: {total_sent:,} in {batch_id} batches")


# ── Kafka consumer ────────────────────────────────────────────────────────────

def consume(max_batches=10) -> pd.DataFrame:
    """
    Reads batches from Kafka topic.
    Verifies batch_hash on each message — rejects tampered batches.
    Returns a clean DataFrame.
    """
    try:
        from kafka import KafkaConsumer
    except ImportError:
        print("kafka-python not installed. Run: pip install kafka-python")
        return pd.DataFrame()

    from kafka import KafkaConsumer, TopicPartition

    consumer = KafkaConsumer(
       bootstrap_servers=KAFKA_BROKER,
       value_deserializer=lambda v: json.loads(v.decode("utf-8")),
       consumer_timeout_ms=10000,
    )

    tp = TopicPartition(TOPIC_NAME, 0)

    consumer.assign([tp])
    consumer.seek_to_beginning(tp)

    print("Consumer created")
    print("Manual assignment:", consumer.assignment())

    print("Beginning:", consumer.beginning_offsets([tp]))
    print("End:", consumer.end_offsets([tp]))
    print("Position:", consumer.position(tp))

    all_records = []
    batches_read = 0
    rejected = 0

    print(f"\n[CONSUMER] Listening to topic: {TOPIC_NAME}")

    while True:
       records = consumer.poll(timeout_ms=5000)

       if not records:
           break

       for tp_key, msgs in records.items():

           for msg in msgs:
               batch = msg.value

               records_list = batch.get("records", [])
               batch_hash = batch.get("batch_hash", "")
               batch_id = batch.get("batch_id", -1)

               computed_hash = hash_batch(records_list)

               if computed_hash != batch_hash:
                   print(f"  [REJECT] Batch {batch_id} hash mismatch")
                   rejected += 1
                   continue

               all_records.extend(records_list)
               batches_read += 1

               print(
                   f"  Received batch {batch_id} "
                   f"({len(records_list)} rows) hash OK"
               )

               if max_batches and batches_read >= max_batches:
                   consumer.close()

                   print(
                       f"\n[CONSUMER] Done. "
                       f"Batches: {batches_read} accepted, "
                       f"{rejected} rejected"
                   )

                   df = pd.DataFrame(all_records)
                   print(f"[CONSUMER] DataFrame shape: {df.shape}")

                   return df

    consumer.close()

    print(f"\n[CONSUMER] Done. Batches: {batches_read} accepted, {rejected} rejected")

    if not all_records:
        return pd.DataFrame()

    df = pd.DataFrame(all_records)
    print(f"[CONSUMER] DataFrame shape: {df.shape}")
    return df


# ── Redis Streams fallback ────────────────────────────────────────────────────
# Use this if Kafka is not available in your environment

def produce_redis(csv_files: list):
    """Publishes rows to a Redis Stream as an alternative to Kafka."""
    try:
        import redis
    except ImportError:
        print("redis not installed. Run: pip install redis")
        return

    r = redis.Redis(host="localhost", port=6379, decode_responses=True)
    stream_name = "secopsai:flows"
    total = 0

    for csv_path in csv_files:
        print(f"\n[REDIS] Loading {csv_path.name}")
        df = load_cicids_csv(csv_path, max_rows=MAX_ROWS)

        for _, row in df.iterrows():
            record = {k: str(v) for k, v in row.to_dict().items()}
            record["batch_hash"] = hash_batch([row.to_dict()])
            r.xadd(stream_name, record, maxlen=100_000)
            total += 1

    print(f"[REDIS] Done. Total rows sent: {total:,}")


# ── CLI entry point ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SecOpsAI Kafka ingestion")
    parser.add_argument("--mode", choices=["produce", "consume", "redis"], required=True)
    args = parser.parse_args()

    csv_files = sorted(DATA_DIR.glob("*.csv"))
    if not csv_files:
        print(f"No CSV files found in {DATA_DIR}. Run download_dataset.py first.")
        exit(1)

    if args.mode == "produce":
        produce(csv_files)
    elif args.mode == "consume":
        df = consume()
        print(df.head())
    elif args.mode == "redis":
        produce_redis(csv_files)
