"""Utility script to verify Kafka ticks throughput."""

from __future__ import annotations

import json
import logging
import pathlib
import time

import typer
import yaml
from kafka import KafkaConsumer

app = typer.Typer(help="Consume a Kafka topic and print basic stats.")


def load_config(config_path: pathlib.Path | None) -> dict:
    if not config_path:
        return {}
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    return yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}


def consume(topic: str, bootstrap_servers: str, min_messages: int, timeout: float) -> None:
    consumer = KafkaConsumer(
        topic,
        bootstrap_servers=bootstrap_servers,
        value_deserializer=lambda v: json.loads(v.decode("utf-8")),
        auto_offset_reset="earliest",
        enable_auto_commit=False,
        consumer_timeout_ms=1000,
    )
    count = 0
    start = time.time()
    last_payload: dict | None = None
    try:
        while count < min_messages and (time.time() - start) < timeout:
            for message in consumer:
                count += 1
                last_payload = message.value
                if count % 25 == 0:
                    logging.info(
                        "Consumed %s messages (latest seq=%s)",
                        count,
                        last_payload.get("sequence") if isinstance(last_payload, dict) else "n/a",
                    )
                if count >= min_messages:
                    break
        if last_payload:
            logging.info("Sample payload: %s", json.dumps(last_payload, indent=2)[:500])
        logging.info("Read %s messages in %.1fs", count, time.time() - start)
        if count < min_messages:
            logging.warning("Did not reach the requested %s messages before timeout", min_messages)
    finally:
        consumer.close()


@app.command()
def main(
    topic: str = typer.Option("ticks.raw", help="Kafka topic to consume"),
    bootstrap_servers: str | None = typer.Option(None, help="Kafka bootstrap servers"),
    min_messages: int = typer.Option(100, help="Stop after reading this many messages"),
    timeout: float = typer.Option(60.0, help="Maximum seconds to wait"),
    config_path: pathlib.Path | None = typer.Option(
        None,
        "--config",
        "-c",
        exists=True,
        file_okay=True,
        dir_okay=False,
        readable=True,
        help="Optional YAML config for defaults",
    ),
    log_level: str = typer.Option("INFO", help="Python logging level"),
) -> None:
    logging.basicConfig(
        level=getattr(logging, log_level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)s | %(message)s",
    )
    cfg = load_config(config_path)
    bootstrap = bootstrap_servers or cfg.get("kafka", {}).get("bootstrap_servers", "localhost:9092")

    logging.info("Consuming topic '%s' from %s", topic, bootstrap)
    consume(topic=topic, bootstrap_servers=bootstrap, min_messages=min_messages, timeout=timeout)


if __name__ == "__main__":
    app()
