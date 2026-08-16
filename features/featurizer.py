"""Kafka consumer that transforms raw ticks into engineered features."""

from __future__ import annotations

import json
import logging
import pathlib
import signal
import sys
import threading
from dataclasses import dataclass

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pyarrow as pa
import pyarrow.parquet as pq
import typer
from kafka import KafkaConsumer, KafkaProducer

from features.pipeline import TickFeaturePipeline, dict_to_tick


@dataclass
class FeaturizerConfig:
    bootstrap_servers: str
    raw_topic: str
    features_topic: str
    parquet_path: pathlib.Path | None
    flush_every: int = 100
    max_messages: int | None = None
    window_seconds: int = 60
    min_points: int = 5


class ParquetFeatureSink:
    def __init__(self, path: pathlib.Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._writer: pq.ParquetWriter | None = None

    def write(self, records: list[dict]) -> None:
        if not records:
            return
        table = pa.Table.from_pylist(records)
        if self._writer is None:
            self._writer = pq.ParquetWriter(self.path, table.schema, compression="snappy")
        self._writer.write_table(table)

    def close(self) -> None:
        if self._writer:
            self._writer.close()
            self._writer = None


class FeatureStreamer:
    def __init__(self, cfg: FeaturizerConfig) -> None:
        self.cfg = cfg
        self.pipeline = TickFeaturePipeline(
            window_seconds=cfg.window_seconds,
            min_points=cfg.min_points,
        )
        self.consumer = KafkaConsumer(
            cfg.raw_topic,
            bootstrap_servers=cfg.bootstrap_servers,
            value_deserializer=lambda v: json.loads(v.decode("utf-8")),
            auto_offset_reset="latest",
            enable_auto_commit=True,
        )
        self.producer = KafkaProducer(
            bootstrap_servers=cfg.bootstrap_servers,
            value_serializer=lambda v: json.dumps(v).encode("utf-8"),
            linger_ms=20,
        )
        self.sink = ParquetFeatureSink(cfg.parquet_path) if cfg.parquet_path else None
        self._stop_event = threading.Event()

    def stop(self) -> None:
        self._stop_event.set()

    def run(self) -> None:
        batch: list[dict] = []
        processed = 0
        try:
            for msg in self.consumer:
                tick = dict_to_tick(msg.value)
                feature = self.pipeline.ingest(tick)
                if not feature:
                    continue
                self.producer.send(self.cfg.features_topic, feature)
                batch.append(feature)
                processed += 1
                if self.sink and len(batch) >= self.cfg.flush_every:
                    self.sink.write(batch)
                    batch.clear()
                if self.cfg.max_messages and processed >= self.cfg.max_messages:
                    logging.info("Reached max messages=%s; stopping", self.cfg.max_messages)
                    break
                if self._stop_event.is_set():
                    break
        finally:
            if batch and self.sink:
                self.sink.write(batch)
            if self.sink:
                self.sink.close()
            self.consumer.close()
            self.producer.flush()
            self.producer.close()


app = typer.Typer(help="Consume ticks.raw and emit engineered features.")


def install_signal_handlers(streamer: FeatureStreamer) -> None:
    def _handler(*_: object) -> None:
        logging.info("Signal received; shutting down featurizer")
        streamer.stop()

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            signal.signal(sig, _handler)
        except ValueError:
            pass


@app.command()
def main(
    bootstrap_servers: str = typer.Option("localhost:9092", help="Kafka bootstrap servers"),
    raw_topic: str = typer.Option("ticks.raw", help="Source Kafka topic"),
    features_topic: str = typer.Option("ticks.features", help="Destination Kafka topic"),
    parquet_path: pathlib.Path | None = typer.Option(
        pathlib.Path("data/processed/features.parquet"),
        help="Path to append features as Parquet",
    ),
    flush_every: int = typer.Option(200, help="Number of feature rows per Parquet flush"),
    window_seconds: int = typer.Option(60, help="Rolling window size in seconds"),
    min_points: int = typer.Option(5, help="Minimum ticks before emitting features"),
    max_messages: int | None = typer.Option(None, help="Stop after processing N feature rows"),
    log_level: str = typer.Option("INFO", help="Python logging level"),
) -> None:
    logging.basicConfig(
        level=getattr(logging, log_level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)s | %(message)s",
    )

    cfg = FeaturizerConfig(
        bootstrap_servers=bootstrap_servers,
        raw_topic=raw_topic,
        features_topic=features_topic,
        parquet_path=parquet_path,
        flush_every=flush_every,
        max_messages=max_messages,
        window_seconds=window_seconds,
        min_points=min_points,
    )

    streamer = FeatureStreamer(cfg)
    install_signal_handlers(streamer)
    streamer.run()


if __name__ == "__main__":
    app()
