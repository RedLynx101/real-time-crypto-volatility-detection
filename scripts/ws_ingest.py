"""Streaming Coinbase Advanced Trade ticks into Kafka."""

from __future__ import annotations

import asyncio
import json
import logging
import pathlib
import re
import signal
import time
from collections.abc import Iterable
from dataclasses import dataclass, field

import typer
import websockets
import yaml
from kafka import KafkaProducer

app = typer.Typer(help="Stream Coinbase ticks into Kafka and optional NDJSON mirrors.")
PAIR_PATTERN = re.compile(r"^[A-Z0-9]{2,12}-[A-Z0-9]{2,12}$")


@dataclass
class CoinbaseRuntime:
    pairs: Iterable[str]
    minutes: int
    mirror_dir: pathlib.Path
    kafka_bootstrap: str
    kafka_topic: str
    ws_url: str
    heartbeat_sec: int = 20
    reconnect_backoff_sec: int = 5
    enable_mirror: bool = True
    extra_headers: dict[str, str] = field(default_factory=dict)


class NDJSONMirror:
    def __init__(self, directory: pathlib.Path, product_ids: Iterable[str]) -> None:
        self.directory = directory
        self.directory.mkdir(parents=True, exist_ok=True)
        timestamp = time.strftime("%Y%m%d-%H%M%S")
        pairs_slug = "_".join(p.replace("-", "").lower() for p in product_ids)
        self.path = self.directory / f"ticks_{pairs_slug}_{timestamp}.ndjson"
        self.handle = self.path.open("w", encoding="utf-8")

    def write(self, payload: dict) -> None:
        json.dump(payload, self.handle)
        self.handle.write("\n")
        self.handle.flush()

    def close(self) -> None:
        try:
            self.handle.close()
        except Exception:  # pragma: no cover - best effort cleanup
            pass


def load_config(config_path: pathlib.Path | None) -> dict:
    if not config_path:
        return {}
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    with config_path.open("r", encoding="utf-8") as fp:
        return yaml.safe_load(fp) or {}


def make_producer(bootstrap: str) -> KafkaProducer:
    return KafkaProducer(
        bootstrap_servers=bootstrap,
        linger_ms=50,
        batch_size=64_000,
        value_serializer=lambda v: json.dumps(v).encode("utf-8"),
        compression_type="gzip",
        retries=5,
        acks="all",
    )


def _build_subscribe_message(pairs: Iterable[str]) -> str:
    return json.dumps(
        {
            "type": "subscribe",
            "channel": "ticker",
            "product_ids": list(pairs),
        }
    )


def _format_duration(seconds: float) -> str:
    seconds = max(0, int(seconds))
    hours, rem = divmod(seconds, 3600)
    minutes, secs = divmod(rem, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


async def _consume_once(
    runtime: CoinbaseRuntime,
    producer: KafkaProducer,
) -> None:
    subscribe_message = _build_subscribe_message(runtime.pairs)
    mirror = NDJSONMirror(runtime.mirror_dir, runtime.pairs) if runtime.enable_mirror else None
    deadline = time.monotonic() + runtime.minutes * 60
    start_time = time.monotonic()
    processed = 0
    last_report = start_time

    connect_kwargs = {
        "ping_interval": runtime.heartbeat_sec,
        "open_timeout": 20,
        "close_timeout": 10,
        "max_size": 1_000_000,
        "max_queue": 2048,
    }
    if runtime.extra_headers:
        connect_kwargs["additional_headers"] = runtime.extra_headers

    try:
        async with websockets.connect(
            runtime.ws_url,
            **connect_kwargs,
        ) as ws:
            await ws.send(subscribe_message)
            logging.info("Subscribed to %s", ", ".join(runtime.pairs))
            while time.monotonic() < deadline:
                try:
                    raw = await asyncio.wait_for(ws.recv(), timeout=runtime.heartbeat_sec + 5)
                except TimeoutError:
                    await ws.ping()
                    continue
                try:
                    payload = json.loads(raw)
                except (json.JSONDecodeError, TypeError):
                    logging.warning("Ignoring a non-JSON WebSocket message")
                    continue
                if not isinstance(payload, dict):
                    logging.warning("Ignoring a WebSocket message that is not an object")
                    continue
                if payload.get("channel") != "ticker":
                    continue
                payload["ingested_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
                producer.send(runtime.kafka_topic, payload)
                processed += 1
                if mirror:
                    mirror.write(payload)

                now = time.monotonic()
                if now - last_report >= 60:
                    elapsed = now - start_time
                    remaining = max(0.0, deadline - now)
                    pct = min(100.0, (elapsed / max(1.0, runtime.minutes * 60)) * 100)
                    logging.info(
                        "Progress | ticks=%s | elapsed=%s | remaining=%s | %.1f%% complete",
                        processed,
                        _format_duration(elapsed),
                        _format_duration(remaining),
                        pct,
                    )
                    last_report = now
    finally:
        if mirror:
            mirror.close()


async def stream_ticks(runtime: CoinbaseRuntime) -> None:
    producer = make_producer(runtime.kafka_bootstrap)
    while True:
        try:
            await _consume_once(runtime, producer)
            break
        except Exception:
            logging.exception("WebSocket / Kafka error, retrying in %ss", runtime.reconnect_backoff_sec)
            await asyncio.sleep(runtime.reconnect_backoff_sec)
        finally:
            producer.flush()
    producer.close()


def setup_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )


def install_signal_handlers(loop: asyncio.AbstractEventLoop) -> None:
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, loop.stop)
        except NotImplementedError:
            pass


@app.command()
def main(
    pair: list[str] = typer.Option(
        ["BTC-USD"], "--pair", help="Trading pair(s) to subscribe to"
    ),
    minutes: int = typer.Option(15, help="How long to run before exiting"),
    config_path: pathlib.Path | None = typer.Option(
        None, "--config", "-c", exists=True, file_okay=True, dir_okay=False,
    ),
    mirror_dir: pathlib.Path = typer.Option(pathlib.Path("data/raw"), help="NDJSON mirror directory"),
    mirror: bool = typer.Option(True, "--mirror/--no-mirror", help="Toggle disk mirroring"),
    kafka_bootstrap: str | None = typer.Option(None, help="Kafka bootstrap servers"),
    kafka_topic: str | None = typer.Option("ticks.raw", help="Kafka topic for incoming ticks"),
    ws_url: str | None = typer.Option("wss://advanced-trade-ws.coinbase.com", help="Coinbase WS URL"),
    log_level: str = typer.Option("INFO", help="Python logging level"),
) -> None:
    setup_logging(log_level)
    if minutes < 1 or minutes > 1_440:
        raise typer.BadParameter("minutes must be between 1 and 1440")
    normalized_pairs = [value.strip().upper() for value in pair]
    invalid_pairs = [value for value in normalized_pairs if not PAIR_PATTERN.fullmatch(value)]
    if invalid_pairs:
        raise typer.BadParameter(f"Invalid Coinbase pair format: {', '.join(invalid_pairs)}")
    cfg = load_config(config_path)

    runtime = CoinbaseRuntime(
        pairs=normalized_pairs,
        minutes=minutes,
        mirror_dir=mirror_dir,
        kafka_bootstrap=kafka_bootstrap or cfg.get("kafka", {}).get("bootstrap_servers", "localhost:9092"),
        kafka_topic=kafka_topic or cfg.get("kafka", {}).get("raw_topic", "ticks.raw"),
        ws_url=ws_url or cfg.get("coinbase", {}).get("ws_url", "wss://advanced-trade-ws.coinbase.com"),
        heartbeat_sec=cfg.get("coinbase", {}).get("heartbeat_interval_sec", 20),
        reconnect_backoff_sec=cfg.get("coinbase", {}).get("reconnect_backoff_sec", 5),
        enable_mirror=mirror if mirror is not None else cfg.get("app", {}).get("mirror_to_disk", True),
    )

    logging.info(
        "Starting ingest for %s pairs; writing to Kafka topic '%s'",
        ", ".join(runtime.pairs),
        runtime.kafka_topic,
    )

    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    install_signal_handlers(loop)

    try:
        loop.run_until_complete(stream_ticks(runtime))
    finally:
        loop.close()
        logging.info("Ingestor stopped")


if __name__ == "__main__":
    app()
