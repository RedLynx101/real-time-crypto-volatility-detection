"""Generate deterministic public diagrams for the README and portfolio."""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
MEDIA_DIR = ROOT / "docs" / "media"
WIDTH = 1600
HEIGHT = 900
BG = "#07151d"
SURFACE = "#0d2530"
INK = "#f2efe6"
MUTED = "#9eb3bc"
ORANGE = "#ff704f"
CYAN = "#49c6d6"
GREEN = "#9bd39f"
GRID = "#29414a"


def _font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        Path("C:/Windows/Fonts/segoeuib.ttf" if bold else "C:/Windows/Fonts/segoeui.ttf"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
    ]
    for path in candidates:
        if path.exists():
            return ImageFont.truetype(str(path), size=size)
    return ImageFont.load_default()


def _canvas() -> tuple[Image.Image, ImageDraw.ImageDraw]:
    image = Image.new("RGB", (WIDTH, HEIGHT), BG)
    return image, ImageDraw.Draw(image)


def _save(image: Image.Image, name: str) -> None:
    MEDIA_DIR.mkdir(parents=True, exist_ok=True)
    image.save(MEDIA_DIR / name, format="PNG", optimize=True)


def _arrow(draw: ImageDraw.ImageDraw, x1: int, y: int, x2: int, color: str) -> None:
    draw.line((x1, y, x2, y), fill=color, width=5)
    draw.polygon([(x2, y), (x2 - 16, y - 10), (x2 - 16, y + 10)], fill=color)


def generate_pipeline() -> None:
    image, draw = _canvas()
    draw.text((72, 54), "REAL-TIME CRYPTO VOLATILITY DETECTION", fill=ORANGE, font=_font(24, True))
    draw.text((72, 100), "A replayable streaming ML evidence path", fill=INK, font=_font(52, True))
    draw.text(
        (74, 170),
        "Live transport and offline evaluation share one feature contract.",
        fill=MUTED,
        font=_font(25),
    )

    nodes = [
        ("COINBASE", "public ticks", ORANGE),
        ("KAFKA", "ticks.raw", CYAN),
        ("FEATURES", "live + replay", GREEN),
        ("MODELS", "logreg + XGBoost", ORANGE),
        ("EVIDENCE", "MLflow + Evidently", CYAN),
    ]
    left = 72
    top = 300
    box_w = 248
    box_h = 176
    gap = 58
    for index, (title, subtitle, color) in enumerate(nodes):
        x = left + index * (box_w + gap)
        draw.rounded_rectangle((x, top, x + box_w, top + box_h), radius=22, fill=SURFACE, outline=color, width=3)
        draw.rectangle((x, top, x + 12, top + box_h), fill=color)
        draw.text((x + 34, top + 38), title, fill=INK, font=_font(28, True))
        draw.text((x + 34, top + 96), subtitle, fill=MUTED, font=_font(21))
        if index < len(nodes) - 1:
            _arrow(draw, x + box_w + 10, top + box_h // 2, x + box_w + gap - 10, GRID)

    draw.line((72, 590, 1528, 590), fill=GRID, width=2)
    proof = [
        ("60 sec", "forward target"),
        ("23", "engineered features"),
        ("2", "evaluation regimes"),
        ("0", "trade execution paths"),
    ]
    for index, (value, label) in enumerate(proof):
        x = 72 + index * 374
        draw.text((x, 650), value, fill=INK, font=_font(54, True))
        draw.text((x, 720), label, fill=MUTED, font=_font(22))
    draw.text((72, 832), "RESEARCH PIPELINE / LOCAL-FIRST / PUBLIC MARKET DATA", fill=GREEN, font=_font(20, True))
    _save(image, "pipeline-overview.png")


def _draw_bar_group(
    draw: ImageDraw.ImageDraw,
    x: int,
    y: int,
    title: str,
    subtitle: str,
    values: list[tuple[str, float, str]],
) -> None:
    draw.text((x, y), title, fill=INK, font=_font(31, True))
    draw.text((x, y + 48), subtitle, fill=MUTED, font=_font(19))
    axis_x = x + 205
    axis_w = 430
    max_value = 0.75
    for index, (label, value, color) in enumerate(values):
        row_y = y + 124 + index * 92
        draw.text((x, row_y + 8), label, fill=INK, font=_font(20, True))
        draw.rounded_rectangle((axis_x, row_y, axis_x + axis_w, row_y + 42), radius=12, fill=GRID)
        fill_w = max(4, int(axis_w * value / max_value))
        draw.rounded_rectangle((axis_x, row_y, axis_x + fill_w, row_y + 42), radius=12, fill=color)
        draw.text((axis_x + axis_w + 18, row_y + 5), f"{value:.3f}", fill=INK, font=_font(22, True))


def generate_evaluation() -> None:
    payload = json.loads((ROOT / "reports" / "evaluation-summary.json").read_text(encoding="utf-8"))
    by_id = {item["id"]: item["results"] for item in payload["evaluations"]}
    rotating = by_id["rotating-contiguous-blocks"]
    chronological = by_id["chronological-later-window"]

    image, draw = _canvas()
    draw.text((72, 54), "MODEL EVIDENCE", fill=ORANGE, font=_font(24, True))
    draw.text((72, 100), "The split changes the conclusion", fill=INK, font=_font(52, True))
    draw.text(
        (74, 170),
        "PR-AUC on the same limited Coinbase capture. Higher is better.",
        fill=MUTED,
        font=_font(25),
    )

    labels = [
        ("Logistic", "logistic_regression", ORANGE),
        ("XGBoost", "xgboost_tuned", CYAN),
        ("Heuristic", "rolling_volatility_heuristic", GREEN),
    ]
    _draw_bar_group(
        draw,
        72,
        280,
        "Rotating contiguous blocks",
        "Different regimes appear throughout the splits",
        [(label, rotating[key]["pr_auc"], color) for label, key, color in labels],
    )
    _draw_bar_group(
        draw,
        862,
        280,
        "Chronological holdout",
        "The latest window stays unseen until test",
        [(label, chronological[key]["pr_auc"], color) for label, key, color in labels],
    )

    draw.line((72, 690, 1528, 690), fill=GRID, width=2)
    draw.text((72, 738), "WHAT SURVIVES THE REVIEW", fill=GREEN, font=_font(19, True))
    draw.text((72, 782), "The pipeline is reproducible. The forecasting claim is not.", fill=INK, font=_font(35, True))
    draw.text(
        (74, 835),
        "The later-window result exposes regime sensitivity and keeps this in the research category.",
        fill=MUTED,
        font=_font(22),
    )
    _save(image, "evaluation-comparison.png")


def main() -> None:
    generate_pipeline()
    generate_evaluation()
    print(f"Generated public media in {MEDIA_DIR}")


if __name__ == "__main__":
    main()
