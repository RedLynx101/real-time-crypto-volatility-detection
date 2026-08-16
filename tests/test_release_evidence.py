from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_public_snapshot_excludes_assignment_only_material() -> None:
    forbidden = [
        ROOT / "Individual Programming Assignment Context.txt",
        ROOT / "submission_bundle.zip",
        ROOT / "scripts" / "package_submission.py",
        ROOT / "config.yaml",
    ]
    assert not any(path.exists() for path in forbidden)


def test_docker_context_and_ports_keep_local_secrets_private() -> None:
    dockerignore = (ROOT / ".dockerignore").read_text(encoding="utf-8")
    compose = (ROOT / "docker" / "compose.yaml").read_text(encoding="utf-8")
    dockerfile = (ROOT / "docker" / "Dockerfile.ingestor").read_text(encoding="utf-8")

    assert ".env" in dockerignore
    assert ".git" in dockerignore
    assert "127.0.0.1:19092:19092" in compose
    assert "127.0.0.1:5000:5000" in compose
    assert "COPY . ." not in dockerfile


def test_evaluation_record_preserves_the_regime_shift() -> None:
    payload = json.loads(
        (ROOT / "reports" / "evaluation-summary.json").read_text(encoding="utf-8")
    )
    by_id = {item["id"]: item for item in payload["evaluations"]}
    rotating = by_id["rotating-contiguous-blocks"]["results"]
    chronological = by_id["chronological-later-window"]["results"]

    assert rotating["logistic_regression"]["pr_auc"] > rotating["rolling_volatility_heuristic"]["pr_auc"]
    assert chronological["logistic_regression"]["pr_auc"] < chronological["rolling_volatility_heuristic"]["pr_auc"]
    assert "not production validation" in payload["claims_boundary"]
