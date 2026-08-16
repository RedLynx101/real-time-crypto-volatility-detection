# Security

This repository is a local research stack. Kafka and MLflow are intentionally bound to loopback by the provided Compose configuration. Do not expose them to a shared or public network without authentication, TLS, and an explicit network policy.

Model artifacts use Python serialization. Load only artifacts you created or independently trust; `models/infer.py` requires the explicit `--trust-model` flag.

Please report vulnerabilities through GitHub's private vulnerability-reporting flow rather than a public issue. Do not include credentials, raw private data, or exploit payloads in public discussions.
