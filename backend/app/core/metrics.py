"""Prometheus counters and stage-level latency histograms."""

from __future__ import annotations

from prometheus_client import Counter, Histogram

RECSYS_REQUESTS_TOTAL = Counter(
    "recsys_requests_total",
    "Total recommendation API requests processed.",
    labelnames=("endpoint", "domain", "backend"),
)

RECSYS_STAGE_LATENCY_MS = Histogram(
    "recsys_stage_latency_ms",
    "Latency distribution in milliseconds per inference pipeline stage.",
    labelnames=("stage", "domain"),
    buckets=(0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 15.0, 25.0, 50.0, 100.0, 200.0),
)
