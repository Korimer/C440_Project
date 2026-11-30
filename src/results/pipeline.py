"""Reliability statistics for one agent run, read from its labels and errors JSONL."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path


def _read(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def failure_kind(message: str) -> str:
    if "span not found" in message or "empty evidence_span" in message:
        return "evidence not in utterance"
    if "validation error" in message or "Value error" in message or "Input should" in message:
        return "schema or codebook rule"
    if "Expecting" in message or "JSON" in message:
        return "invalid JSON"
    return "other"


def pipeline_stats(labels_path: str | Path, model: str | None = None) -> dict:
    """Counts for the latest record per turn. Legacy records (before attempts were
    logged) count as one attempt, so `retried` is a lower bound for old runs."""
    labels_path = Path(labels_path)
    errors_path = labels_path.with_suffix(".errors.jsonl")  # same rule annotate.py uses

    latest: dict[tuple[str, str], dict] = {}
    for d in _read(labels_path):
        if model is None or d.get("model") == model:
            latest[(d["session_id"], d["turn_id"])] = d
    failed: dict[tuple[str, str], dict] = {}
    for e in _read(errors_path):
        if model is None or e.get("model") in (None, model):
            key = (e["session_id"], e["turn_id"])
            if key not in latest:          # a later successful retry supersedes the error
                failed[key] = e

    recs = list(latest.values())
    logged = [d for d in recs if "attempts" in d]
    attempts = Counter(d.get("attempts", 1) for d in recs)
    reasons = Counter(failure_kind(r) for d in recs for r in d.get("retry_reasons", []))
    fail_kinds = Counter(failure_kind(e.get("error", "")) for e in failed.values())
    total = len(recs) + len(failed)
    return {
        "labels_file": str(labels_path),
        "models": sorted({d.get("model", "?") for d in recs}),
        "prompt_versions": sorted({d.get("prompt_version", "?") for d in recs}),
        "turns_attempted": total,
        "labeled": len(recs),
        "failed": len(failed),
        "failure_rate": len(failed) / total if total else float("nan"),
        "attempts_logged": len(logged) == len(recs) and bool(recs),
        "retried": sum(n for k, n in attempts.items() if k > 1),
        "attempts": dict(sorted(attempts.items())),
        "retry_reasons": dict(reasons.most_common()),
        "failure_kinds": dict(fail_kinds.most_common()),
        "auto_repaired": sum("auto-repaired" in (d.get("notes") or "") for d in recs),
    }
