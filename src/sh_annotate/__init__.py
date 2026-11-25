"""Secret Hitler persuasion-annotation pipeline."""
from __future__ import annotations

from pathlib import Path

__all__ = ["run_pipeline"]


def run_pipeline(
    raw: str | Path,
    model: str,
    *,
    speaker_map: str | Path | None = None,
    prompt: str | Path = "prompts/annotator.md",
    turns_out: str | Path | None = None,
    labels_out: str | Path | None = None,
    gap_s: float = 1.5,
    max_words: int = 60,
    start_s: float | None = None,
    end_s: float | None = None,
    context_turns: int = 6,
    num_ctx: int = 8192,
    limit: int | None = None,
) -> Path:
    """Ingest a raw WhisperX export, then annotate it. Returns the labels path.

    Defaults: data/turns/<name>.jsonl and data/out/<name>.labels.jsonl.
    Imports are lazy so `import sh_annotate` stays cheap and side-effect free.
    """
    from .annotate import annotate_file
    from .ingest import ingest_file

    raw = Path(raw)
    turns_out = Path(turns_out) if turns_out else Path("data/turns") / f"{raw.stem}.jsonl"
    labels_out = Path(labels_out) if labels_out else Path("data/out") / f"{raw.stem}.labels.jsonl"

    ingest_file(raw, turns_out, Path(speaker_map) if speaker_map else None,
                gap_s, max_words, start_s, end_s)
    return annotate_file(turns_out, model, Path(prompt), labels_out,
                         context_turns, num_ctx, limit)
