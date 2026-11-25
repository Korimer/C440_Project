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
    csv_out: str | Path | None = None,
    gap_s: float = 1.5,
    max_words: int = 60,
    start_s: float | None = None,
    end_s: float | None = None,
    include_excluded: bool = False,
    session: str | None = None,
    context_turns: int = 6,
    num_ctx: int = 8192,
    limit: int | None = None,
    detail: bool = False,
) -> Path:
    """Ingest (.json or .csv) -> annotate -> export CSV. Returns the CSV path.

    Defaults: data/turns/<name>.jsonl, data/out/<name>.labels.jsonl (full detail,
    the source of truth) and data/out/<name>.labels.csv (review layout).
    Imports are lazy so `import sh_annotate` stays cheap and side-effect free.
    """
    from .annotate import annotate_file
    from .export import export_csv
    from .ingest import ingest_file

    raw = Path(raw)
    turns_out = Path(turns_out) if turns_out else Path("data/turns") / f"{raw.stem}.jsonl"
    labels_out = Path(labels_out) if labels_out else Path("data/out") / f"{raw.stem}.labels.jsonl"
    csv_out = Path(csv_out) if csv_out else labels_out.with_suffix(".csv")

    ingest_file(raw, turns_out, Path(speaker_map) if speaker_map else None,
                gap_s, max_words, start_s, end_s, include_excluded, session)
    annotate_file(turns_out, model, Path(prompt), labels_out,
                  context_turns, num_ctx, limit)
    return export_csv(turns_out, labels_out, csv_out, detail=detail, limit=limit)
