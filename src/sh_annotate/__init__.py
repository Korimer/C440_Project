"""Secret Hitler persuasion-annotation pipeline."""
from __future__ import annotations

from pathlib import Path

__all__ = ["run_pipeline"]


def run_pipeline(
    raw: str | Path,
    model: str,
    *,
    prompt: str | Path = "prompts/annotator.md",
    turns_out: str | Path | None = None,
    labels_out: str | Path | None = None,
    csv_out: str | Path | None = None,
    export_root: str | Path | None = None,
    master_out: str | Path | None = None,
    sheet_out: str | Path | None = None,
    session: str | None = None,
    context_turns: int = 5,
    num_ctx: int = 8192,
    limit: int | None = None,
    detail: bool = False,
) -> Path:
    """Ingest raw CSV or annotator sheet -> annotate -> export CSV. Returns the CSV path.

    Defaults: data/turns/<name>.jsonl, data/out/<name>.labels.jsonl (full detail,
    the source of truth) and the review CSV at
    <export_root>/<model>_annotation/<name>.labels.csv, where export_root defaults
    to ../../game_transcripts. An explicit csv_out overrides that location.
    Imports are lazy so `import sh_annotate` stays cheap and side-effect free.
    """
    from .annotate import annotate_file
    from .export import EXPORT_ROOT, default_csv_path, export_csv
    from .ingest import ingest_file

    raw = Path(raw)
    turns_out = Path(turns_out) if turns_out else Path("data/turns") / f"{raw.stem}.jsonl"
    labels_out = Path(labels_out) if labels_out else Path("data/out") / f"{raw.stem}.labels.jsonl"
    csv_out = (Path(csv_out) if csv_out
               else default_csv_path(model, raw.stem, export_root or EXPORT_ROOT))

    ingest_file(raw, turns_out, session,
                Path(master_out) if master_out else None,
                Path(sheet_out) if sheet_out else None)
    annotate_file(turns_out, model, Path(prompt), labels_out,
                  context_turns, num_ctx, limit)
    return export_csv(turns_out, labels_out, csv_out, detail=detail, limit=limit, model=model)
