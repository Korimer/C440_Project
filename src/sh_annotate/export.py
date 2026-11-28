"""Export labels to the review CSV layout.

  python -m sh_annotate.export data/turns/Game8.jsonl data/out/Game8.labels.jsonl \
      -o data/out/Game8.labels.csv [--detail]

Columns: utt_id,time,speaker,text,ID,ACC,INT,CFA,DEF,EVI,NONE,unsure,note,source_ids
Every turn is exported, in order. Turns with no label get blank code cells,
unsure=1 and note="not annotated".
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

from .keys import turn_fingerprint

# Review CSVs land in <EXPORT_ROOT>/<model>_annotation/, relative to the working directory.
EXPORT_ROOT = Path("../../game_transcripts")

CODES = ["ID", "ACC", "INT", "CFA", "DEF", "EVI", "NONE"]
BASE_COLS = ["utt_id", "time", "speaker", "text", *CODES, "unsure", "note", "source_ids"]
DETAIL_COLS = ["primary_code", "subtypes", "target", "about_player", "hedged",
               "confidence", "evidence", "model", "prompt_version"]


def safe_model_name(model: str) -> str:
    """Filesystem-safe model name: 'qwen2.5:7b' -> 'qwen2.5-7b', 'org/m:q4' -> 'org-m-q4'."""
    return re.sub(r"[^A-Za-z0-9._-]+", "-", model).strip("-") or "model"


def default_csv_path(model: str, name: str, root: Path | str = EXPORT_ROOT) -> Path:
    """<root>/<model>_annotation/<name>.labels.csv"""
    return Path(root) / f"{safe_model_name(model)}_annotation" / f"{name}.labels.csv"


def fmt_time(sec: float | None) -> str:
    s = int(sec or 0)
    h, rem = divmod(s, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


def _read_jsonl(path: Path) -> list[dict]:
    if not Path(path).exists():
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def export_csv(
    turns_path: Path,
    labels_path: Path,
    out_path: Path,
    unsure_at: int = 2,
    detail: bool = False,
    delimiter: str = ",",
    limit: int | None = None,
    model: str | None = None,
) -> Path:
    """Write the review CSV. A row is `unsure` if unlabeled or confidence <= unsure_at.

    A label is used only if its text_hash matches the turn's current text (so labels from
    a different merge are ignored, never shown against the wrong text) and, when `model`
    is given, it came from that model. Later records win.
    """
    turns = _read_jsonl(turns_path)
    if limit:
        turns = turns[:limit]
    fp = {(t["session_id"], t["turn_id"]): turn_fingerprint(t["speaker"], t["text"]) for t in turns}
    labels = {}
    for d in _read_jsonl(labels_path):
        key = (d["session_id"], d["turn_id"])
        if fp.get(key) == d.get("text_hash") and (model is None or d.get("model") == model):
            labels[key] = d

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cols = BASE_COLS + (DETAIL_COLS if detail else [])
    n_lab = n_unsure = 0

    with out_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, delimiter=delimiter)
        w.writeheader()
        for t in turns:
            lab = labels.get((t["session_id"], t["turn_id"]))
            row = {
                "utt_id": t["turn_id"],
                "time": fmt_time(t.get("start")),
                "speaker": "(unknown)" if t["speaker"] == "UNKNOWN" else t["speaker"],
                "text": t["text"],
                "source_ids": ";".join(t.get("source_ids") or [t["turn_id"]]),
            }
            if lab is None:
                row.update(unsure="1", note="not annotated")
                n_unsure += 1
            else:
                n_lab += 1
                present = {x["code"] for x in lab["labels"]}
                for c in CODES:
                    row[c] = "1" if c in present else ""
                unsure = lab["confidence"] <= unsure_at
                row["unsure"] = "1" if unsure else ""
                row["note"] = lab.get("notes", "")
                n_unsure += unsure
                if detail:
                    row.update(
                        primary_code=lab["primary_code"],
                        subtypes=";".join(f"{x['code']}:{x['subtype']}" for x in lab["labels"]),
                        target=lab.get("target", ""),
                        about_player=lab.get("about_player") or "",
                        hedged="1" if lab.get("hedged") else "",
                        confidence=lab["confidence"],
                        evidence=" | ".join(f"{x['code']}: {x['evidence_span']}"
                                            for x in lab["labels"] if x["evidence_span"]),
                        model=lab.get("model", ""),
                        prompt_version=lab.get("prompt_version", ""),
                    )
            w.writerow(row)

    print(f"{out_path}: {len(turns)} rows, {n_lab} annotated, {n_unsure} flagged unsure")
    return out_path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("turns", type=Path)
    ap.add_argument("labels", type=Path)
    ap.add_argument("-o", "--out", type=Path, required=True)
    ap.add_argument("--unsure-at", type=int, default=2,
                    help="flag rows with confidence <= this (default 2)")
    ap.add_argument("--detail", action="store_true",
                    help="append primary_code, subtypes, target, evidence, model, ...")
    ap.add_argument("--delimiter", default=",", help="use '\\t' for tab-separated")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--model", help="only use labels produced by this model")
    a = ap.parse_args()
    delim = "\t" if a.delimiter == "\\t" else a.delimiter
    export_csv(a.turns, a.labels, a.out, a.unsure_at, a.detail, delim, a.limit, a.model)


if __name__ == "__main__":
    main()
