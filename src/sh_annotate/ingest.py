"""Convert a transcript export to Turn JSONL.

Inputs (chosen by file extension):
  .json  WhisperX + pyannote export (manifest + utterances)
  .csv   review-tool export (id,start_s,end_s,speaker_name,excluded,text,...)

Usage:
  python -m sh_annotate.ingest data/raw/Game10.json -o data/turns/Game10.jsonl \
      --speaker-map data/speakers/Game10.json --gap 1.5 --max-words 60

speaker-map is optional JSON, e.g. {"SPEAKER_00": "Ana", "SPEAKER_02": "Sam"}.
Unmapped speakers keep their SPEAKER_XX id; unassigned rows become UNKNOWN.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter
from pathlib import Path

from .schema import Turn


def speaker_label(u: dict, mapping: dict[str, str]) -> str:
    sid = u.get("speaker_id")
    return mapping.get(sid, sid) if sid else "UNKNOWN"


def convert(
    data: dict,
    mapping: dict[str, str],
    gap_s: float = 1.5,
    max_words: int = 60,
    start_s: float | None = None,
    end_s: float | None = None,
) -> list[Turn]:
    session = data.get("manifest", {}).get("game", "session")
    utts = sorted(data["utterances"], key=lambda u: u["start_s"])
    if start_s is not None:
        utts = [u for u in utts if u["start_s"] >= start_s]
    if end_s is not None:
        utts = [u for u in utts if u["end_s"] <= end_s]

    turns: list[Turn] = []
    cur: dict | None = None

    def flush() -> None:
        nonlocal cur
        if cur is None:
            return
        turns.append(
            Turn(
                session_id=session,
                turn_id=cur["ids"][0],
                speaker=cur["speaker"],
                text=" ".join(cur["texts"]).strip(),
                start=cur["start"],
                end=cur["end"],
                speaker_candidates=sorted(cur["cands"]),
                source_ids=cur["src"],
            )
        )
        cur = None

    for u in utts:
        text = (u.get("text") or "").strip()
        if not text:
            continue
        spk = speaker_label(u, mapping)
        cands = set(u.get("speaker_candidates") or [])
        n_words = len(text.split())

        can_merge = (
            cur is not None
            and cur["speaker"] == spk
            and u["start_s"] - cur["end"] <= gap_s
            and cur["words"] + n_words <= max_words
        )
        if can_merge:
            cur["texts"].append(text)
            cur["end"] = u["end_s"]
            cur["ids"].append(u["id"])
            cur["src"] += u.get("source_ids") or [u["id"]]
            cur["cands"] |= cands
            cur["words"] += n_words
        else:
            flush()
            cur = {
                "speaker": spk, "texts": [text], "start": u["start_s"],
                "end": u["end_s"], "ids": [u["id"]], "cands": cands,
                "src": list(u.get("source_ids") or [u["id"]]),
                "words": n_words,
            }
    flush()
    return turns


REQUIRED_CSV_COLS = {"id", "start_s", "end_s", "text"}


def rows_from_csv(path: Path, include_excluded: bool = False) -> tuple[list[dict], int]:
    """Read the review-tool CSV into utterance dicts. Returns (rows, n_excluded)."""
    rows: list[dict] = []
    n_excluded = 0
    with path.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        missing = REQUIRED_CSV_COLS - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path.name}: missing columns {sorted(missing)}")
        for r in reader:
            if (r.get("excluded") or "").strip().lower() in ("true", "1", "yes"):
                n_excluded += 1
                if not include_excluded:
                    continue
            text = (r["text"] or "").strip()
            if not text:
                continue
            name = (r.get("speaker_name") or "").strip()
            sid = (r.get("speaker_id") or "").strip()
            rows.append({
                "id": r["id"],
                "start_s": float(r["start_s"]),
                "end_s": float(r["end_s"]),
                "text": text,
                "speaker_id": name or None,          # blank name -> UNKNOWN
                "speaker_candidates": [sid] if sid else [],
            })
    return rows, n_excluded


def ingest_file(
    input_path: Path,
    out_path: Path,
    speaker_map: Path | None = None,
    gap_s: float = 1.5,
    max_words: int = 60,
    start_s: float | None = None,
    end_s: float | None = None,
    include_excluded: bool = False,
    session: str | None = None,
) -> list[Turn]:
    """Convert a .json or .csv export to Turn JSONL at out_path. Returns the turns."""
    input_path = Path(input_path)
    n_excluded = 0
    if input_path.suffix.lower() == ".csv":
        rows, n_excluded = rows_from_csv(input_path, include_excluded)
        m = re.search(r"Game\d+", input_path.stem, re.I)
        data = {"manifest": {"game": session or (m.group(0) if m else input_path.stem)},
                "utterances": rows}
    else:
        data = json.loads(input_path.read_text())
        if session:
            data.setdefault("manifest", {})["game"] = session
    mapping = json.loads(speaker_map.read_text()) if speaker_map else {}
    turns = convert(data, mapping, gap_s, max_words, start_s, end_s)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as f:
        for t in turns:
            f.write(t.model_dump_json() + "\n")

    n_raw = len(data["utterances"])
    unk = sum(t.speaker == "UNKNOWN" for t in turns)
    if n_excluded:
        verb = "kept" if include_excluded else "dropped"
        print(f"{n_excluded} rows marked excluded ({verb})")
    print(f"{n_raw} utterances -> {len(turns)} turns "
          f"({unk} UNKNOWN speaker, {unk / max(len(turns), 1):.0%})")
    for spk, n in Counter(t.speaker for t in turns).most_common():
        print(f"  {spk}: {n}")
    return turns



def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("input", type=Path)
    ap.add_argument("-o", "--out", type=Path, required=True)
    ap.add_argument("--speaker-map", type=Path)
    ap.add_argument("--gap", type=float, default=1.5,
                    help="max silence (s) between fragments to merge")
    ap.add_argument("--max-words", type=int, default=60)
    ap.add_argument("--start", type=float, help="drop everything before this time (s)")
    ap.add_argument("--end", type=float, help="drop everything after this time (s)")
    ap.add_argument("--no-merge", action="store_true",
                    help="keep one turn per input row (same as --gap -1)")
    ap.add_argument("--include-excluded", action="store_true",
                    help="CSV only: keep rows flagged excluded=True")
    ap.add_argument("--session", help="override the session id (default: GameN from filename)")
    a = ap.parse_args()
    ingest_file(a.input, a.out, a.speaker_map, -1.0 if a.no_merge else a.gap,
                a.max_words, a.start, a.end, a.include_excluded, a.session)


if __name__ == "__main__":
    main()
