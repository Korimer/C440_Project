"""Convert a WhisperX + pyannote export (manifest + utterances) to Turn JSONL.

Usage:
  python -m sh_annotate.ingest data/raw/Game10.json -o data/turns/Game10.jsonl \
      --speaker-map data/speakers/Game10.json --gap 1.5 --max-words 60

speaker-map is optional JSON, e.g. {"SPEAKER_00": "Ana", "SPEAKER_02": "Sam"}.
Unmapped speakers keep their SPEAKER_XX id; unassigned rows become UNKNOWN.
"""
from __future__ import annotations

import argparse
import json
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
                source_ids=cur["ids"],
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
            cur["cands"] |= cands
            cur["words"] += n_words
        else:
            flush()
            cur = {
                "speaker": spk, "texts": [text], "start": u["start_s"],
                "end": u["end_s"], "ids": [u["id"]], "cands": cands,
                "words": n_words,
            }
    flush()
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
    args = ap.parse_args()

    data = json.loads(args.input.read_text())
    mapping = json.loads(args.speaker_map.read_text()) if args.speaker_map else {}
    turns = convert(data, mapping, args.gap, args.max_words, args.start, args.end)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w") as f:
        for t in turns:
            f.write(t.model_dump_json() + "\n")

    n_raw = len(data["utterances"])
    unk = sum(t.speaker == "UNKNOWN" for t in turns)
    print(f"{n_raw} utterances -> {len(turns)} turns "
          f"({unk} UNKNOWN speaker, {unk / max(len(turns), 1):.0%})")
    for spk, n in Counter(t.speaker for t in turns).most_common():
        print(f"  {spk}: {n}")


if __name__ == "__main__":
    main()
