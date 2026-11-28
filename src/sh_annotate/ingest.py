"""Preprocess a raw game transcript CSV: drop excluded rows, merge fragments into turns.

Usage:
  python -m sh_annotate.ingest <raw.csv> -o data/turns/GameN.jsonl \
      [--master-out master.csv] [--sheet-out annotator_sheet.csv]

- Drops rows marked excluded=True; keeps everything else (setup and post-game
  included). No trimming: trim to the game window later, at analysis time, using `time`.
- Merges fragments into turns:
    * same named speaker, pause < NAMED_GAP_S (1.0 s)
    * two unnamed rows, pause < UNKNOWN_GAP_S (0.3 s; tighter, speaker is unknown)
- The same merge feeds both the annotator pipeline (Turn JSONL) and the sheet handed
  to human annotators (--sheet-out): utt_id, time, speaker, text, label columns, then
  attributed + source_ids at the far right (for analysis, not annotators).
- Once a game's sheet is handed out, do not regenerate it: merges change when speaker
  names change, and turn ids would no longer match labels.

Raw CSV columns: id, start_s, end_s, text (required); speaker_name, speaker_id,
excluded (optional).

Annotator-sheet input: if the input CSV has a `utt_id` column it is treated as an
annotator sheet (e.g. game_transcripts/blank/Game8_annotator_blank.csv) and each row
becomes exactly one turn, with no re-merging. Use this for agent runs that will be
compared with human labels: the agent then labels the identical units the humans did.
  python -m sh_annotate.ingest game_transcripts/blank/Game8_annotator_blank.csv \
      -o data/turns/Game8_annotator_blank.jsonl
"""
from __future__ import annotations

import argparse
import re
from collections import Counter
from pathlib import Path

import pandas as pd

NAMED_GAP_S = 1.0
UNKNOWN_GAP_S = 0.3
SHEET_LABELS = ["ID", "ACC", "INT", "CFA", "DEF", "EVI", "NONE", "unsure", "note"]
REQUIRED_COLS = {"id", "start_s", "end_s", "text"}


def load_raw(path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read the raw CSV. Returns (all rows, rows kept: not excluded, sorted by start_s)."""
    df = pd.read_csv(path)
    missing = REQUIRED_COLS - set(df.columns)
    if missing:
        raise ValueError(f"{Path(path).name}: missing columns {sorted(missing)}")
    if "speaker_name" not in df:
        df["speaker_name"] = pd.NA
    excluded = (df["excluded"].astype(str).str.strip().str.lower().isin({"true", "1", "yes"})
                if "excluded" in df else pd.Series(False, index=df.index))
    kept = df[~excluded].sort_values("start_s").reset_index(drop=True)
    kept["id"] = kept["id"].astype(str)
    return df, kept


def merge_turns(d: pd.DataFrame) -> pd.DataFrame:
    """Merge fragments into turns. Columns: utt_id, start_s, end_s, speaker, text,
    attributed, source_ids (';'-joined), speaker_ids (list of diarization ids)."""
    t = d.copy()
    t["text"] = t["text"].fillna("").str.strip()
    gap = t["start_s"] - t["end_s"].shift()
    name, prev = t["speaker_name"], t["speaker_name"].shift()

    same_named = (name == prev) & name.notna() & (gap < NAMED_GAP_S)
    both_unknown = name.isna() & prev.isna() & (gap < UNKNOWN_GAP_S)
    if len(t):
        both_unknown.iloc[0] = False  # row 0 has no previous row

    t["turn"] = (~(same_named | both_unknown)).cumsum()
    sid = t["speaker_id"] if "speaker_id" in t else pd.Series(pd.NA, index=t.index)
    t["_sid"] = sid

    turns = t.groupby("turn").agg(
        utt_id=("id", "first"),
        start_s=("start_s", "min"),
        end_s=("end_s", "max"),
        speaker=("speaker_name", "first"),
        text=("text", " ".join),
        attributed=("speaker_name", lambda s: s.notna().any()),
        source_ids=("id", lambda s: ";".join(s)),
        speaker_ids=("_sid", lambda s: sorted({str(x) for x in s.dropna()})),
    ).reset_index(drop=True)
    turns["speaker"] = turns["speaker"].fillna("(unknown)")
    return turns


def parse_clock(value: str) -> float | None:
    """'4:20' or '01:04:20' -> seconds; anything else -> None."""
    parts = value.strip().split(":")
    if not all(p.isdigit() for p in parts) or not 2 <= len(parts) <= 3:
        return None
    secs = 0
    for p in parts:
        secs = secs * 60 + int(p)
    return float(secs)


def turns_from_sheet(path: Path, session: str) -> tuple[list, int]:
    """One Turn per annotator-sheet row: the exact units the human annotators labeled.

    Returns (turns, n_empty). Rows with empty text are skipped (nothing to label), so
    they stay human-only in comparisons. Sheet order is kept as turn order.
    """
    from .schema import Turn

    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    missing = {"utt_id", "speaker", "text"} - set(df.columns)
    if missing:
        raise ValueError(f"{Path(path).name}: missing sheet columns {sorted(missing)}")
    if "source_ids" not in df:
        df["source_ids"] = df["utt_id"]
    if "time" not in df:
        df["time"] = ""

    turns, n_empty = [], 0
    for r in df.itertuples(index=False):
        text = r.text.strip()
        if not text:
            n_empty += 1
            continue
        speaker = r.speaker.strip()
        turns.append(Turn(
            session_id=session,
            turn_id=r.utt_id.strip(),
            speaker="UNKNOWN" if speaker in ("", "(unknown)") else speaker,
            text=text,
            start=parse_clock(r.time),
            source_ids=[s for s in r.source_ids.split(";") if s] or [r.utt_id.strip()],
        ))
    return turns, n_empty


def write_sheets(d: pd.DataFrame, turns: pd.DataFrame,
                 master_out: Path | None, sheet_out: Path | None) -> None:
    """Master = full transcript minus excluded; sheet = what annotators fill in."""
    if master_out:
        Path(master_out).parent.mkdir(parents=True, exist_ok=True)
        d.to_csv(master_out, index=False)
    if sheet_out:
        Path(sheet_out).parent.mkdir(parents=True, exist_ok=True)
        time = turns["start_s"].apply(lambda s: f"{int(s // 60):02d}:{int(s % 60):02d}")
        annot = pd.DataFrame({"utt_id": turns["utt_id"], "time": time,
                              "speaker": turns["speaker"], "text": turns["text"]})
        for c in SHEET_LABELS:
            annot[c] = ""
        annot["attributed"] = turns["attributed"]
        annot["source_ids"] = turns["source_ids"]
        annot.to_csv(sheet_out, index=False)


def ingest_file(
    input_path: Path,
    out_path: Path,
    session: str | None = None,
    master_out: Path | None = None,
    sheet_out: Path | None = None,
) -> list:
    """Raw CSV -> Turn JSONL at out_path (and optionally the master / annotator sheets).

    Returns the Turns. Turns whose merged text is empty are dropped from the JSONL
    (they remain in the annotator sheet, as in the original script).
    """
    input_path = Path(input_path)
    m = re.search(r"Game\d+", input_path.stem, re.I)
    session = session or (m.group(0) if m else input_path.stem)

    if "utt_id" in pd.read_csv(input_path, nrows=0).columns:   # annotator sheet
        if master_out or sheet_out:
            raise ValueError("--master-out/--sheet-out need a raw transcript CSV, not a sheet")
        turns, n_empty = turns_from_sheet(input_path, session)
        _write_turns(turns, Path(out_path))
        print(f"sheet {input_path.name}: {len(turns)} turns, one per row"
              + (f" | empty rows skipped {n_empty}" if n_empty else ""))
        for spk, n in Counter(t.speaker for t in turns).most_common():
            print(f"  {spk}: {n}")
        return turns

    df, d = load_raw(input_path)
    turns_df = merge_turns(d)
    write_sheets(d, turns_df, master_out, sheet_out)

    from .schema import Turn  # lazy: formatting sheets needs only pandas

    turns: list[Turn] = []
    n_empty = 0
    for r in turns_df.itertuples(index=False):
        if not r.text.strip():
            n_empty += 1
            continue
        turns.append(Turn(
            session_id=session,
            turn_id=r.utt_id,
            speaker=r.speaker if r.attributed else "UNKNOWN",
            text=r.text.strip(),
            start=float(r.start_s),
            end=float(r.end_s),
            speaker_candidates=list(r.speaker_ids),
            source_ids=r.source_ids.split(";"),
        ))

    _write_turns(turns, Path(out_path))

    one_word = sum(len(t.text.split()) == 1 for t in turns)
    print(f"raw {len(df)} | after excluded {len(d)} | turns {len(turns_df)} | "
          f"unattributed turns {(~turns_df['attributed']).sum()} | one-word turns {one_word}"
          + (f" | empty turns dropped {n_empty}" if n_empty else ""))
    for spk, n in Counter(t.speaker for t in turns).most_common():
        print(f"  {spk}: {n}")
    return turns


def _write_turns(turns: list, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as f:
        for t in turns:
            f.write(t.model_dump_json() + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", type=Path,
                    help="raw transcript CSV, or an annotator sheet (has a utt_id column)")
    ap.add_argument("-o", "--out", type=Path, required=True, help="Turn JSONL output")
    ap.add_argument("--master-out", type=Path, help="also write the master CSV (excluded rows dropped)")
    ap.add_argument("--sheet-out", type=Path, help="also write the annotator sheet")
    ap.add_argument("--session", help="override the session id (default: GameN from filename)")
    a = ap.parse_args()
    ingest_file(a.input, a.out, a.session, a.master_out, a.sheet_out)


if __name__ == "__main__":
    main()
