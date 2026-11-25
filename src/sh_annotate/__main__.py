"""python -m sh_annotate RAW(.json|.csv) --model MODEL  ->  ingest, annotate, export CSV."""
import argparse

from . import run_pipeline


def main() -> None:
    ap = argparse.ArgumentParser(prog="python -m sh_annotate",
                                 description="Ingest a transcript export, annotate it, write a review CSV.")
    ap.add_argument("raw", help="raw export: .json (WhisperX) or .csv (review tool)")
    ap.add_argument("--model", required=True)
    ap.add_argument("--speaker-map")
    ap.add_argument("--prompt", default="prompts/annotator.md")
    ap.add_argument("--turns-out", help="default: data/turns/<name>.jsonl")
    ap.add_argument("--labels-out", help="default: data/out/<name>.labels.jsonl")
    ap.add_argument("--csv-out", help="default: next to labels-out, .csv")
    ap.add_argument("--gap", type=float, default=1.5, help="merge same-speaker rows closer than this (s)")
    ap.add_argument("--no-merge", action="store_true", help="one turn per input row")
    ap.add_argument("--max-words", type=int, default=60)
    ap.add_argument("--start", type=float, help="skip everything before this time (s)")
    ap.add_argument("--end", type=float, help="skip everything after this time (s)")
    ap.add_argument("--include-excluded", action="store_true", help="CSV input: keep excluded=True rows")
    ap.add_argument("--session", help="override session id (default: GameN from filename)")
    ap.add_argument("--context-turns", type=int, default=6)
    ap.add_argument("--num-ctx", type=int, default=8192)
    ap.add_argument("--limit", type=int, help="annotate (and export) only the first N turns")
    ap.add_argument("--detail", action="store_true", help="add detail columns to the CSV")
    a = ap.parse_args()
    run_pipeline(
        a.raw, a.model, speaker_map=a.speaker_map, prompt=a.prompt,
        turns_out=a.turns_out, labels_out=a.labels_out, csv_out=a.csv_out,
        gap_s=-1.0 if a.no_merge else a.gap, max_words=a.max_words,
        start_s=a.start, end_s=a.end, include_excluded=a.include_excluded,
        session=a.session, context_turns=a.context_turns, num_ctx=a.num_ctx,
        limit=a.limit, detail=a.detail,
    )


if __name__ == "__main__":
    main()
