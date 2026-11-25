"""python -m sh_annotate RAW.json --model MODEL  ->  ingest, then annotate."""
import argparse

from . import run_pipeline


def main() -> None:
    ap = argparse.ArgumentParser(prog="python -m sh_annotate",
                                 description="Ingest a WhisperX export, then annotate it.")
    ap.add_argument("raw", help="raw WhisperX JSON export")
    ap.add_argument("--model", required=True)
    ap.add_argument("--speaker-map")
    ap.add_argument("--prompt", default="prompts/annotator.md")
    ap.add_argument("--turns-out", help="default: data/turns/<name>.jsonl")
    ap.add_argument("--labels-out", help="default: data/out/<name>.labels.jsonl")
    ap.add_argument("--gap", type=float, default=1.5)
    ap.add_argument("--max-words", type=int, default=60)
    ap.add_argument("--start", type=float, help="skip everything before this time (s)")
    ap.add_argument("--end", type=float, help="skip everything after this time (s)")
    ap.add_argument("--context-turns", type=int, default=6)
    ap.add_argument("--num-ctx", type=int, default=8192)
    ap.add_argument("--limit", type=int, help="annotate only the first N turns")
    a = ap.parse_args()
    out = run_pipeline(
        a.raw, a.model, speaker_map=a.speaker_map, prompt=a.prompt,
        turns_out=a.turns_out, labels_out=a.labels_out, gap_s=a.gap,
        max_words=a.max_words, start_s=a.start, end_s=a.end,
        context_turns=a.context_turns, num_ctx=a.num_ctx, limit=a.limit,
    )
    print(f"labels: {out}")


if __name__ == "__main__":
    main()
