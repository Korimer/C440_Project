"""python -m sh_annotate RAW.csv --model MODEL  ->  ingest, annotate, export CSV."""
import argparse

from . import run_pipeline


def main() -> None:
    ap = argparse.ArgumentParser(prog="python -m sh_annotate",
                                 description="Ingest a transcript export, annotate it, write a review CSV.")
    ap.add_argument("raw", help="raw transcript CSV (id,start_s,end_s,speaker_name,excluded,text,...) "
                    "or an annotator sheet (utt_id,time,speaker,text,...): one turn per row")
    ap.add_argument("--model", required=True)
    ap.add_argument("--prompt", default="prompts/annotator.md")
    ap.add_argument("--turns-out", help="default: data/turns/<name>.jsonl")
    ap.add_argument("--labels-out", help="default: data/out/<name>.labels.jsonl")
    ap.add_argument("--csv-out", help="exact CSV path; overrides --export-root")
    ap.add_argument("--export-root", default="../../game_transcripts",
                    help="CSV goes to <root>/<model>_annotation/<name>.labels.csv "
                         "(default: ../../game_transcripts)")
    ap.add_argument("--master-out", help="also write the master CSV (excluded rows dropped)")
    ap.add_argument("--sheet-out", help="also write the annotator sheet for human annotators")
    ap.add_argument("--session", help="override session id (default: GameN from filename)")
    ap.add_argument("--context-turns", type=int, default=5,
                    help="preceding turns shown as context (protocol: 5)")
    ap.add_argument("--num-ctx", type=int, default=8192)
    ap.add_argument("--limit", type=int, help="annotate (and export) only the first N turns")
    ap.add_argument("--detail", action="store_true", help="add detail columns to the CSV")
    a = ap.parse_args()
    run_pipeline(
        a.raw, a.model, prompt=a.prompt,
        turns_out=a.turns_out, labels_out=a.labels_out, csv_out=a.csv_out, export_root=a.export_root,
        master_out=a.master_out, sheet_out=a.sheet_out,
        session=a.session, context_turns=a.context_turns, num_ctx=a.num_ctx,
        limit=a.limit, detail=a.detail,
    )


if __name__ == "__main__":
    main()
