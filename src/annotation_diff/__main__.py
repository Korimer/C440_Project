"""python -m annotation_diff HUMAN.csv MACHINE.csv [--model MODEL]

Without --model only the deterministic comparison runs (alignment, agreement, kappa,
diffs.csv, report.md). With --model, agents adjudicate every disagreement and a
synthesizer summarises the patterns. Resumable: rerun to continue an interrupted run.
"""
import argparse

from . import run_analysis


def main() -> None:
    ap = argparse.ArgumentParser(prog="python -m annotation_diff", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("human", help="human-annotated CSV (the reference)")
    ap.add_argument("machine", help="machine-annotated CSV (e.g. <root>/<model>_annotation/GameN.labels.csv)")
    ap.add_argument("--model", help="Ollama model for the agents; omit for stats only")
    ap.add_argument("--out-dir", help="default: <machine dir>/diff_analysis/<machine stem>/")
    ap.add_argument("--names", nargs=2, default=["human", "machine"], metavar=("HUMAN", "MACHINE"))
    ap.add_argument("--codebook", default="prompts/annotator.md",
                    help="file shown to the adjudicator as the codebook (built-in summary if missing)")
    ap.add_argument("--only-codes", nargs="+", metavar="CODE",
                    help="adjudicate only units where one of these codes differs")
    ap.add_argument("--context-turns", type=int, default=6)
    ap.add_argument("--num-ctx", type=int, default=8192)
    ap.add_argument("--limit", type=int, help="adjudicate only the first N disagreements")
    a = ap.parse_args()
    run_analysis(a.human, a.machine, model=a.model, out_dir=a.out_dir, names=tuple(a.names),
                 codebook=a.codebook, context_turns=a.context_turns, num_ctx=a.num_ctx,
                 limit=a.limit, only_codes=set(a.only_codes) if a.only_codes else None)


if __name__ == "__main__":
    main()
