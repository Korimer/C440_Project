"""python -m results GAME --rater NAME=CSV [--rater ...] [--agent NAME=CSV] [--labels JSONL]

Writes results/<GAME>/report.md, alpha.csv and alpha_by_code.png (figure needs
matplotlib). Run from the repository root, for example:

  python -m results Game8 \\
      --rater nick=game_transcripts/human_annotation/Game8_annotator_nick.csv \\
      --rater meghan=game_transcripts/human_annotation/Game8_annotator_Meghan.csv \\
      --agent qwen=game_transcripts/qwen2.5-7b_annotation/Game8_annotator_blank.labels.csv \\
      --labels src/data/out/Game8_annotator_blank.labels.jsonl
"""
import argparse
from pathlib import Path

from .metrics import agreement_table, load_sheet, unit_checks
from .pipeline import pipeline_stats
from .report import write_csv, write_figure, write_markdown


def parse_specs(specs: list[str] | None, kind: str) -> list[tuple[str, str, str]]:
    out = []
    for spec in specs or []:
        if "=" not in spec:
            raise SystemExit(f"expected NAME=PATH, got {spec!r}")
        name, path = spec.split("=", 1)   # split once: paths may contain '='
        out.append((name, path, kind))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(prog="python -m results", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("game", help="name used for the output folder and title, e.g. Game8")
    ap.add_argument("--rater", action="append", metavar="NAME=CSV", help="human annotator sheet")
    ap.add_argument("--agent", action="append", metavar="NAME=CSV", help="agent export CSV")
    ap.add_argument("--labels", action="append", metavar="JSONL",
                    help="agent labels JSONL, for pipeline reliability stats")
    ap.add_argument("--out-dir", help="default: results/<GAME>")
    ap.add_argument("--bootstrap", type=int, default=1000,
                    help="bootstrap resamples for 95%% intervals (0 to skip)")
    a = ap.parse_args()

    specs = parse_specs(a.rater, "human") + parse_specs(a.agent, "agent")
    if len(specs) < 2:
        raise SystemExit("need at least two sheets (--rater/--agent) to compare")
    sheets = [load_sheet(n, p, k) for n, p, k in specs]
    out = Path(a.out_dir) if a.out_dir else Path("results") / a.game
    out.mkdir(parents=True, exist_ok=True)

    warnings = unit_checks(sheets)
    for w in warnings:
        print("WARNING:", w)
    rows, units = agreement_table(sheets, a.bootstrap)
    stats = [pipeline_stats(p) for p in a.labels or []]

    write_csv(rows, out / "alpha.csv")
    fig = "alpha_by_code.png" if write_figure(rows, out / "alpha_by_code.png") else None
    if fig is None:
        print("matplotlib not installed: skipped the figure")
    write_markdown(out / "report.md", a.game, sheets, rows, units, stats, warnings,
                   a.bootstrap, fig)
    print(f"{out}: report.md, alpha.csv" + (f", {fig}" if fig else ""))


if __name__ == "__main__":
    main()
