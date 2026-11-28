"""Agent-assisted comparison of human- vs machine-annotated CSVs."""
from __future__ import annotations

import json
from pathlib import Path

__all__ = ["run_analysis"]


def run_analysis(
    human_csv: str | Path,
    machine_csv: str | Path,
    *,
    model: str | None = None,
    out_dir: str | Path | None = None,
    names: tuple[str, str] = ("human", "machine"),
    codebook: str | Path | None = "prompts/annotator.md",
    context_turns: int = 6,
    num_ctx: int = 8192,
    limit: int | None = None,
    only_codes: set[str] | None = None,
    chat=None,
) -> Path:
    """Align the two CSVs, write diffs.csv + report.md, and (when `model` or `chat` is
    given) have agents adjudicate each disagreement and synthesize recurring themes.

    Output dir default: <machine csv dir>/diff_analysis/<machine csv stem>/ . Returns it.
    Imports are lazy so `import annotation_diff` stays cheap.
    """
    from .agents import adjudicate_units, load_codebook, ollama_chat, synthesize
    from .align import align, compute_stats, load_rows
    from .report import write_diffs_csv, write_report

    human_csv, machine_csv = Path(human_csv), Path(machine_csv)
    out = Path(out_dir) if out_dir else machine_csv.parent / "diff_analysis" / machine_csv.stem
    h_name, m_name = names

    units = align(load_rows(human_csv), load_rows(machine_csv))
    stats = compute_stats(units)
    print(f"{stats['compared']} units compared, {stats['differing']} differ "
          f"({stats['machine_only_units']} machine-only, {stats['human_only_units']} human-only skipped)")

    adjudications: list[dict] = []
    synthesis = None
    if chat is None and model:
        chat = ollama_chat(model, num_ctx)
    if chat is not None:
        adjudications = adjudicate_units(
            chat, units, out / "adjudications.jsonl", load_codebook(codebook),
            h_name, m_name, context_turns, limit, only_codes)
        synthesis = synthesize(chat, stats, adjudications)
        (out / "synthesis.json").write_text(json.dumps(synthesis, indent=2, ensure_ascii=False))

    n = write_diffs_csv(units, out / "diffs.csv", h_name, m_name, {a["unit_id"]: a for a in adjudications})
    write_report(out / "report.md", stats, adjudications, synthesis, h_name, m_name,
                 str(human_csv), str(machine_csv), model)
    print(f"{out}: diffs.csv ({n} rows), report.md" + (", adjudications.jsonl, synthesis.json" if chat else ""))
    return out
