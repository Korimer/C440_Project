"""Write the deterministic diff CSV and the markdown report."""
from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path

from .align import LABELS, Unit, label_str


def write_diffs_csv(units: list[Unit], path: Path, h_name: str, m_name: str,
                    adjudications: dict[str, dict] | None = None) -> int:
    """One row per differing unit, with the agent verdict columns when available."""
    adj = adjudications or {}
    cols = ["utt_id", "time", "speaker", "text", "alignment", f"labels_{h_name}", f"labels_{m_name}",
            "differing_columns", "verdict", "category", "explanation", "codebook_fix", "agent_confidence"]
    rows = [u for u in units if u.is_diff]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for u in rows:
            a = adj.get(u.unit_id, {})
            w.writerow({
                "utt_id": u.unit_id, "time": u.time, "speaker": u.speaker, "text": u.text,
                "alignment": u.kind, f"labels_{h_name}": label_str(u.h_labels),
                f"labels_{m_name}": label_str(u.m_labels), "differing_columns": ",".join(u.differing),
                "verdict": a.get("verdict", ""), "category": a.get("category", ""),
                "explanation": a.get("explanation", ""), "codebook_fix": a.get("codebook_fix", ""),
                "agent_confidence": a.get("confidence", ""),
            })
    return len(rows)


def _table(headers: list[str], rows: list[list]) -> str:
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    out += ["| " + " | ".join(str(c).replace("|", "\\|") for c in r) + " |" for r in rows]
    return "\n".join(out)


def write_report(path: Path, stats: dict, adjudications: list[dict], synthesis: dict | None,
                 h_name: str, m_name: str, human_csv: str, machine_csv: str, model: str | None) -> None:
    L: list[str] = [f"# Annotation diff: {h_name} vs {m_name}", ""]
    L += [f"- {h_name}: `{human_csv}`", f"- {m_name}: `{machine_csv}`"]
    if model:
        L.append(f"- Analysis agents: `{model}`")
    n = stats["compared"]
    L += ["", "## Agreement", "",
          f"{n} aligned units compared ({stats['merged_units']} where fragments were merged on one side). "
          f"Identical label sets: **{stats['identical']}** ({stats['identical'] / n:.1%}); "
          f"differing: **{stats['differing']}** ({stats['differing'] / n:.1%})." if n else "No overlapping units.",
          ""]
    if stats["machine_only_units"] or stats["human_only_units"]:
        L += [f"Not compared: {stats['machine_only_units']} units only in {m_name}, "
              f"{stats['human_only_units']} only in {h_name}.", ""]
    rows = []
    for c in LABELS:
        k = stats["per_code"][c]
        rows.append([c, k["both"], k["human_only"], k["machine_only"], k["neither"],
                     f"{k['agree']:.1%}", f"{k['kappa']:.2f}"])
    L += [_table(["Code", "both", f"{h_name} only", f"{m_name} only", "neither", "agree", "kappa"], rows), ""]
    L += [f"### Most common confusions ({h_name} -> {m_name})", "",
          _table(["count", h_name, m_name], [[n_, h, m] for (h, m), n_ in stats["top_confusions"]]), ""]

    if adjudications:
        ver = Counter(a["verdict"] for a in adjudications)
        cat = Counter(a["category"] for a in adjudications)
        L += [f"## Agent adjudication ({len(adjudications)} disagreements)", "",
              _table(["Verdict", "count"], [[k, v] for k, v in ver.most_common()]), "",
              _table(["Category", "count"], [[k, v] for k, v in cat.most_common()]), ""]
    if synthesis:
        L += ["## Synthesis", "", synthesis["summary"], ""]
        for t in synthesis["themes"]:
            L += [f"### {t['title']}", "", t["description"], "",
                  f"Codes: {', '.join(t['codes']) or '-'}  ·  Examples: {', '.join(t['example_utt_ids']) or '-'}", ""]
        if synthesis["prompt_changes"]:
            L += ["### Suggested prompt changes", ""] + [f"- {x}" for x in synthesis["prompt_changes"]] + [""]
        if synthesis["codebook_changes"]:
            L += ["### Suggested codebook changes", ""] + [f"- {x}" for x in synthesis["codebook_changes"]] + [""]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(L), encoding="utf-8")
