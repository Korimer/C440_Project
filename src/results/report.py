"""Write the results report (markdown + tidy CSV) and the agreement figure."""
from __future__ import annotations

import csv
import math
from pathlib import Path

from .metrics import CODES, Row, Sheet, prevalence

# Lai et al. (2022) trained-annotator alpha, (Ego4D, YouTube) taken as a range.
LAI = {"ID": (0.87, 0.90), "ACC": (0.67, 0.74), "INT": (0.80, 0.90),
       "CFA": (0.71, 0.78), "DEF": (0.62, 0.80), "EVI": (0.60, 0.75)}
THRESHOLD = 0.6  # calibration target from the protocol


def _f(x: float, pct: bool = False) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "–"
    return f"{x:.1%}" if pct else f"{x:.2f}"


def _table(headers: list[str], rows: list[list[str]]) -> list[str]:
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    return out + ["| " + " | ".join(r) + " |" for r in rows]


def write_csv(rows: list[Row], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["comparison", "kind", "code", "alpha", "ci_low", "ci_high",
                    "kappa", "raw_agree", "n_units"])
        for r in rows:
            w.writerow([r.comparison, r.kind, r.code, *(f"{v:.4f}" for v in
                        (r.alpha, r.ci_low, r.ci_high, r.kappa, r.raw_agree)), r.n])


def human_range(rows: list[Row], code: str) -> tuple[float, float]:
    vals = [r.alpha for r in rows if r.kind == "human-human" and r.code == code
            and not math.isnan(r.alpha)]
    return (min(vals), max(vals)) if vals else (float("nan"), float("nan"))


def write_markdown(path: Path, game: str, sheets: list[Sheet], rows: list[Row],
                   units: list[str], stats: list[dict], warnings: list[str],
                   boot: int, figure: str | None) -> None:
    L = [f"# Agreement results: {game}", ""]
    L += ["Raters:", ""] + [f"- **{s.name}** ({s.kind}): `{s.path}`, "
                            f"{sum(v is not None for v in s.labels.values())} labeled rows"
                            for s in sheets] + [""]
    L += [f"{len(units)} units. Each strategy is scored as its own yes/no label; blank or "
          "\"not annotated\" rows count as missing.", ""]
    if warnings:
        L += ["**Unit warnings** (these sheets do not cover identical units):", ""]
        L += [f"- {w}" for w in warnings] + [""]

    # 1. Prevalence
    L += ["## Prevalence per rater", ""]
    prev = {s.name: prevalence(s) for s in sheets}
    L += _table(["Code", *prev], [[c, *(_f(prev[n][c], True) for n in prev)] for c in CODES])
    L += [""]

    # 2. Alpha by comparison
    comps = list(dict.fromkeys(r.comparison for r in rows))
    by = {(r.comparison, r.code): r for r in rows}
    ci_note = (f" 95% intervals: utterance-level bootstrap, B = {boot} (approximate; "
               "utterances within one game are not independent)." if boot else "")
    L += ["## Krippendorff's α per strategy", "",
          f"Cells show α [95% CI].{ci_note} Bold marks α ≥ {THRESHOLD}.", ""]

    def cell(r: Row) -> str:
        s = _f(r.alpha)
        if not math.isnan(r.alpha) and r.alpha >= THRESHOLD:
            s = f"**{s}**"
        return s + (f" [{_f(r.ci_low)}, {_f(r.ci_high)}]" if boot else "")

    L += _table(["Code", *comps], [[c, *(cell(by[(k, c)]) for k in comps)] for c in CODES])
    L += [""]

    # 3. Agent vs human range
    agent_pairs = [k for k in comps if by[(k, CODES[0])].kind == "agent-human"]
    if agent_pairs and any(r.kind == "human-human" for r in rows):
        L += ["## Agent–human α against the human–human range", "",
              "Human range = min–max of pairwise human–human α. The protocol's success test "
              "is agent–human agreement inside the human range; how \"inside\" is defined "
              "is still an open decision, so both numbers are shown.", ""]
        hdr = ["Code", "human range", *agent_pairs, "Lai et al."]
        body = []
        for c in CODES:
            lo, hi = human_range(rows, c)
            lai = f"{LAI[c][0]:.2f}–{LAI[c][1]:.2f}" if c in LAI else "–"
            body.append([c, f"{_f(lo)}–{_f(hi)}", *(_f(by[(k, c)].alpha) for k in agent_pairs), lai])
        L += _table(hdr, body) + [""]

    # 4. Pairwise kappa and raw agreement
    pairs = [k for k in comps if not math.isnan(by[(k, CODES[0])].kappa)]
    if pairs:
        L += ["## Pairwise Cohen's κ and raw agreement", ""]
        L += _table(["Code", *(f"{k} κ" for k in pairs), *(f"{k} raw" for k in pairs)],
                    [[c, *(_f(by[(k, c)].kappa) for k in pairs),
                      *(_f(by[(k, c)].raw_agree, True) for k in pairs)] for c in CODES])
        L += [""]

    # 5. Pipeline reliability
    for st in stats:
        L += [f"## Agent pipeline reliability: {', '.join(st['models'])}", "",
              f"`{st['labels_file']}` (prompt version {', '.join(st['prompt_versions'])})", ""]
        L += _table(["Metric", "Value"], [
            ["Turns attempted", str(st["turns_attempted"])],
            ["Labeled", str(st["labeled"])],
            ["Failed after all attempts", f"{st['failed']} ({_f(st['failure_rate'], True)})"],
            ["Labeled after ≥1 retry", str(st["retried"]) +
             ("" if st["attempts_logged"] else " (lower bound: older records did not log attempts)")],
            ["Auto-repaired outputs", str(st["auto_repaired"])],
            ["Attempts used", ", ".join(f"{k}: {v}" for k, v in st["attempts"].items())],
            ["Why retries were needed", ", ".join(f"{k}: {v}" for k, v in st["retry_reasons"].items()) or "–"],
            ["Why turns failed", ", ".join(f"{k}: {v}" for k, v in st["failure_kinds"].items()) or "–"],
        ]) + [""]

    if figure:
        L += ["## Figure", "", f"![Krippendorff's α per strategy]({figure})", ""]
    path.write_text("\n".join(L), encoding="utf-8")


def write_figure(rows: list[Row], path: Path) -> bool:
    """Dot plot: one row per strategy, one marker per comparison, Lai et al. as gray bands.
    Returns False (and writes nothing) when matplotlib is not installed."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return False

    comps = list(dict.fromkeys(r.comparison for r in rows))
    by = {(r.comparison, r.code): r for r in rows}
    markers = "os^Dvp*X"
    fig, ax = plt.subplots(figsize=(6.0, 3.6))
    for y, c in enumerate(CODES):
        if c in LAI:
            ax.hlines(y, *LAI[c], color="0.85", linewidth=7, zorder=0,
                      label="Lai et al. human α" if y == 0 else None)
    offsets = [(i - (len(comps) - 1) / 2) * 0.12 for i in range(len(comps))]
    for i, k in enumerate(comps):
        xs = [by[(k, c)].alpha for c in CODES]
        ys = [y + offsets[i] for y in range(len(CODES))]
        filled = by[(k, CODES[0])].kind in ("human-human", "all-humans")
        ax.scatter(xs, ys, marker=markers[i % len(markers)], s=28, label=k, zorder=2,
                   facecolors=None if filled else "none",
                   edgecolors=None if filled else f"C{i}", color=f"C{i}")
    ax.axvline(THRESHOLD, linestyle="--", color="0.5", linewidth=1, zorder=1,
               label=f"α = {THRESHOLD} target")
    ax.set_yticks(range(len(CODES)), CODES)
    ax.invert_yaxis()
    ax.set_xlim(-0.2, 1.0)
    ax.set_xlabel("Krippendorff's α")
    ax.legend(fontsize=6.5, loc="lower left", bbox_to_anchor=(1.01, 0), frameon=False)
    ax.grid(axis="x", color="0.92", zorder=0)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return True
