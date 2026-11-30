"""Agreement metrics for multi-label annotation sheets. Standard library only.

Every strategy is scored as its own yes/no label per utterance. A rater who left a
row completely blank (or an agent row exported as "not annotated") is treated as
missing for that utterance, not as "no strategy".
"""
from __future__ import annotations

import csv
import random
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

CODES = ["ID", "ACC", "INT", "CFA", "DEF", "EVI", "NONE"]
TRUTHY = {"1", "1.0", "true", "t", "yes", "y", "x"}


def is_on(value: str | None) -> bool:
    return (value or "").strip().lower() in TRUTHY


@dataclass
class Sheet:
    """One rater's labels: utt_id -> set of codes, or None when the row is missing."""
    name: str
    kind: str                      # "human" or "agent"
    path: Path
    labels: dict[str, frozenset[str] | None]
    order: list[str]
    texts: dict[str, str]


def load_sheet(name: str, path: str | Path, kind: str) -> Sheet:
    path = Path(path)
    with path.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        missing = [c for c in ["utt_id", *CODES] if c not in (reader.fieldnames or [])]
        if missing:
            raise SystemExit(f"{path}: missing columns {missing} "
                             f"(first header cell is {(reader.fieldnames or ['?'])[0]!r})")
        labels, order, texts = {}, [], {}
        for r in reader:
            uid = (r["utt_id"] or "").strip()
            if not uid:
                continue
            got = frozenset(c for c in CODES if is_on(r.get(c)))
            not_annotated = (r.get("note") or "").strip() == "not annotated"
            labels[uid] = None if (not got or not_annotated) else got
            order.append(uid)
            texts[uid] = (r.get("text") or "").strip()
    return Sheet(name, kind, path, labels, order, texts)


def kripp_alpha_binary(ratings: list[list[int]]) -> float:
    """Krippendorff's alpha (nominal) for 0/1 data with any number of raters per unit.

    ratings[u] holds the values the raters gave unit u; units with fewer than two
    ratings are unpairable and skipped. alpha = 1 - (n - 1) * o01 / (n0 * n1), where
    o01 counts disagreeing rating pairs, each rating weighted 1 / (m_u - 1) so that
    every rating contributes a total weight of 1.
    """
    o01 = n0 = n1 = 0.0
    for r in ratings:
        m = len(r)
        if m < 2:
            continue
        k1 = sum(r)
        k0 = m - k1
        o01 += k0 * k1 / (m - 1)
        n0 += k0
        n1 += k1
    n = n0 + n1
    if n0 == 0 or n1 == 0:
        return float("nan")        # every rating identical: alpha undefined
    return 1 - (n - 1) * o01 / (n0 * n1)


def cohen_kappa(a: list[int], b: list[int]) -> float:
    n = len(a)
    if n == 0:
        return float("nan")
    po = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return float("nan") if pe == 1 else (po - pe) / (1 - pe)


def ratings_for(sheets: list[Sheet], code: str, units: list[str]) -> list[list[int]]:
    """Per unit, the 0/1 values for `code` from every sheet that labeled that unit."""
    return [[int(code in s.labels[u]) for s in sheets if s.labels.get(u) is not None]
            for u in units]


def bootstrap_ci(sheets: list[Sheet], code: str, units: list[str], b: int = 1000,
                 seed: int = 0) -> tuple[float, float]:
    """95% percentile interval, resampling utterances. Approximate: utterances within a
    game are not independent, so this understates uncertainty compared with the
    game-level bootstrap the protocol calls for (which needs several games)."""
    rng = random.Random(seed)
    base = ratings_for(sheets, code, units)
    stats = []
    for _ in range(b):
        sample = [base[rng.randrange(len(base))] for _ in base]
        a = kripp_alpha_binary(sample)
        if a == a:  # skip nan
            stats.append(a)
    if not stats:
        return float("nan"), float("nan")
    stats.sort()
    return stats[int(0.025 * len(stats))], stats[min(len(stats) - 1, int(0.975 * len(stats)))]


@dataclass
class Row:
    comparison: str      # e.g. "all humans", "nick vs meghan"
    kind: str            # "human-human", "agent-human", "agent-agent", "all-humans"
    code: str
    alpha: float
    ci_low: float
    ci_high: float
    kappa: float         # pairwise comparisons only
    raw_agree: float     # pairwise comparisons only
    n: int               # units with at least two ratings


def pair_kind(a: Sheet, b: Sheet) -> str:
    kinds = {a.kind, b.kind}
    return "human-human" if kinds == {"human"} else "agent-agent" if kinds == {"agent"} else "agent-human"


def agreement_table(sheets: list[Sheet], b: int = 1000) -> tuple[list[Row], list[str]]:
    """Alpha for all humans together and for every pair of sheets, per code."""
    units = list(dict.fromkeys(u for s in sheets for u in s.order))
    rows: list[Row] = []
    humans = [s for s in sheets if s.kind == "human"]
    groups: list[tuple[str, str, list[Sheet]]] = []
    if len(humans) > 2:
        groups.append(("all humans", "all-humans", humans))
    for a, c in combinations(sheets, 2):
        groups.append((f"{a.name} vs {c.name}", pair_kind(a, c), [a, c]))

    for label, kind, group in groups:
        for code in CODES:
            r = ratings_for(group, code, units)
            n = sum(len(x) >= 2 for x in r)
            lo, hi = bootstrap_ci(group, code, units, b) if b else (float("nan"),) * 2
            kappa = raw = float("nan")
            if len(group) == 2:
                both = [u for u in units if all(s.labels.get(u) is not None for s in group)]
                xa = [int(code in group[0].labels[u]) for u in both]
                xb = [int(code in group[1].labels[u]) for u in both]
                kappa = cohen_kappa(xa, xb)
                raw = sum(x == y for x, y in zip(xa, xb)) / len(both) if both else float("nan")
            rows.append(Row(label, kind, code, kripp_alpha_binary(r), lo, hi, kappa, raw, n))
    return rows, units


def prevalence(sheet: Sheet) -> dict[str, float]:
    got = [v for v in sheet.labels.values() if v is not None]
    return {c: (sum(c in v for v in got) / len(got) if got else float("nan")) for c in CODES}


def _norm(text: str) -> str:
    return " ".join(text.split())  # ignore line-ending and spacing differences


def unit_checks(sheets: list[Sheet]) -> list[str]:
    """Warnings when sheets do not cover the same units with the same text."""
    ref = sheets[0]
    out = []
    for s in sheets[1:]:
        shared = set(ref.labels) & set(s.labels)
        only = len(set(s.labels) - set(ref.labels))
        diff_text = sum(_norm(ref.texts[u]) != _norm(s.texts[u]) for u in shared)
        if only or len(shared) < len(ref.labels) or diff_text:
            out.append(f"{s.name}: {len(shared)} of {len(ref.labels)} utt_ids shared with "
                       f"{ref.name}, {only} extra, {diff_text} with different text")
    return out
