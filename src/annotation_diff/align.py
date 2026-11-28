"""Align a human-annotated CSV with a machine-annotated CSV and compute label diffs.

The two files rarely share row boundaries: the human pass merges ASR fragments into
one turn (source_ids = "wx_00016;wx_00017"), while a machine pass may be run on the
unmerged fragments (or on a different merge). So rows are aligned by *shared source
ids*, not by utt_id: rows connected through any common source id form one "unit".
A unit's label set per side is the union of that side's rows (NONE is dropped when a
substantive code is also present, mirroring schema.repair()).

Pure standard library.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path

LABELS = ["ID", "ACC", "INT", "CFA", "DEF", "EVI", "NONE"]
_TRUTHY = {"1", "1.0", "true", "t", "yes", "y", "x"}


def is_on(value: str | None) -> bool:
    return (value or "").strip().lower() in _TRUTHY


@dataclass
class Row:
    utt_id: str
    time: str
    speaker: str
    text: str
    labels: frozenset[str]
    unsure: bool
    note: str
    source_ids: tuple[str, ...]


@dataclass
class Unit:
    """One aligned comparison unit (>=1 human rows and >=1 machine rows, or one side only)."""
    unit_id: str
    human: list[Row] = field(default_factory=list)
    machine: list[Row] = field(default_factory=list)
    order: int = 0  # position in the human file (machine-only units sort by their own index)

    @property
    def kind(self) -> str:
        if not self.human:
            return "machine_only"
        if not self.machine:
            return "human_only"
        if len(self.human) == 1 and len(self.machine) == 1:
            return "1:1"
        return f"{len(self.human)}h:{len(self.machine)}m"

    @staticmethod
    def _merge(rows: list[Row]) -> frozenset[str]:
        got = set().union(*(r.labels for r in rows)) if rows else set()
        if len(got) > 1:
            got.discard("NONE")
        return frozenset(got)

    @property
    def h_labels(self) -> frozenset[str]:
        return self._merge(self.human)

    @property
    def m_labels(self) -> frozenset[str]:
        return self._merge(self.machine)

    @property
    def differing(self) -> list[str]:
        return [c for c in LABELS if (c in self.h_labels) != (c in self.m_labels)]

    @property
    def is_diff(self) -> bool:
        return bool(self.human and self.machine and self.differing)

    @property
    def text(self) -> str:
        rows = self.human or self.machine
        return " ".join(r.text for r in rows).strip()

    @property
    def speaker(self) -> str:
        rows = self.human or self.machine
        return rows[0].speaker if rows else ""

    @property
    def time(self) -> str:
        rows = self.human or self.machine
        return rows[0].time if rows else ""


def label_str(labels: frozenset[str] | set[str]) -> str:
    on = [c for c in LABELS if c in labels]
    return "+".join(on) if on else "(none set)"


def load_rows(path: str | Path) -> list[Row]:
    rows: list[Row] = []
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        missing = [c for c in ["utt_id", "text", *LABELS] if c not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"{path}: missing required columns {missing}")
        for r in reader:
            uid = (r["utt_id"] or "").strip()
            src = tuple(s.strip() for s in (r.get("source_ids") or "").split(";") if s.strip()) or (uid,)
            rows.append(Row(
                utt_id=uid,
                time=(r.get("time") or "").strip(),
                speaker=(r.get("speaker") or "").strip(),
                text=(r.get("text") or "").strip(),
                labels=frozenset(c for c in LABELS if is_on(r.get(c))),
                unsure=is_on(r.get("unsure")),
                note=(r.get("note") or "").strip(),
                source_ids=src,
            ))
    return rows


def align(human: list[Row], machine: list[Row]) -> list[Unit]:
    """Group rows from both files into units via shared source ids (union-find)."""
    nodes = [("h", i) for i in range(len(human))] + [("m", i) for i in range(len(machine))]
    parent = {n: n for n in nodes}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    owner: dict[str, tuple[str, int]] = {}
    for side, rows in (("h", human), ("m", machine)):
        for i, r in enumerate(rows):
            for s in r.source_ids:
                if s in owner:
                    parent[find((side, i))] = find(owner[s])
                else:
                    owner[s] = (side, i)

    groups: dict[tuple[str, int], Unit] = {}
    for side, rows in (("h", human), ("m", machine)):
        for i, r in enumerate(rows):
            u = groups.setdefault(find((side, i)), Unit(unit_id=""))
            (u.human if side == "h" else u.machine).append(r)

    # human-anchored units first in human order, then machine-only units in machine order
    units = list(groups.values())
    h_pos = {id(r): i for i, r in enumerate(human)}
    m_pos = {id(r): i for i, r in enumerate(machine)}

    def sort_key(u: Unit):
        if u.human:
            return (0, min(h_pos[id(r)] for r in u.human))
        return (1, min(m_pos[id(r)] for r in u.machine))

    units.sort(key=sort_key)
    for n, u in enumerate(units):
        u.order = n
        first = (u.human or u.machine)[0]
        u.unit_id = first.utt_id
    return units


# ---------------------------------------------------------------- statistics

def cohens_kappa(both: int, a_only: int, b_only: int, neither: int) -> float:
    n = both + a_only + b_only + neither
    if n == 0:
        return float("nan")
    po = (both + neither) / n
    pa, pb = (both + a_only) / n, (both + b_only) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)


def compute_stats(units: list[Unit]) -> dict:
    both = [u for u in units if u.human and u.machine]
    per_code = {}
    for c in LABELS:
        k = {"both": 0, "human_only": 0, "machine_only": 0, "neither": 0}
        for u in both:
            h, m = c in u.h_labels, c in u.m_labels
            k["both" if h and m else "human_only" if h else "machine_only" if m else "neither"] += 1
        tot = sum(k.values())
        k["agree"] = (k["both"] + k["neither"]) / tot if tot else float("nan")
        k["kappa"] = cohens_kappa(k["both"], k["human_only"], k["machine_only"], k["neither"])
        per_code[c] = k

    pairs: dict[tuple[str, str], int] = {}
    for u in both:
        if u.is_diff:
            key = (label_str(u.h_labels), label_str(u.m_labels))
            pairs[key] = pairs.get(key, 0) + 1

    n_diff = sum(u.is_diff for u in both)
    return {
        "units": len(units),
        "compared": len(both),
        "identical": len(both) - n_diff,
        "differing": n_diff,
        "human_only_units": sum(1 for u in units if not u.machine),
        "machine_only_units": sum(1 for u in units if not u.human),
        "merged_units": sum(1 for u in both if u.kind != "1:1"),
        "per_code": per_code,
        "top_confusions": sorted(pairs.items(), key=lambda kv: -kv[1])[:12],
    }
