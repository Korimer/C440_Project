#!/usr/bin/env python3
"""
Compare two annotation CSVs that share the same utterances and differ only in
the binary label columns (ID, ACC, INT, CFA, DEF, EVI, NONE).

Usage:
    python compare_annotations.py file_a.csv file_b.csv
    python compare_annotations.py file_a.csv file_b.csv --out diffs.csv
    python compare_annotations.py a.csv b.csv --names Alice Bob
"""
import argparse
import csv
import sys

LABELS = ["ID", "ACC", "INT", "CFA", "DEF", "EVI", "NONE"]
TRUTHY = {"1", "1.0", "true", "t", "yes", "y", "x"}


def is_on(value):
    return (value or "").strip().lower() in TRUTHY


def load(path):
    """Return (ordered list of utt_ids, dict utt_id -> row)."""
    rows, order = {}, []
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        missing = [c for c in ["utt_id"] + LABELS if c not in (reader.fieldnames or [])]
        if missing:
            sys.exit(f"{path}: missing required columns: {missing}")
        for row in reader:
            uid = row["utt_id"].strip()
            if uid in rows:
                print(f"WARNING: duplicate utt_id {uid} in {path}; keeping last", file=sys.stderr)
            else:
                order.append(uid)
            rows[uid] = row
    return order, rows


def label_str(row):
    on = [l for l in LABELS if is_on(row[l])]
    return "+".join(on) if on else "(none set)"


def cohens_kappa(both, only_a, only_b, neither):
    n = both + only_a + only_b + neither
    if n == 0:
        return float("nan")
    po = (both + neither) / n
    pa = (both + only_a) / n
    pb = (both + only_b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("file_a")
    ap.add_argument("file_b")
    ap.add_argument("--names", nargs=2, default=["A", "B"], metavar=("NAME_A", "NAME_B"),
                    help="display names for the two files")
    ap.add_argument("--out", help="optional CSV path to write the list of differences")
    args = ap.parse_args()
    na, nb = args.names

    order_a, a = load(args.file_a)
    order_b, b = load(args.file_b)

    only_in_a = [u for u in order_a if u not in b]
    only_in_b = [u for u in order_b if u not in a]
    common = [u for u in order_a if u in b]

    diffs = []
    text_mismatch = []
    counts = {l: {"both": 0, "a_only": 0, "b_only": 0, "neither": 0} for l in LABELS}
    exact_match = 0

    for uid in common:
        ra, rb = a[uid], b[uid]
        if (ra.get("text", "") != rb.get("text", "")) or (ra.get("speaker", "") != rb.get("speaker", "")):
            text_mismatch.append(uid)

        differing = []
        for l in LABELS:
            va, vb = is_on(ra[l]), is_on(rb[l])
            key = "both" if va and vb else "a_only" if va else "b_only" if vb else "neither"
            counts[l][key] += 1
            if va != vb:
                differing.append(l)

        if differing:
            diffs.append({
                "utt_id": uid,
                "time": ra.get("time", ""),
                "speaker": ra.get("speaker", ""),
                "text": ra.get("text", ""),
                f"labels_{na}": label_str(ra),
                f"labels_{nb}": label_str(rb),
                "differing_columns": ",".join(differing),
            })
        else:
            exact_match += 1

    # ---- Per-utterance differences ----
    print(f"=== Differences ({len(diffs)} of {len(common)} shared utterances) ===\n")
    for d in diffs:
        print(f"{d['utt_id']}  [{d['time']}]  {d['speaker']}: {d['text']}")
        print(f"    {na}: {d[f'labels_{na}']}")
        print(f"    {nb}: {d[f'labels_{nb}']}")
        print(f"    differs in: {d['differing_columns']}\n")

    # ---- Warnings about structural problems ----
    if only_in_a:
        print(f"WARNING: {len(only_in_a)} utt_id(s) only in {na}: {', '.join(only_in_a[:10])}"
              + (" ..." if len(only_in_a) > 10 else ""))
    if only_in_b:
        print(f"WARNING: {len(only_in_b)} utt_id(s) only in {nb}: {', '.join(only_in_b[:10])}"
              + (" ..." if len(only_in_b) > 10 else ""))
    if text_mismatch:
        print(f"WARNING: speaker/text differ for {len(text_mismatch)} utt_id(s): "
              f"{', '.join(text_mismatch[:10])}" + (" ..." if len(text_mismatch) > 10 else ""))

    # ---- Summary ----
    n = len(common)
    print("\n=== Summary ===")
    if n:
        print(f"Utterances compared:        {n}")
        print(f"Identical labels:           {exact_match} ({exact_match / n:.1%})")
        print(f"Differing labels:           {len(diffs)} ({len(diffs) / n:.1%})\n")

    header = f"{'Label':<6}{'both':>6}{f'{na} only':>10}{f'{nb} only':>10}{'neither':>9}{'agree%':>9}{'kappa':>8}"
    print(header)
    print("-" * len(header))
    for l in LABELS:
        c = counts[l]
        tot = sum(c.values())
        agree = (c["both"] + c["neither"]) / tot if tot else float("nan")
        k = cohens_kappa(c["both"], c["a_only"], c["b_only"], c["neither"])
        print(f"{l:<6}{c['both']:>6}{c['a_only']:>10}{c['b_only']:>10}{c['neither']:>9}"
              f"{agree:>9.1%}{k:>8.3f}")

    if args.out and diffs:
        with open(args.out, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(diffs[0].keys()))
            w.writeheader()
            w.writerows(diffs)
        print(f"\nWrote {len(diffs)} differences to {args.out}")


if __name__ == "__main__":
    main()
