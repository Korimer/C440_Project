"""LLM agents that explain *why* a human and a machine annotation differ.

Two roles, both local Ollama models by default (same stack as sh_annotate):

  Adjudicator   one call per differing unit. Sees the unit in conversational context,
                both label sets, the machine's own note and the codebook, and returns a
                structured verdict: who is more defensible, what kind of disagreement it
                is, and a one-line codebook/prompt fix.
  Synthesizer   one call over all adjudications (plus the agreement stats). Finds
                recurring themes and proposes concrete prompt / codebook changes.

Agents talk to the model through a plain callable `chat(messages, schema) -> str`, so
tests (or another backend) can swap it out. Output validation is hand-rolled to keep this
module free of extra dependencies; invalid JSON is retried with the error fed back.
"""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Callable

from .align import LABELS, Unit, label_str

Chat = Callable[[list[dict], dict], str]

VERDICTS = ["human_better", "machine_better", "both_defensible", "neither_correct"]
CATEGORIES = [
    "machine_overlabel",      # machine added a code the utterance doesn't support
    "machine_underlabel",     # machine missed a code that is clearly present
    "code_confusion",         # both saw a speech act but picked different codes
    "segmentation",           # boundaries differ (merged/split text changes the label)
    "asr_or_text_noise",      # transcript is garbled/truncated so labelling is unreliable
    "context_dependent",      # label hinges on earlier turns the machine/human used differently
    "codebook_ambiguity",     # codebook genuinely allows both readings
    "human_inconsistency",    # human label contradicts how similar turns were labelled
    "other",
]

ADJUDICATION_SCHEMA = {
    "type": "object",
    "properties": {
        "verdict": {"type": "string", "enum": VERDICTS},
        "category": {"type": "string", "enum": CATEGORIES},
        "explanation": {"type": "string", "description": "1-3 sentences, cite words from the utterance"},
        "codebook_fix": {"type": "string", "description": "One concrete rule that would prevent this disagreement; '' if none"},
        "confidence": {"type": "integer", "minimum": 1, "maximum": 5},
    },
    "required": ["verdict", "category", "explanation", "codebook_fix", "confidence"],
}

SYNTHESIS_SCHEMA = {
    "type": "object",
    "properties": {
        "summary": {"type": "string"},
        "themes": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "title": {"type": "string"},
                    "description": {"type": "string"},
                    "codes": {"type": "array", "items": {"type": "string", "enum": LABELS}},
                    "example_utt_ids": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["title", "description", "codes", "example_utt_ids"],
            },
        },
        "prompt_changes": {"type": "array", "items": {"type": "string"}},
        "codebook_changes": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["summary", "themes", "prompt_changes", "codebook_changes"],
}

ADJUDICATOR_SYSTEM = """\
You are an expert adjudicator for a dialogue-annotation project on the board game Secret Hitler.
Transcripts are spoken, ASR-derived and noisy. Each utterance may carry several of these codes:

{codebook}

A human annotator and an automatic (LLM) annotator labelled the same utterance and disagreed.
Decide who is more defensible *under the codebook*, and why. Rules:
- Judge only from the utterance and the preceding turns shown. Do not invent game state.
- "human_better"/"machine_better" only if one label set is clearly more correct; if the codebook
  allows both readings use "both_defensible" with category "codebook_ambiguity"; if neither fits, "neither_correct".
- The human is a reference, not an oracle: humans can be inconsistent or label from audio the
  transcript does not show. Say so when the text alone does not support the human label.
- Pick the single best `category`. `codebook_fix` is one actionable sentence (or "").
Return JSON only."""

SYNTHESIZER_SYSTEM = """\
You analyse disagreements between a human and a machine annotator on Secret Hitler dialogue
(codes: {codes}). You receive agreement statistics, counts of adjudicated error categories, and
sample adjudications. Identify the few recurring, *actionable* themes (not one theme per example),
say which codes are affected, cite example utterance ids taken from the input, and propose concrete
edits to (a) the machine annotator's prompt and (b) the codebook. Be specific and brief. Do not
invent ids or numbers that are not in the input. Return JSON only."""

DEFAULT_CODEBOOK = """\
ID  identity claim (party, role, denial, hedged)
ACC accusation (party_role, lying, suspicion, collusion)
INT interrogation / question (role, cards, vote_action, reasoning, rhetorical)
CFA call for action (vote_ja, vote_nein, nominate, veto, execute, investigate, special_election, other)
DEF defence (self, other, decision)
EVI evidence (policy_claim, investigation_result, vote_record, deck_math, board_state, power_info)
NONE chitchat / procedural / reaction / agreement-only / unintelligible (never combined with another code)"""


def load_codebook(path: str | Path | None) -> str:
    """Use the project's annotator prompt as the codebook when it exists, else a built-in summary."""
    if path and Path(path).exists():
        return Path(path).read_text()
    return DEFAULT_CODEBOOK


# ------------------------------------------------------------------ plumbing

def ollama_chat(model: str, num_ctx: int = 8192) -> Chat:
    """Build a `chat` callable on a local Ollama server, with the same preflight as annotate.py."""
    import ollama

    client = ollama.Client()  # honors OLLAMA_HOST
    try:
        client.show(model)
    except ConnectionError:
        sys.exit("Cannot reach Ollama. Start it with: ollama-up")
    except ollama.ResponseError as e:
        if e.status_code == 404:
            installed = [m.model for m in client.list().models]
            sys.exit(f"Model '{model}' is not installed.\nPull it with: ollama pull {model}\n"
                     f"Installed models: {', '.join(installed) or '(none)'}")
        raise

    def chat(messages: list[dict], schema: dict) -> str:
        resp = client.chat(model=model, messages=messages, format=schema,
                           options={"temperature": 0, "num_ctx": num_ctx})
        return resp.message.content

    return chat


def _validate(data: object, schema: dict, path: str = "output") -> list[str]:
    """Tiny JSON-schema subset: object/array/string/integer, enum, required, min/max."""
    t = schema.get("type")
    errs: list[str] = []
    if t == "object":
        if not isinstance(data, dict):
            return [f"{path}: expected object"]
        for k in schema.get("required", []):
            if k not in data:
                errs.append(f"{path}.{k}: missing")
        for k, sub in schema.get("properties", {}).items():
            if k in data:
                errs += _validate(data[k], sub, f"{path}.{k}")
    elif t == "array":
        if not isinstance(data, list):
            return [f"{path}: expected array"]
        for i, v in enumerate(data):
            errs += _validate(v, schema.get("items", {}), f"{path}[{i}]")
    elif t == "string":
        if not isinstance(data, str):
            return [f"{path}: expected string"]
    elif t == "integer":
        if not isinstance(data, int) or isinstance(data, bool):
            return [f"{path}: expected integer"]
        if "minimum" in schema and data < schema["minimum"]:
            errs.append(f"{path}: below {schema['minimum']}")
        if "maximum" in schema and data > schema["maximum"]:
            errs.append(f"{path}: above {schema['maximum']}")
    if "enum" in schema and data not in schema["enum"]:
        errs.append(f"{path}: {data!r} not one of {schema['enum']}")
    return errs


def call_json(chat: Chat, system: str, user: str, schema: dict, max_attempts: int = 3) -> dict:
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    err = ""
    for _ in range(max_attempts):
        raw = chat(messages, schema)
        try:
            data = json.loads(raw)
            problems = _validate(data, schema)
            if not problems:
                return data
            err = "; ".join(problems)
        except ValueError as e:
            err = f"invalid JSON: {e}"
        messages += [{"role": "assistant", "content": raw},
                     {"role": "user", "content": f"Your output was invalid: {err}\nReturn corrected JSON only."}]
    raise RuntimeError(err)


# ------------------------------------------------------------------ adjudicator

def build_unit_prompt(unit: Unit, context: list[Unit], h_name: str, m_name: str) -> str:
    ctx = "\n".join(f"{u.speaker}: {u.text}" for u in context) or "(start of game)"
    lines = [
        f"Previous turns (context only):\n{ctx}",
        "",
        f"Utterance under review  [{unit.time}]  {unit.speaker}: {unit.text}",
    ]
    if unit.kind != "1:1":
        lines.append(f"(Alignment note: {m_name} labelled {len(unit.machine)} separate fragments; "
                     f"{h_name} labelled them as one merged turn.)")
    lines += [
        f"{h_name} labels: {label_str(unit.h_labels)}",
        f"{m_name} labels: {label_str(unit.m_labels)}",
        f"Disagreement on: {', '.join(unit.differing)}",
    ]
    notes = [r.note for r in unit.machine if r.note]
    if notes:
        lines.append(f"{m_name} note: {' / '.join(notes)[:500]}")
    if any(r.unsure for r in unit.machine):
        lines.append(f"{m_name} flagged this row as unsure.")
    if any(r.unsure for r in unit.human) or any(r.note for r in unit.human):
        lines.append(f"{h_name} note: {' / '.join(r.note for r in unit.human if r.note)[:300]} "
                     f"{'(flagged unsure)' if any(r.unsure for r in unit.human) else ''}".strip())
    return "\n".join(lines)


def adjudicate_units(
    chat: Chat,
    units: list[Unit],
    out_path: Path,
    codebook: str,
    h_name: str = "Human",
    m_name: str = "Machine",
    context_turns: int = 6,
    limit: int | None = None,
    only_codes: set[str] | None = None,
) -> list[dict]:
    """Adjudicate every differing unit; resumable via out_path (JSONL keyed by unit_id)."""
    system = ADJUDICATOR_SYSTEM.format(codebook=codebook.strip())
    done: dict[str, dict] = {}
    if out_path.exists():
        for line in out_path.read_text().splitlines():
            if line.strip():
                d = json.loads(line)
                done[d["unit_id"]] = d

    # context = previous human-anchored units, in game order
    anchored = [u for u in units if u.human]
    index = {u.unit_id: i for i, u in enumerate(anchored)}
    todo = [u for u in anchored if u.is_diff and (not only_codes or only_codes & set(u.differing))]
    if limit:
        todo = todo[:limit]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    n_ok = n_err = n_skip = 0
    results: list[dict] = []
    with out_path.open("a", encoding="utf-8") as f:
        for u in todo:
            if u.unit_id in done:
                results.append(done[u.unit_id])
                n_skip += 1
                continue
            i = index[u.unit_id]
            ctx = anchored[max(0, i - context_turns):i]
            try:
                verdict = call_json(chat, system, build_unit_prompt(u, ctx, h_name, m_name),
                                    ADJUDICATION_SCHEMA)
                rec = {
                    "unit_id": u.unit_id, "time": u.time, "speaker": u.speaker, "text": u.text,
                    "kind": u.kind, "human_labels": label_str(u.h_labels),
                    "machine_labels": label_str(u.m_labels), "differing": ",".join(u.differing),
                    **verdict,
                }
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
                results.append(rec)
                n_ok += 1
            except (ConnectionError, KeyboardInterrupt):
                raise
            except Exception as e:  # log and continue; rerun resumes
                print(f"\n{u.unit_id}: {str(e)[:200]}", file=sys.stderr)
                n_err += 1
            print(f"\r adjudicated ok={n_ok} err={n_err} resumed={n_skip}/{len(todo)}",
                  end="", file=sys.stderr)
    print(file=sys.stderr)
    return results


# ------------------------------------------------------------------ synthesizer

def build_synthesis_prompt(stats: dict, adjudications: list[dict], per_bucket: int = 4) -> str:
    cat = Counter(a["category"] for a in adjudications)
    ver = Counter(a["verdict"] for a in adjudications)
    lines = ["Agreement per code (both / human-only / machine-only / kappa):"]
    for c, k in stats["per_code"].items():
        lines.append(f"  {c}: {k['both']} / {k['human_only']} / {k['machine_only']} / {k['kappa']:.2f}")
    lines += ["", "Most common label confusions (human -> machine: count):"]
    lines += [f"  {h} -> {m}: {n}" for (h, m), n in stats["top_confusions"][:10]]
    lines += ["", f"Adjudicated {len(adjudications)} disagreements.",
              f"Verdicts: {dict(ver)}", f"Categories: {dict(cat)}", "", "Sample adjudications:"]
    buckets: dict[str, list[dict]] = defaultdict(list)
    for a in adjudications:
        buckets[a["category"]].append(a)
    for c, items in sorted(buckets.items(), key=lambda kv: -len(kv[1])):
        items = sorted(items, key=lambda a: -a["confidence"])[:per_bucket]
        for a in items:
            lines.append(f"- [{c}] {a['unit_id']} human={a['human_labels']} machine={a['machine_labels']} "
                         f"text={a['text'][:140]!r} -> {a['verdict']}: {a['explanation'][:200]} "
                         f"| fix: {a['codebook_fix'][:160]}")
    return "\n".join(lines)


def synthesize(chat: Chat, stats: dict, adjudications: list[dict]) -> dict:
    if not adjudications:
        return {"summary": "No disagreements were adjudicated.", "themes": [],
                "prompt_changes": [], "codebook_changes": []}
    system = SYNTHESIZER_SYSTEM.format(codes=", ".join(LABELS))
    return call_json(chat, system, build_synthesis_prompt(stats, adjudications), SYNTHESIS_SCHEMA)
