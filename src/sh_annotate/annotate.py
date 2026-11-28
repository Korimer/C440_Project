"""MVP annotator: turns JSONL in -> labels JSONL out, resumable.

Usage:
  python -m sh_annotate.annotate data/sample.jsonl --model qwen2.5:7b
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import ollama
from pydantic import ValidationError

from .keys import turn_fingerprint
from .schema import (
    AnnotatorOutput,
    Turn,
    UtteranceLabel,
    annotator_json_schema,
    evidence_problems,
    repair,
)


def short_error(e: Exception) -> str:
    """Compact error text for the retry prompt (no URLs, no input dumps)."""
    if isinstance(e, ValidationError):
        return "; ".join(
            f"{'.'.join(map(str, x['loc'])) or 'output'}: {x['msg']}" for x in e.errors()
        )
    return str(e)


class AnnotationFailed(RuntimeError):
    """Every attempt produced invalid or ungrounded output."""

    def __init__(self, reasons: list[str]):
        super().__init__(reasons[-1] if reasons else "no attempts made")
        self.reasons = reasons


def load_turns(path: Path) -> list[Turn]:
    with path.open() as f:
        return [Turn.model_validate_json(line) for line in f if line.strip()]


def build_context(history: list[Turn], n: int) -> str:
    recent = history[-n:]
    if not recent:
        return "(start of game)"
    return "\n".join(f"{t.speaker}: {t.text}" for t in recent)


def annotate_turn(
    client: ollama.Client,
    model: str,
    system: str,
    turn: Turn,
    context: str,
    num_ctx: int = 8192,
    max_attempts: int = 3,
) -> tuple[AnnotatorOutput, list[str]]:
    """Label one turn. Returns (output, reasons) where `reasons` lists why each earlier
    attempt was rejected, so len(reasons) + 1 is the number of attempts used.
    Raises AnnotationFailed (carrying every reason) when all attempts fail."""
    messages = [
        {"role": "system", "content": system},
        {
            "role": "user",
            "content": (
                f"Previous turns (context only, do not label these):\n{context}\n\n"
                f"Label THIS turn.\nSpeaker: {turn.speaker}\nText: {turn.text}"
            ),
        },
    ]
    reasons: list[str] = []
    for _ in range(max_attempts):
        resp = client.chat(
            model=model,
            messages=messages,
            format=annotator_json_schema(),
            options={"temperature": 0, "num_ctx": num_ctx},
        )
        raw = resp.message.content
        try:
            out = AnnotatorOutput.model_validate(repair(json.loads(raw)))
            problems = evidence_problems(out, turn)
            if not problems:
                return out, reasons
            err = "; ".join(problems)
        except ValueError as e:  # includes JSONDecodeError and ValidationError
            err = short_error(e)
        reasons.append(err)
        messages += [
            {"role": "assistant", "content": raw},
            {
                "role": "user",
                "content": f"Your output was invalid: {err}\n"
                "Return corrected JSON only. Evidence spans must be verbatim "
                "substrings of the turn text.",
            },
        ]
    raise AnnotationFailed(reasons)


def done_keys(path: Path, model: str, prompt_version: str
              ) -> tuple[set[tuple[str, str, str]], set[tuple[str, str]]]:
    """Return (reusable, seen).

    reusable: (session, turn_id, text_hash) of labels produced by THIS model with THIS
    prompt for exactly this turn text. Anything else in the file (old merge, other model,
    edited prompt, legacy record without text_hash) is not reused.
    seen: every (session, turn_id) present in the file, to report how many were ignored.
    """
    if not path.exists():
        return set(), set()
    reusable: set[tuple[str, str, str]] = set()
    seen: set[tuple[str, str]] = set()
    with path.open() as f:
        for line in f:
            if line.strip():
                d = json.loads(line)
                seen.add((d["session_id"], d["turn_id"]))
                if (d.get("text_hash") and d.get("model") == model
                        and d.get("prompt_version") == prompt_version):
                    reusable.add((d["session_id"], d["turn_id"], d["text_hash"]))
    return reusable, seen


def annotate_file(
    turns_path: Path,
    model: str = "qwen2.5:7b",
    prompt_path: Path = Path("prompts/annotator.md"),
    out_path: Path = Path("data/out/labels.jsonl"),
    context_turns: int = 5,
    num_ctx: int = 8192,
    limit: int | None = None,
) -> Path:
    """Annotate a turns JSONL; resumable. Returns the labels path."""
    system = prompt_path.read_text()
    prompt_version = hashlib.sha256(system.encode()).hexdigest()[:8]
    turns = load_turns(turns_path)
    if limit:
        turns = turns[:limit]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    errors_path = out_path.with_suffix(".errors.jsonl")
    done, seen = done_keys(out_path, model, prompt_version)
    n_stale = sum(1 for t in turns if (t.session_id, t.turn_id) in seen
                  and (t.session_id, t.turn_id, turn_fingerprint(t.speaker, t.text)) not in done)
    if n_stale:
        print(f"{n_stale} turns have older labels in {out_path.name} (different text, model or "
              f"prompt); they will be re-annotated and the old records ignored.", file=sys.stderr)
    client = ollama.Client()  # honors OLLAMA_HOST

    # Preflight: fail fast with a clear message instead of logging one error per turn.
    try:
        client.show(model)
    except ConnectionError:
        sys.exit("Cannot reach Ollama. Start it with: ollama-up")
    except ollama.ResponseError as e:
        if e.status_code == 404:
            installed = [m.model for m in client.list().models]
            sys.exit(
                f"Model '{model}' is not installed.\n"
                f"Pull it with: ollama pull {model}\n"
                f"Installed models: {', '.join(installed) or '(none)'}"
            )
        raise

    history: dict[str, list[Turn]] = {}
    n_ok = n_err = n_skip = n_retried = 0

    with out_path.open("a") as fout, errors_path.open("a") as ferr:
        for turn in turns:
            hist = history.setdefault(turn.session_id, [])
            context = build_context(hist, context_turns)
            hist.append(turn)

            fp = turn_fingerprint(turn.speaker, turn.text)
            if (turn.session_id, turn.turn_id, fp) in done:
                n_skip += 1
                continue
            try:
                out, reasons = annotate_turn(
                    client, model, system, turn, context, num_ctx
                )
                record = UtteranceLabel(
                    **out.model_dump(),
                    session_id=turn.session_id,
                    turn_id=turn.turn_id,
                    speaker=turn.speaker,
                    model=model,
                    prompt_version=prompt_version,
                    text_hash=fp,
                    attempts=len(reasons) + 1,
                    retry_reasons=reasons,
                )
                fout.write(record.model_dump_json() + "\n")
                fout.flush()
                n_ok += 1
                n_retried += bool(reasons)
            except ConnectionError:
                raise  # server went away: stop, don't log every remaining turn
            except ollama.ResponseError as e:
                if e.status_code == 404:
                    raise  # model vanished mid-run
                ferr.write(json.dumps({"session_id": turn.session_id,
                                       "turn_id": turn.turn_id,
                                       "error": str(e)[:500]}) + "\n")
                ferr.flush()
                n_err += 1
            except AnnotationFailed as e:  # all attempts rejected: log every reason
                ferr.write(json.dumps({"session_id": turn.session_id,
                                       "turn_id": turn.turn_id,
                                       "error": str(e)[:500],
                                       "attempts": len(e.reasons),
                                       "reasons": [r[:300] for r in e.reasons],
                                       "model": model,
                                       "prompt_version": prompt_version,
                                       "text_hash": fp}) + "\n")
                ferr.flush()
                n_err += 1
            except Exception as e:  # keep going; inspect the errors file later
                ferr.write(
                    json.dumps(
                        {"session_id": turn.session_id, "turn_id": turn.turn_id,
                         "error": str(e)[:500]}
                    )
                    + "\n"
                )
                ferr.flush()
                n_err += 1
            print(f"\r ok={n_ok} (retried {n_retried}) err={n_err} skipped={n_skip}",
                  end="", file=sys.stderr)
    print(file=sys.stderr)
    return out_path



def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("input", type=Path, help="JSONL of turns")
    ap.add_argument("--model", default="qwen2.5:7b")
    ap.add_argument("--prompt", type=Path, default=Path("prompts/annotator.md"))
    ap.add_argument("--out", type=Path, default=Path("data/out/labels.jsonl"))
    ap.add_argument("--context-turns", type=int, default=5,
                    help="preceding turns shown as context (protocol: 5)")
    ap.add_argument("--num-ctx", type=int, default=8192)
    ap.add_argument("--limit", type=int, help="only the first N turns (smoke tests)")
    a = ap.parse_args()
    annotate_file(a.input, a.model, a.prompt, a.out, a.context_turns, a.num_ctx, a.limit)


if __name__ == "__main__":
    main()
