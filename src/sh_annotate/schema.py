"""Schema for Secret Hitler utterance annotation (codebook v0.1).

Three layers:
  Turn             - input transcript row (timestamps optional)
  AnnotatorOutput  - what the LLM generates (no IDs; the pipeline knows those)
  UtteranceLabel   - AnnotatorOutput + provenance, what you store
"""
from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, Field, model_validator

CODEBOOK_VERSION = "0.1"


class Code(str, Enum):
    ID = "ID"
    ACC = "ACC"
    INT = "INT"
    CFA = "CFA"
    DEF = "DEF"
    EVI = "EVI"
    NONE = "NONE"


class Phase(str, Enum):
    nomination = "nomination"
    voting = "voting"
    legislative = "legislative"
    executive_action = "executive_action"
    post_round = "post_round"
    unknown = "unknown"


# Allowed subtypes per code. Checked after generation, not at decode time.
SUBTYPES: dict[Code, set[str]] = {
    Code.ID: {"party", "role", "denial", "hedged"},
    Code.ACC: {"party_role", "lying", "suspicion", "collusion"},
    Code.INT: {"role", "cards", "vote_action", "reasoning", "rhetorical"},
    Code.CFA: {"vote_ja", "vote_nein", "nominate", "veto", "execute",
               "investigate", "special_election", "other"},
    Code.DEF: {"self", "other", "decision"},
    Code.EVI: {"policy_claim", "investigation_result", "vote_record",
               "deck_math", "board_state", "power_info"},
    Code.NONE: {"chitchat", "procedural", "reaction", "agreement_only",
                "unintelligible"},
}


class Turn(BaseModel):
    """One transcript row. start/end are optional; never rely on them."""
    session_id: str
    turn_id: str
    speaker: str
    text: str
    start: float | None = None
    end: float | None = None
    # Diarization uncertainty and provenance (empty for clean transcripts)
    speaker_candidates: list[str] = Field(default_factory=list)
    source_ids: list[str] = Field(default_factory=list)


class CodeLabel(BaseModel):
    code: Code
    subtype: str
    evidence_span: str = Field(description="Verbatim quote from the turn text")


class AnnotatorOutput(BaseModel):
    """The schema you hand to the LLM."""
    target: str = Field(description="A player name, 'group', 'all', or 'unclear'")
    about_player: str | None = None
    labels: list[CodeLabel] = Field(min_length=1)
    primary_code: Code
    game_phase: Phase = Phase.unknown
    hedged: bool = False
    confidence: int = Field(ge=1, le=5)
    notes: str = ""

    @model_validator(mode="after")
    def _consistency(self) -> "AnnotatorOutput":
        codes = [lab.code for lab in self.labels]
        if self.primary_code not in codes:
            raise ValueError("primary_code must appear in labels")
        if Code.NONE in codes and len(codes) > 1:
            raise ValueError("NONE cannot be combined with another code")
        if len(set(codes)) != len(codes):
            raise ValueError("each code may appear at most once per utterance")
        for lab in self.labels:
            if lab.subtype not in SUBTYPES[lab.code]:
                raise ValueError(
                    f"subtype '{lab.subtype}' not allowed for {lab.code.value}; "
                    f"choose from {sorted(SUBTYPES[lab.code])}"
                )
        return self


class UtteranceLabel(AnnotatorOutput):
    """Stored record: model output plus provenance."""
    session_id: str
    turn_id: str
    speaker: str
    model: str
    prompt_version: str
    codebook_version: str = CODEBOOK_VERSION
    text_hash: str = ""  # keys.turn_fingerprint(speaker, text); "" on legacy records
    attempts: int = 1  # model calls used; 1 on legacy records (count was not logged)
    retry_reasons: list[str] = Field(default_factory=list)  # why each rejected attempt failed


def _norm(s: str) -> str:
    return " ".join(s.split()).lower()


def evidence_problems(out: AnnotatorOutput, turn: Turn) -> list[str]:
    """Return a list of problems; empty means every span is in the turn text.

    Whitespace and case are normalized, nothing else, so a paraphrase fails.
    """
    haystack = _norm(turn.text)
    problems = []
    for lab in out.labels:
        if lab.code is Code.NONE:
            continue  # NONE may carry an empty or short span
        if not lab.evidence_span.strip():
            problems.append(f"{lab.code.value}: empty evidence_span")
        elif _norm(lab.evidence_span) not in haystack:
            problems.append(
                f"{lab.code.value}: span not found in turn: {lab.evidence_span!r}"
            )
    return problems


def annotator_json_schema() -> dict:
    """JSON schema to pass as Ollama's `format` argument."""
    return AnnotatorOutput.model_json_schema()


def repair(data: dict) -> dict:
    """Deterministic fixes for common model slips, applied before validation.

    - duplicate codes: keep the first
    - NONE combined with other codes: drop NONE (the substantive codes win)
    - primary_code missing from labels: use the first remaining code
    Every fix is recorded in `notes` so repaired labels can be audited:
      jq 'select(.notes | contains("auto-repaired"))' data/out/labels.jsonl
    """
    labels = data.get("labels")
    if not isinstance(labels, list):
        return data
    fixes: list[str] = []

    seen: set = set()
    kept = []
    for lab in labels:
        code = lab.get("code") if isinstance(lab, dict) else None
        if code in seen:
            fixes.append(f"dropped duplicate {code}")
            continue
        seen.add(code)
        kept.append(lab)

    if len(kept) > 1 and any(isinstance(l, dict) and l.get("code") == "NONE" for l in kept):
        kept = [l for l in kept if not (isinstance(l, dict) and l.get("code") == "NONE")]
        fixes.append("dropped NONE alongside other codes")

    data["labels"] = kept
    codes = [l.get("code") for l in kept if isinstance(l, dict)]
    if codes and data.get("primary_code") not in codes:
        fixes.append(f"primary_code {data.get('primary_code')!r} -> {codes[0]!r}")
        data["primary_code"] = codes[0]

    if fixes:
        note = (data.get("notes") or "").strip()
        data["notes"] = f"{note} [auto-repaired: {'; '.join(fixes)}]".strip()
    return data
