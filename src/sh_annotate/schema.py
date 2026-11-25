from enum import Enum
from pydantic import BaseModel, Field

class Code(str, Enum):
    ID = "ID"; ACC = "ACC"; INT = "INT"; CFA = "CFA"
    DEF = "DEF"; EVI = "EVI"; NONE = "NONE"

class Phase(str, Enum):
    nomination = "nomination"; voting = "voting"; legislative = "legislative"
    executive_action = "executive_action"; post_round = "post_round"; unknown = "unknown"

class CodeLabel(BaseModel):
    code: Code
    subtype: str
    evidence_span: str            # verbatim, validated by string match

class UtteranceLabel(BaseModel):
    turn_id: str
    speaker: str
    target: str                   # player, "group", "all", "unclear"
    about_player: str | None = None
    labels: list[CodeLabel]
    primary_code: Code
    game_phase: Phase
    hedged: bool = False
    confidence: int = Field(ge=1, le=5)
    notes: str = ""
