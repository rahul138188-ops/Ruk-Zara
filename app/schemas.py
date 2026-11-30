from typing import Literal
from pydantic import BaseModel, Field, field_validator


class TextInput(BaseModel):
    text: str = Field(min_length=1, max_length=3600)

    @field_validator("text")
    @classmethod
    def reject_blank(cls, value):
        if not value.strip():
            raise ValueError("Enter a conversation first.")
        return value.strip()


Level = Literal["LOW","MEDIUM","HIGH","UNCERTAIN"]
Category = Literal["OTP disclosure","UPI authorization","False bank representation","Digital arrest",
                   "Investment solicitation","Job fee","Lottery fee","Loan fee","Impersonation",
                   "Financial coercion","Emotional manipulation","Credential request","Payment request",
                   "Social engineering","Artificial urgency","Threat or intimidation"]


class Finding(BaseModel):
    category: Category
    quote: str


class Reading(BaseModel):
    level: Level
    language: str
    summary: str
    apparent_request: str
    context_quote: str
    findings: list[Finding]


class Assessment(BaseModel):
    scam_detected: bool | None
    risk_level: Level
    risk_score: int = Field(ge=0, le=100)
    score_type: str = "heuristic"
    detected_language: str | None
    transcript: str
    segments: list[dict]
    conversation_summary: str
    apparent_intent: str
    emotional_cues: dict | None
    warning_signs: list[str]
    supporting_evidence: list[dict]
    reasoning_summary: str
    recommended_action: str
    inference_time_ms: int
    model_status: dict
    alert: bool
    context_trimmed: bool

