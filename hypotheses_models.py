# hypotheses_models.py
# Phase 11B — Hypothesis Framing (models only)
# - No ranking, no likelihood scores, no weights
# - Deterministic, auditable, vocabulary-constrained
# - Guardrails to prevent diagnostic/procedural/probability language

from __future__ import annotations

import json
import re
from enum import Enum
from pathlib import Path
from typing import List, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


# -----------------------------
# Controlled vocabularies (A8 v0.2)
# -----------------------------

class SymptomGroup(str, Enum):
    rough_idle = "rough_idle"
    stall = "stall"
    hesitation_accel = "hesitation_accel"
    bog_under_load = "bog_under_load"
    misfire_idle = "misfire_idle"
    misfire_under_load = "misfire_under_load"
    hard_start_cold = "hard_start_cold"
    hard_start_hot = "hard_start_hot"
    extended_crank = "extended_crank"
    poor_fuel_economy = "poor_fuel_economy"
    lack_of_power = "lack_of_power"
    surge_cruise = "surge_cruise"
    smoke_black = "smoke_black"
    smoke_blue = "smoke_blue"
    smoke_white = "smoke_white"
    strong_fuel_smell = "strong_fuel_smell"


class OperatingState(str, Enum):
    idle = "idle"
    cold_start = "cold_start"
    warm_idle = "warm_idle"
    steady_cruise = "steady_cruise"
    accel_tip_in = "accel_tip_in"
    heavy_load = "heavy_load"
    wide_open_throttle = "wide_open_throttle"
    decel_fuel_cut = "decel_fuel_cut"


class LoopState(str, Enum):
    open_loop = "open_loop"
    closed_loop = "closed_loop"


class CauseCluster(str, Enum):
    vacuum_leak = "vacuum_leak"
    intake_air_restriction = "intake_air_restriction"
    exhaust_restriction = "exhaust_restriction"
    ignition_fault = "ignition_fault"
    injector_fault = "injector_fault"
    fuel_pump_low_pressure = "fuel_pump_low_pressure"
    fuel_pressure_regulation_fault = "fuel_pressure_regulation_fault"
    maf_bias = "maf_bias"
    map_fault = "map_fault"
    throttle_body_fault = "throttle_body_fault"
    o2_sensor_bias = "o2_sensor_bias"
    afr_sensor_fault = "afr_sensor_fault"
    exhaust_leak_pre_o2 = "exhaust_leak_pre_o2"
    egr_stuck_open = "egr_stuck_open"
    egr_stuck_closed = "egr_stuck_closed"
    evap_purge_fault = "evap_purge_fault"
    cat_efficiency_low = "cat_efficiency_low"
    cam_timing_fault = "cam_timing_fault"
    crank_signal_fault = "crank_signal_fault"
    compression_low = "compression_low"
    valve_sealing_fault = "valve_sealing_fault"


class Mechanism(str, Enum):
    unmetered_air = "unmetered_air"
    insufficient_fuel_delivery = "insufficient_fuel_delivery"
    incorrect_air_fuel_ratio = "incorrect_air_fuel_ratio"
    incomplete_combustion = "incomplete_combustion"
    delayed_ignition = "delayed_ignition"
    incorrect_sensor_feedback = "incorrect_sensor_feedback"
    exhaust_backpressure = "exhaust_backpressure"
    incorrect_valve_timing = "incorrect_valve_timing"


class ApplicabilityScope(str, Enum):
    all = "all"
    some = "some"
    one = "one"


class DtcRelationship(str, Enum):
    supportive = "supportive"
    contextual = "contextual"
    necessary = "necessary"
    sufficient = "sufficient"
    none = "none"


class EvidenceType(str, Enum):
    symptom = "symptom"
    dtc_presence = "dtc_presence"
    signal_pattern = "signal_pattern"
    operating_state = "operating_state"
    note = "note"


class HypothesisStatus(str, Enum):
    considered = "considered"
    not_considered = "not_considered"


class ApplicabilityStatus(str, Enum):
    ok = "ok"
    uncertain = "uncertain"
    excluded = "excluded"


# -----------------------------
# Guardrails (Phase 11B)
# -----------------------------
# IMPORTANT:
# - Phrases can be checked via substring
# - Single words must be checked via word-boundary matching to avoid false positives

_FORBIDDEN_PHRASES = [
    # likelihood / ranking
    "most likely",
    "more likely",
    "least likely",
    "top cause",
    "primary cause",
    "the cause is",
]

_FORBIDDEN_WORDS = {
    # probability / ranking
    "probability", "odds", "chance", "rank", "ranking",
    # diagnostic certainty
    "definitely", "certainly", "guaranteed", "diagnose", "diagnosis",
    # procedural / repair
    "replace", "repair", "fix", "inspect", "test", "swap", "clean", "adjust",
    "tighten", "torque", "remove", "install",
}

_WORD_RE = re.compile(r"\b([a-z]+)\b", re.IGNORECASE)

def find_forbidden_phrase(text: str) -> Optional[str]:
    t = text.lower()

    # Phrases
    for p in _FORBIDDEN_PHRASES:
        if p in t:
            return p

    # Whole-word tokens
    words = set(m.group(1).lower() for m in _WORD_RE.finditer(text))
    for w in _FORBIDDEN_WORDS:
        if w in words:
            return w

    return None


def _contains_forbidden_language(text: str) -> bool:
    return find_forbidden_phrase(text) is not None


_ID_RE = re.compile(r"^[A-Z][A-Z0-9_]{2,64}$")          # e.g., SLOT_ID
_HYP_ID_RE = re.compile(r"^HYP_[A-Z0-9_]{2,64}$")       # e.g., HYP_VACUUM_LEAK


# -----------------------------
# Models
# -----------------------------

class EvidenceSlot(BaseModel):
    """
    Declarative evidence slot definition.
    Phase 11B only: no weights, no scoring, no thresholds.
    """
    model_config = ConfigDict(extra="forbid")

    slotId: str = Field(..., description="Stable identifier, UPPER_SNAKE_CASE-like.")
    evidenceType: EvidenceType

    symptomGroup: Optional[SymptomGroup] = None
    operatingState: Optional[OperatingState] = None
    loopState: Optional[LoopState] = None

    dtcRelationship: Optional[DtcRelationship] = None

    signalPattern: Optional[str] = Field(
        default=None,
        description="Qualitative pattern name, e.g., 'misfire.cylinder_specific' or 'fuel_trim.positive_high'."
    )

    prompt: Optional[str] = Field(
        default=None,
        description="User-facing question to reduce uncertainty (must be non-procedural)."
    )

    @field_validator("slotId")
    @classmethod
    def validate_slot_id(cls, v: str) -> str:
        if not _ID_RE.match(v):
            raise ValueError("slotId must be UPPER_SNAKE_CASE-like (A–Z, 0–9, underscore), length 3–65.")
        return v

    @field_validator("prompt")
    @classmethod
    def validate_prompt_language(cls, v: Optional[str]) -> Optional[str]:
        if v:
            hit = find_forbidden_phrase(v)
            if hit:
                raise ValueError(
                    f"EvidenceSlot.prompt contains forbidden phrase '{hit}' (Phase 11B)."
                )
        return v

    @model_validator(mode="after")
    def validate_consistency(self) -> "EvidenceSlot":
        if self.evidenceType == EvidenceType.symptom and not self.symptomGroup:
            raise ValueError("symptom evidence slots must set symptomGroup.")
        if self.evidenceType == EvidenceType.operating_state and not self.operatingState:
            raise ValueError("operating_state evidence slots must set operatingState.")
        if self.evidenceType == EvidenceType.dtc_presence and self.dtcRelationship is None:
            raise ValueError("dtc_presence evidence slots must set dtcRelationship.")
        if self.evidenceType == EvidenceType.signal_pattern and not self.signalPattern:
            raise ValueError("signal_pattern evidence slots must set signalPattern.")
        return self


class ActivationCriteria(BaseModel):
    """
    Eligibility gates. OR logic: any match may activate consideration.
    Activation ≠ endorsement. No scoring.
    """
    model_config = ConfigDict(extra="forbid")

    symptomGroups: List[SymptomGroup] = Field(default_factory=list)
    operatingStates: List[OperatingState] = Field(default_factory=list)

    dtcFamilies: List[str] = Field(
        default_factory=list,
        description="High-level DTC families, e.g., 'misfire', 'fuel_trim'."
    )
    fallback: bool = Field(default=False, description="If true, conservative fallback hypothesis (rare).")

    @field_validator("dtcFamilies")
    @classmethod
    def validate_dtc_families(cls, v: List[str]) -> List[str]:
        cleaned: List[str] = []
        for item in v:
            s = item.strip()
            if s:
                cleaned.append(s)
        return cleaned


class HypothesisLanguage(BaseModel):
    model_config = ConfigDict(extra="forbid")

    label: str = Field(..., description="Short label (user-facing), non-diagnostic.")
    shortExplanation: str = Field(..., description="Mechanism-level explanation; must avoid procedures.")
    disclaimer: str = Field(
        default="This is a candidate explanation, not a diagnosis.",
        description="Must explicitly disclaim diagnosis."
    )

    @field_validator("label", "shortExplanation")
    @classmethod
    def validate_label_and_explanation_guardrails(cls, v: str) -> str:
        # For these fields, we forbid all forbidden content including "diagnosis".
        hit = find_forbidden_phrase(v)
        if hit:
            raise ValueError(
                f"Hypothesis language contains forbidden phrase '{hit}' (Phase 11B)."
            )
        return v

    @field_validator("disclaimer")
    @classmethod
    def validate_disclaimer_guardrails(cls, v: str) -> str:
        # Disclaimers MUST mention diagnosis, so we allow that word here.
        # Still forbid ranking/probability/procedural/certainty language.
        lowered = v.lower()
        forbidden_except_diagnosis = [
            "most likely", "more likely", "least likely",
            "top cause", "primary cause", "the cause is",
        ]
        if any(p in lowered for p in forbidden_except_diagnosis):
            raise ValueError("disclaimer contains forbidden ranking language (Phase 11B).")

        # whole-word forbiddens, excluding diagnosis/diagnose
        forbidden_words_except_diagnosis = _FORBIDDEN_WORDS - {"diagnosis", "diagnose"}
        words = set(m.group(1).lower() for m in _WORD_RE.finditer(v))
        hit_words = [w for w in forbidden_words_except_diagnosis if w in words]
        if hit_words:
            raise ValueError(
                f"disclaimer contains forbidden word(s) {sorted(hit_words)} (Phase 11B)."
            )
        return v

    @model_validator(mode="after")
    def validate_disclaimer(self) -> "HypothesisLanguage":
        d = self.disclaimer.lower()
        if "not" not in d or "diagnos" not in d:
            raise ValueError("disclaimer must explicitly state it is not a diagnosis.")
        return self


class EvidenceModel(BaseModel):
    model_config = ConfigDict(extra="forbid")

    supporting: List[EvidenceSlot] = Field(default_factory=list)
    conflicting: List[EvidenceSlot] = Field(default_factory=list)
    missingKey: List[EvidenceSlot] = Field(
        default_factory=list,
        description="Highest-value uncertainty-reduction slots."
    )

    @model_validator(mode="after")
    def validate_slot_ids_unique(self) -> "EvidenceModel":
        all_ids = [s.slotId for s in (self.supporting + self.conflicting + self.missingKey)]
        if len(all_ids) != len(set(all_ids)):
            raise ValueError("Duplicate slotId detected within evidenceModel.")
        return self


class HypothesisTemplate(BaseModel):
    """
    Design-time template. Phase 11B only.
    """
    model_config = ConfigDict(extra="forbid")

    hypothesisId: str
    causeCluster: CauseCluster
    mechanism: Optional[Mechanism] = None
    applicabilityScope: ApplicabilityScope

    derivedFromClaims: List[str] = Field(default_factory=list, description="Traceability only. No evaluation in 11B.")
    activationCriteria: ActivationCriteria
    evidenceModel: EvidenceModel
    language: HypothesisLanguage

    @field_validator("hypothesisId")
    @classmethod
    def validate_hypothesis_id(cls, v: str) -> str:
        if not _HYP_ID_RE.match(v):
            raise ValueError("hypothesisId must look like 'HYP_SOMETHING' (UPPER_SNAKE_CASE).")
        return v

    @field_validator("derivedFromClaims")
    @classmethod
    def validate_claim_ids(cls, v: List[str]) -> List[str]:
        return [c.strip() for c in v if c.strip()]


class EvidencePrompt(BaseModel):
    model_config = ConfigDict(extra="forbid")

    slotId: str
    question: str

    @field_validator("slotId")
    @classmethod
    def validate_prompt_slot_id(cls, v: str) -> str:
        if not _ID_RE.match(v):
            raise ValueError("slotId must be UPPER_SNAKE_CASE-like.")
        return v

    @field_validator("question")
    @classmethod
    def validate_question_guardrails(cls, v: str) -> str:
        hit = find_forbidden_phrase(v)
        if hit:
            raise ValueError(f"EvidencePrompt.question contains forbidden phrase '{hit}' (Phase 11B).")
        if not v.strip().endswith("?"):
            raise ValueError("EvidencePrompt.question should end with '?'.")
        return v


class EvidenceSummary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    supportingObserved: List[str] = Field(default_factory=list)
    conflictingObserved: List[str] = Field(default_factory=list)
    missingKeyEvidence: List[str] = Field(default_factory=list)


class ConfidenceImpact(BaseModel):
    """
    Phase 11B: hypotheses do not raise confidence; they only limit/condition it.
    """
    model_config = ConfigDict(extra="forbid")

    direction: str = Field(..., description="Expected: 'limits' or 'weakens' (never 'strengthens' in 11B).")
    reason: str

    @field_validator("direction")
    @classmethod
    def validate_direction(cls, v: str) -> str:
        vv = v.strip().lower()
        if vv not in {"limits", "weakens"}:
            raise ValueError("ConfidenceImpact.direction must be 'limits' or 'weakens' in Phase 11B.")
        return vv

    @field_validator("reason")
    @classmethod
    def validate_reason_language(cls, v: str) -> str:
        hit = find_forbidden_phrase(v)
        if hit:
            raise ValueError(f"ConfidenceImpact.reason contains forbidden phrase '{hit}' (Phase 11B).")
        return v


class UserExplanation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    summary: str
    whyItMatters: str

    @field_validator("summary", "whyItMatters")
    @classmethod
    def validate_user_text(cls, v: str) -> str:
        hit = find_forbidden_phrase(v)
        if hit:
            raise ValueError(f"UserExplanation contains forbidden phrase '{hit}' (Phase 11B).")
        return v


class HypothesisState(BaseModel):
    """
    Runtime per-run state for a hypothesis (no ranking).
    """
    model_config = ConfigDict(extra="forbid")

    hypothesisId: str
    status: HypothesisStatus
    applicabilityStatus: ApplicabilityStatus = ApplicabilityStatus.uncertain

    evidenceSummary: EvidenceSummary
    confidenceImpact: ConfidenceImpact
    confidenceLimits: List[str] = Field(default_factory=list)

    userExplanation: UserExplanation
    evidencePrompts: List[EvidencePrompt] = Field(default_factory=list)

    @field_validator("hypothesisId")
    @classmethod
    def validate_state_hypothesis_id(cls, v: str) -> str:
        if not _HYP_ID_RE.match(v):
            raise ValueError("hypothesisId must look like 'HYP_SOMETHING' (UPPER_SNAKE_CASE).")
        return v


# -----------------------------
# Utilities
# -----------------------------

def load_hypothesis_templates(json_path: str | Path) -> List[HypothesisTemplate]:
    """
    Load and validate a hypothesis template library.
    Any Phase-11B-illegal fields or language will fail validation here.
    """
    p = Path(json_path)
    data = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError("Hypothesis template library JSON must be a list of templates.")
    return [HypothesisTemplate.model_validate(item) for item in data]
