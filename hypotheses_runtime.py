# hypotheses_runtime.py
# Phase 11B — Step 2B runtime builder (drop-in module)
#
# Responsibilities:
# 1) Load + validate hypothesis templates (from hypothesis_templates_v0.1.json)
# 2) Activate eligible hypotheses (OR logic; activation ≠ endorsement)
# 3) Build HypothesisState objects + deduped EvidencePrompts
#
# Guarantees:
# - NO ranking, NO scores, NO weights
# - NO severity/urgency changes
# - Deterministic, auditable behavior
#
# Depends on: hypotheses_models.py (the Phase 11B Pydantic models)

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Iterable, List, Optional, Set, Tuple

from hypotheses_models import (
    ActivationCriteria,
    ApplicabilityStatus,
    ConfidenceImpact,
    EvidencePrompt,
    EvidenceSlot,
    EvidenceSummary,
    EvidenceType,
    HypothesisState,
    HypothesisStatus,
    HypothesisTemplate,
    OperatingState,
    SymptomGroup,
    UserExplanation,
    load_hypothesis_templates,
)

# -----------------------------
# Observed evidence adapter
# -----------------------------

@dataclass(frozen=True)
class ObservedEvidence:
    """
    Thin adapter layer between server.py inputs and hypothesis logic.
    Populate these sets from your /analyze inputs (DTCs, symptoms, etc.).
    """
    symptom_groups_observed: Set[SymptomGroup]
    operating_states_observed: Set[OperatingState]
    dtc_families_observed: Set[str]         # e.g. {"misfire", "fuel_trim", "lean"}
    signal_patterns_observed: Set[str]      # e.g. {"misfire.cylinder_specific"} (empty pre-live-data)

    @staticmethod
    def empty() -> "ObservedEvidence":
        return ObservedEvidence(
            symptom_groups_observed=set(),
            operating_states_observed=set(),
            dtc_families_observed=set(),
            signal_patterns_observed=set(),
        )


# -----------------------------
# Template loading (cached)
# -----------------------------

@lru_cache(maxsize=8)
def load_templates_cached(json_path_str: str) -> Tuple[HypothesisTemplate, ...]:
    """
    Cached loader so we don't re-parse JSON on every request.
    Cache key = json_path_str.
    """
    templates = load_hypothesis_templates(json_path_str)
    return tuple(templates)


# -----------------------------
# DTC family inference for dtc_presence slots
# -----------------------------
# NOTE: Your EvidenceSlot schema intentionally doesn't contain dtcFamily.
# For Phase 11B, we infer a dtc family from slotId using conservative heuristics.
# You can later replace this with explicit dtcFamily fields (Phase 12+) if desired.

_SLOTID_TO_DTC_FAMILY_OVERRIDES = {
    "LEAN_CODE_PRESENT": "lean",
    "MISFIRE_CODE_PRESENT": "misfire",
    "FUEL_TRIM_PATTERN": "fuel_trim",
    "FUEL_TRIM_SPLIT_BANK": "fuel_trim",
    "O2_AFR_PATTERN": "o2",
}

def infer_dtc_family_from_slot_id(slot_id: str) -> Optional[str]:
    """
    Very conservative heuristics: only return a family if fairly obvious.
    """
    if slot_id in _SLOTID_TO_DTC_FAMILY_OVERRIDES:
        return _SLOTID_TO_DTC_FAMILY_OVERRIDES[slot_id]

    s = slot_id.upper()
    if "MISFIRE" in s or "P030" in s:
        return "misfire"
    if "LEAN" in s:
        return "lean"
    if "RICH" in s:
        return "rich"
    if "FUEL_TRIM" in s or "TRIM" in s:
        return "fuel_trim"
    if s.startswith("O2_") or "O2" in s or "AFR" in s:
        return "o2"
    if "CAT" in s or "CATALYST" in s:
        return "catalyst"
    if "AIR" in s and "METER" in s:
        return "air_metering"
    if "FUEL" in s:
        return "fuel"

    return None


# -----------------------------
# Activation
# -----------------------------

def _matches_any(items: Iterable, observed: Set) -> bool:
    for i in items:
        if i in observed:
            return True
    return False

def activate_templates(
    templates: Iterable[HypothesisTemplate],
    observed: ObservedEvidence,
) -> List[HypothesisTemplate]:
    """
    OR-logic activation:
    - any symptom group match OR
    - any operating state match OR
    - any dtc family match OR
    - fallback hypothesis
    """
    active: List[HypothesisTemplate] = []

    for t in templates:
        crit: ActivationCriteria = t.activationCriteria

        symptom_hit = _matches_any(crit.symptomGroups, observed.symptom_groups_observed)
        opstate_hit = _matches_any(crit.operatingStates, observed.operating_states_observed)

        # dtcFamilies are strings; treat case-insensitively
        dtc_fams_obs = {x.strip().lower() for x in observed.dtc_families_observed if x.strip()}
        dtc_fams_crit = {x.strip().lower() for x in crit.dtcFamilies if x.strip()}
        dtc_hit = len(dtc_fams_obs.intersection(dtc_fams_crit)) > 0

        if symptom_hit or opstate_hit or dtc_hit or crit.fallback:
            active.append(t)

    return active


# -----------------------------
# Evidence evaluation (Phase 11B)
# -----------------------------

def slot_is_observed(slot: EvidenceSlot, observed: ObservedEvidence) -> bool:
    """
    Phase 11B observation check:
    - symptom slots: observed symptomGroup
    - operating_state slots: observed operatingState
    - signal_pattern slots: observed signalPattern
    - dtc_presence slots: infer dtc family from slotId and check observed dtc families
    - note slots: never auto-observed (must be injected as symptom/operating/dtc/signal in future)
    """
    if slot.evidenceType == EvidenceType.symptom:
        return slot.symptomGroup in observed.symptom_groups_observed if slot.symptomGroup else False

    if slot.evidenceType == EvidenceType.operating_state:
        return slot.operatingState in observed.operating_states_observed if slot.operatingState else False

    if slot.evidenceType == EvidenceType.signal_pattern:
        return slot.signalPattern in observed.signal_patterns_observed if slot.signalPattern else False

    if slot.evidenceType == EvidenceType.dtc_presence:
        fam = infer_dtc_family_from_slot_id(slot.slotId)
        if fam is None:
            return False
        return fam.lower() in {x.lower() for x in observed.dtc_families_observed}

    # EvidenceType.note (and any other) defaults to not observed in 11B
    return False


def build_hypothesis_state(
    template: HypothesisTemplate,
    observed: ObservedEvidence,
    *,
    activated_by_fallback_only: bool = False,
) -> HypothesisState:
    """
    Build a Phase 11B HypothesisState:
    - supportingObserved/conflictingObserved: slotIds whose slots are observed
    - missingKeyEvidence: missingKey slotIds not observed
    - confidenceImpact:
        * 'weakens' if any conflicts observed
        * else 'limits' if any missingKey remains
        * else 'limits' (still, because 11B doesn't "strengthen")
    - evidencePrompts: only missingKey prompts that exist
    """
    supporting_obs: List[str] = []
    conflicting_obs: List[str] = []
    missing_key: List[str] = []
    prompts: List[EvidencePrompt] = []

    # Supporting
    for s in template.evidenceModel.supporting:
        if slot_is_observed(s, observed):
            supporting_obs.append(s.slotId)

    # Conflicting
    for s in template.evidenceModel.conflicting:
        if slot_is_observed(s, observed):
            conflicting_obs.append(s.slotId)

    # Missing key
    for s in template.evidenceModel.missingKey:
        if slot_is_observed(s, observed):
            # If observed, it's not missing
            continue
        missing_key.append(s.slotId)
        if s.prompt:
            prompts.append(EvidencePrompt(slotId=s.slotId, question=_ensure_question(s.prompt)))

    # Determine applicability status (Phase 11B conservative defaults)
    applicability = ApplicabilityStatus.ok
    if template.applicabilityScope.value in {"some", "one"}:
        applicability = ApplicabilityStatus.uncertain
    if activated_by_fallback_only:
        applicability = ApplicabilityStatus.uncertain

    # Determine confidence impact direction
    if conflicting_obs:
        impact = ConfidenceImpact(
            direction="weakens",
            reason="Some observed evidence conflicts with this candidate explanation."
        )
    else:
        # Even if no missing_key, 11B never claims strengthened confidence
        reason = "Key evidence is missing that would reduce uncertainty." if missing_key else "Evidence coverage is still limited."
        impact = ConfidenceImpact(direction="limits", reason=reason)

    # Confidence limits (explicit, honest)
    confidence_limits: List[str] = []
    if missing_key:
        confidence_limits.append("Key evidence is missing.")
    # If no live signal patterns observed at all, state the limitation (Phase 11B default)
    if not observed.signal_patterns_observed:
        confidence_limits.append("No live signal data available.")

    # User-facing explanation (safe, bounded)
    summary = _build_user_summary(template, supporting_obs, conflicting_obs, missing_key)
    why = "Answering the missing questions would reduce uncertainty."

    state = HypothesisState(
        hypothesisId=template.hypothesisId,
        status=HypothesisStatus.considered,
        applicabilityStatus=applicability,
        evidenceSummary=EvidenceSummary(
            supportingObserved=supporting_obs,
            conflictingObserved=conflicting_obs,
            missingKeyEvidence=missing_key,
        ),
        confidenceImpact=impact,
        confidenceLimits=confidence_limits,
        userExplanation=UserExplanation(summary=summary, whyItMatters=why),
        evidencePrompts=prompts,
    )
    return state


def _ensure_question(text: str) -> str:
    t = text.strip()
    return t if t.endswith("?") else (t + "?")


def _build_user_summary(
    template: HypothesisTemplate,
    supporting_obs: List[str],
    conflicting_obs: List[str],
    missing_key: List[str],
) -> str:
    # Keep the explanation conservative and consistent.
    # No ranking, no diagnosis.
    label = template.language.label

    if conflicting_obs and missing_key:
        return f"“{label}” is being considered, but it is currently weak because some evidence conflicts with it and key evidence is missing."
    if conflicting_obs:
        return f"“{label}” is being considered, but it is currently weak because some observed evidence conflicts with it."
    if missing_key:
        return f"“{label}” is being considered, but key evidence is missing, so confidence is limited."
    # Even if no missing/conflict, 11B stays humble
    return f"“{label}” is being considered as one possible explanation, but this is not a diagnosis."


# -----------------------------
# Public API: build hypotheses for a run
# -----------------------------

def build_hypotheses_for_run(
    *,
    templates_json_path: str | Path,
    observed: ObservedEvidence,
    max_hypotheses: int = 7,
    max_prompts: int = 5,
) -> Tuple[List[HypothesisState], List[EvidencePrompt]]:
    """
    End-to-end Phase 11B builder.
    Returns:
      - hypotheses: list[HypothesisState] (considered only)
      - prompts: deduped list[EvidencePrompt] across hypotheses

    Notes:
    - No ranking: hypotheses are returned in template order (stable & auditable).
    - Prompts deduped by slotId and capped.
    """
    templates = load_templates_cached(str(templates_json_path))
    active = activate_templates(templates, observed)

    # Determine whether each activation was fallback-only:
    # If there was no symptom/opstate/dtc match but fallback=true, mark uncertain.
    hypotheses: List[HypothesisState] = []
    for t in active:
        activated_by_fallback_only = _is_fallback_only_activation(t.activationCriteria, observed)
        hypotheses.append(
            build_hypothesis_state(
                t,
                observed,
                activated_by_fallback_only=activated_by_fallback_only,
            )
        )

    # Cap number of hypotheses (still no ranking; just truncate deterministically)
    hypotheses = hypotheses[:max_hypotheses]

    # Deduplicate prompts across hypotheses by slotId, stable order
    prompts = dedupe_prompts([p for h in hypotheses for p in h.evidencePrompts])
    prompts = prompts[:max_prompts]

    return hypotheses, prompts


def _is_fallback_only_activation(criteria: ActivationCriteria, observed: ObservedEvidence) -> bool:
    """
    True if:
      - criteria.fallback is True AND
      - no symptom/opstate/dtc match occurred
    """
    if not criteria.fallback:
        return False

    symptom_hit = _matches_any(criteria.symptomGroups, observed.symptom_groups_observed)
    opstate_hit = _matches_any(criteria.operatingStates, observed.operating_states_observed)

    dtc_fams_obs = {x.strip().lower() for x in observed.dtc_families_observed if x.strip()}
    dtc_fams_crit = {x.strip().lower() for x in criteria.dtcFamilies if x.strip()}
    dtc_hit = len(dtc_fams_obs.intersection(dtc_fams_crit)) > 0

    return not (symptom_hit or opstate_hit or dtc_hit)


def dedupe_prompts(prompts: List[EvidencePrompt]) -> List[EvidencePrompt]:
    """
    Deduplicate prompts by slotId (stable, first wins).
    """
    seen: Set[str] = set()
    out: List[EvidencePrompt] = []
    for p in prompts:
        if p.slotId in seen:
            continue
        seen.add(p.slotId)
        out.append(p)
    return out
