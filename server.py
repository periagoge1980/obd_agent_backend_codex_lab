import json
import os
import re
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Literal, Optional, Tuple, Union

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, PrivateAttr, field_validator, model_validator

# Optional OpenAI integration (kept backward compatible; safely bypassed in tests)
try:
    from openai import OpenAI  # type: ignore
except Exception:  # pragma: no cover
    OpenAI = None  # type: ignore


# -----------------------------
# Render/Cloud deployment helpers
# -----------------------------
def _env_bool(name: str, default: str = "0") -> bool:
    return os.getenv(name, default).strip() == "1"


def _default_trace_path() -> str:
    """
    Render containers have an ephemeral filesystem; /tmp is writable.
    If user provides OBD_TRACE_LOG_PATH we respect it, otherwise default to /tmp.
    """
    p = os.getenv("OBD_TRACE_LOG_PATH", "").strip()
    if p:
        return p
    return "/tmp/obd_agent_trace.jsonl"


def _ensure_parent_dir(path: str) -> None:
    try:
        parent = os.path.dirname(path)
        if parent:
            os.makedirs(parent, exist_ok=True)
    except Exception:
        pass


# -----------------------------
# Phase/version constants
# -----------------------------
RULES_VERSION = os.getenv("OBD_RULES_VERSION", "R1–R8@2026-01-14")
EXPLANATION_VERSION = os.getenv("OBD_EXPLANATION_VERSION", "v1")
PROMPT_VERSION = os.getenv("OBD_PROMPT_VERSION", "diag_prompt_v0")

# Phase 12: schema default advances (still overrideable by env var)
SCHEMA_VERSION = os.getenv("OBD_SCHEMA_VERSION", "12@2026-01-25")

TRACE_LOG_PATH = _default_trace_path()

ENABLE_EVIDENCE_AWARE_CONFIDENCE = _env_bool("OBD_ENABLE_EVIDENCE_V1", "1")
ENABLE_TRACE_ENDPOINT = _env_bool("OBD_ENABLE_TRACE_ENDPOINT", "0")

# Allow deterministic-only mode (useful for tests / local dev)
DISABLE_LLM = _env_bool("OBD_DISABLE_LLM", "0")

# Phase discipline gates
ENABLE_HYPOTHESIS_RANKING = _env_bool("OBD_ENABLE_HYP_RANKING", "0")  # Phase 12+
EXPOSE_HYPOTHESIS_RANKING = _env_bool("OBD_EXPOSE_HYP_RANKING", "0")  # Phase 12 UI-safe opt-in
REQUIRE_LIVE_PIDS_FOR_RANKING = _env_bool("OBD_REQUIRE_LIVE_FOR_RANKING", "1")  # Phase 12 default
ENABLE_LIVE_RULE_TRIGGERS = _env_bool("OBD_ENABLE_LIVE_RULES", "0")  # Phase 13+

# Phase 11D: how far back we search in JSONL for the prior scan (per request)
PRIOR_SCAN_LOOKBACK = int(os.getenv("OBD_PRIOR_SCAN_LOOKBACK", "750"))

# Ignore prior scans that are too recent (helps with rapid retries/double-taps).
PRIOR_SCAN_MIN_AGE_SECONDS = int(os.getenv("OBD_PRIOR_SCAN_MIN_AGE_SECONDS", "0"))

# Render typically sets PORT; locally we default to 8000
PORT = int(os.getenv("PORT", os.getenv("OBD_PORT", "8000")))
HOST = os.getenv("OBD_HOST", "0.0.0.0")


# -----------------------------
# App
# -----------------------------
app = FastAPI(title="OBD Agent Backend", version="1.0.0")

# CORS for Flutter app testing
# Set OBD_CORS_ORIGINS="*" or comma-separated list like:
# OBD_CORS_ORIGINS="http://localhost:5173,http://10.0.2.2:8000"
cors_env = os.getenv("OBD_CORS_ORIGINS", "*").strip()
cors_origins = ["*"] if cors_env == "*" else [o.strip() for o in cors_env.split(",") if o.strip()]

# If origins is "*", do NOT allow_credentials=True (browser CORS will reject it).
allow_credentials = False if cors_env == "*" else True

app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_credentials=allow_credentials,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Ensure trace directory exists early
_ensure_parent_dir(TRACE_LOG_PATH)


# -----------------------------
# Models (Phase 11A superset, Phase 11C additive, Phase 11D additive)
# -----------------------------
Severity = Literal["Low", "Medium", "High"]
Urgency = Literal["Later", "Soon", "Now"]
ConfidenceBand = Literal["Low", "Medium", "High"]
Change = Literal["increased", "decreased", "unchanged"]


class EvidenceBundle(BaseModel):
    observed: List[str] = Field(default_factory=list)
    missing: List[str] = Field(default_factory=list)
    conflicts: List[str] = Field(default_factory=list)


class ConfidenceHistory(BaseModel):
    previousBand: Optional[ConfidenceBand] = None
    unchangedAcrossScans: Optional[bool] = None


class ConfidenceDetail(BaseModel):
    band: ConfidenceBand
    score: float = Field(ge=0.0, le=1.0)
    basis: List[str] = Field(default_factory=list)
    limits: List[str] = Field(default_factory=list)
    whatWouldIncreaseConfidence: List[str] = Field(default_factory=list)
    change: str = ""


class EvidencePrompt(BaseModel):
    question: str


class HypothesisUserExplanation(BaseModel):
    summary: str
    whyItMatters: str


class Hypothesis(BaseModel):
    hypothesisId: str
    userExplanation: HypothesisUserExplanation
    evidencePrompts: List[EvidencePrompt] = Field(default_factory=list)

    # Optional for forward compatibility; hidden unless exposed.
    score: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    rankReason: Optional[str] = None


class CodeDetail(BaseModel):
    code: str
    title: str = ""
    explanation: str = ""


class PriorComparison(BaseModel):
    hasPrior: bool = False
    priorRunId: Optional[str] = None
    priorTs: Optional[str] = None

    severityChange: Optional[Change] = None
    urgencyChange: Optional[Change] = None

    newCodes: List[str] = Field(default_factory=list)
    clearedCodes: List[str] = Field(default_factory=list)
    sameCodes: List[str] = Field(default_factory=list)


class ApiDiagnosticResult(BaseModel):
    severity: Severity
    urgency: Urgency
    confidence: ConfidenceBand

    codes: List[str] = Field(default_factory=list)
    codesDetailed: List[CodeDetail] = Field(default_factory=list)
    summary: str = ""
    nextSteps: List[str] = Field(default_factory=list)

    drivingPrecautions: Optional[List[str]] = None

    domains: List[str] = Field(default_factory=list)
    ruleTriggers: List[str] = Field(default_factory=list)
    riskSignals: List[str] = Field(default_factory=list)
    confidenceBasis: List[str] = Field(default_factory=list)

    evidence: Optional[EvidenceBundle] = None
    confidenceDetail: Optional[ConfidenceDetail] = None
    confidenceHistory: Optional[ConfidenceHistory] = None

    trend: Optional[str] = None
    hypotheses: List[Hypothesis] = Field(default_factory=list)
    priorComparison: Optional[PriorComparison] = None


class AnalyzeResponse(BaseModel):
    runId: str
    rulesVersion: str
    explanationVersion: str
    promptVersion: str
    schemaVersion: str
    diagnosis: ApiDiagnosticResult


# -----------------------------
# Live PID normalization (Phase 12)
# -----------------------------
_CANON_PID_KEYS = {"rpm", "coolantTempC", "vbat", "speedKph"}
_PID_ALIASES: Dict[str, str] = {
    "RPM": "rpm",
    "engine_rpm": "rpm",
    "EngineRPM": "rpm",
    "ECT": "coolantTempC",
    "coolant": "coolantTempC",
    "coolant_temp_c": "coolantTempC",
    "coolant_temp": "coolantTempC",
    "vbatt": "vbat",
    "VBAT": "vbat",
    "voltage": "vbat",
    "controlModuleVoltage": "vbat",
    "speed": "speedKph",
    "vehicleSpeed": "speedKph",
    "speed_kph": "speedKph",
}


def _to_float(x: Any) -> Optional[float]:
    try:
        if isinstance(x, bool):
            return None
        return float(x)
    except Exception:
        return None


def _normalize_live_pids(raw: Any) -> Tuple[Optional[Dict[str, float]], List[str]]:
    if raw is None:
        return None, ["no_live_pids"]
    if not isinstance(raw, dict):
        return None, ["live_pids_not_a_dict"]

    quality: List[str] = []
    out: Dict[str, float] = {}

    for k, v in raw.items():
        if not isinstance(k, str):
            quality.append("non_string_key_dropped")
            continue
        kk = k.strip()
        canon = _PID_ALIASES.get(kk, kk)
        if canon not in _CANON_PID_KEYS:
            quality.append(f"unknown_pid_key_ignored:{canon}")
            continue
        fv = _to_float(v)
        if fv is None:
            quality.append(f"invalid_value_dropped:{canon}")
            continue
        out[canon] = fv

    if "rpm" in out and not (0 <= out["rpm"] <= 9000):
        quality.append("rpm_out_of_range")
    if "coolantTempC" in out and not (-40 <= out["coolantTempC"] <= 215):
        quality.append("coolant_out_of_range")
    if "vbat" in out and not (0 <= out["vbat"] <= 18):
        quality.append("vbat_out_of_range")
    if "speedKph" in out and not (0 <= out["speedKph"] <= 250):
        quality.append("speed_out_of_range")

    if not out:
        return None, (quality or ["live_pids_empty_after_normalization"])

    return out, (quality or ["live_pids_normalized"])


class AnalyzeRequest(BaseModel):
    vehicleKey: Optional[str] = Field(default=None, max_length=128)

    dtcs: List[str] = Field(default_factory=list)

    celOn: Optional[bool] = None
    celFlashing: Optional[bool] = None

    symptoms: List[str] = Field(default_factory=list)

    livePids: Optional[Dict[str, Union[int, float, str]]] = None

    _livePidQuality: List[str] = PrivateAttr(default_factory=list)

    @model_validator(mode="before")
    def _accept_codes_aliases(cls, values: Any) -> Any:
        if not isinstance(values, dict):
            return values
        if "dtcs" not in values and "codes" in values:
            values["dtcs"] = values.get("codes") or []
        if isinstance(values.get("dtcs"), str):
            values["dtcs"] = [values["dtcs"]]
        return values

    @field_validator("vehicleKey")
    @classmethod
    def _normalize_vehicle_key(cls, v: Optional[str]) -> Optional[str]:
        if v is None or not isinstance(v, str):
            return None
        v2 = v.strip()
        if not v2:
            return None
        return v2[:128]

    @field_validator("dtcs")
    @classmethod
    def _normalize_dtcs(cls, v: List[str]) -> List[str]:
        out: List[str] = []
        for c in v or []:
            if isinstance(c, str):
                c2 = c.strip().upper()
                if c2:
                    out.append(c2)
        seen = set()
        deduped: List[str] = []
        for c in out:
            if c not in seen:
                seen.add(c)
                deduped.append(c)
        return deduped

    @model_validator(mode="after")
    def _normalize_live_pids_after(self) -> "AnalyzeRequest":
        norm, flags = _normalize_live_pids(self.livePids)
        self._livePidQuality = flags
        self.livePids = norm  # type: ignore[assignment]
        return self


# -----------------------------
# Utilities
# -----------------------------
FORBIDDEN_PHRASES = [
    r"\bdo not drive\b",
    r"\bdon't drive\b",
    r"\bmust\b",
    r"\bneed to\b",
    r"\bpermission\b",
    r"\bguaranteed\b",
    r"\bdefinitely\b",
    r"\bcertainly\b",
    r"\breplace\b",
    r"\blikely\b",
    r"\bmost likely\b",
    r"\bprobable\b",
]

_PROCEDURAL_HINTS = [
    r"\bnext steps?\b",
    r"\bsteps?\b\s*:",
    r"\bdiagnose\b",
    r"\bfix\b",
    r"\brepair\b",
    r"\breplace\b",
    r"\binspect\b",
    r"\bcheck for\b",
    r"\bcheck\b",
    r"\bservice\b",
    r"\bmechanic\b",
    r"\bshop\b",
    r"\bgarage\b",
    r"\btechnician\b",
    r"\btow\b",
    r"\bbook\b",
    r"\bschedule\b",
]


def _contains_forbidden_language(text: str) -> bool:
    if not text:
        return False
    return any(re.search(pat, text, flags=re.IGNORECASE) for pat in FORBIDDEN_PHRASES)


def _looks_procedural(text: str) -> bool:
    if not text:
        return False
    return any(re.search(pat, text, flags=re.IGNORECASE) for pat in _PROCEDURAL_HINTS)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sanitize_text(s: str) -> str:
    if not s:
        return s

    s = re.sub(r"\bdo not drive\b", "avoid driving until this is checked", s, flags=re.IGNORECASE)
    s = re.sub(r"\bdon't drive\b", "avoid driving until this is checked", s, flags=re.IGNORECASE)
    s = re.sub(r"\bpermission\b", "guidance", s, flags=re.IGNORECASE)

    s = re.sub(r"\bmust\b", "should", s, flags=re.IGNORECASE)
    s = re.sub(r"\bneed to\b", "should", s, flags=re.IGNORECASE)
    s = re.sub(r"\breplace\b", "address", s, flags=re.IGNORECASE)

    s = re.sub(r"\bguaranteed\b", "possible", s, flags=re.IGNORECASE)
    s = re.sub(r"\bdefinitely\b", "possibly", s, flags=re.IGNORECASE)
    s = re.sub(r"\bcertainly\b", "possibly", s, flags=re.IGNORECASE)

    s = re.sub(r"\bmost likely\b", "one possible explanation", s, flags=re.IGNORECASE)
    s = re.sub(r"\blikely\b", "possible", s, flags=re.IGNORECASE)
    s = re.sub(r"\bprobable\b", "possible", s, flags=re.IGNORECASE)

    return re.sub(r"\s{2,}", " ", s).strip()


def _sanitize_obj(obj: Any) -> Any:
    if isinstance(obj, str):
        return _sanitize_text(obj)
    if isinstance(obj, list):
        return [_sanitize_obj(x) for x in obj]
    if isinstance(obj, dict):
        return {k: _sanitize_obj(v) for k, v in obj.items()}
    return obj


def _append_trace(event: Dict[str, Any]) -> None:
    try:
        _ensure_parent_dir(TRACE_LOG_PATH)
        with open(TRACE_LOG_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(event, ensure_ascii=False) + "\n")
    except Exception:
        return


def _read_last_jsonl_lines(path: str, limit: int) -> List[Dict[str, Any]]:
    if limit <= 0 or not os.path.exists(path):
        return []

    block_size = 8192
    data = b""
    with open(path, "rb") as f:
        f.seek(0, os.SEEK_END)
        pos = f.tell()
        while pos > 0 and data.count(b"\n") < (limit + 1):
            read_size = min(block_size, pos)
            pos -= read_size
            f.seek(pos)
            data = f.read(read_size) + data

    lines = [ln for ln in data.split(b"\n") if ln.strip()]
    tail = lines[-limit:]
    out: List[Dict[str, Any]] = []
    for ln in tail:
        try:
            out.append(json.loads(ln.decode("utf-8")))
        except Exception:
            continue
    return out


# -----------------------------
# Deterministic helpers
# -----------------------------
def _domain_from_code(code: str) -> str:
    if code.startswith("P03"):
        return "Ignition/Misfire"
    if code.startswith("P04"):
        return "Emissions/EVAP"
    if code.startswith("P01") or code.startswith("P02"):
        return "Fuel/Air"
    if code.startswith("P0") and "7" in code:
        return "Transmission"
    return "Engine/General"


def _is_evap_code(code: str) -> bool:
    return code.startswith("P04")


def _severity_rank(sev: Severity) -> int:
    return {"Low": 0, "Medium": 1, "High": 2}[sev]


def _urgency_rank(u: Urgency) -> int:
    return {"Later": 0, "Soon": 1, "Now": 2}[u]


def _escalate(severity: Severity, urgency: Urgency, new_sev: Severity, new_urg: Urgency) -> Tuple[Severity, Urgency]:
    sev = new_sev if _severity_rank(new_sev) > _severity_rank(severity) else severity
    urg = new_urg if _urgency_rank(new_urg) > _urgency_rank(urgency) else urgency
    return sev, urg


def _change_label(old_rank: int, new_rank: int) -> Change:
    if new_rank > old_rank:
        return "increased"
    if new_rank < old_rank:
        return "decreased"
    return "unchanged"


# -----------------------------
# Phase 11D-1: prior scan lookup + delta
# -----------------------------
def _parse_iso_ts(ts: str) -> Optional[datetime]:
    try:
        if not ts or not isinstance(ts, str):
            return None
        dt = datetime.fromisoformat(ts)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except Exception:
        return None


def _extract_diag_snapshot_from_trace_event(event: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    try:
        run_id = event.get("runId")
        ts = event.get("ts")
        resp = event.get("response") or {}
        diag = (resp.get("diagnosis") or {}) if isinstance(resp, dict) else {}

        severity = diag.get("severity")
        urgency = diag.get("urgency")
        confidence = diag.get("confidence")
        codes = diag.get("codes") or []
        if not isinstance(codes, list):
            codes = []
        codes = [c.strip().upper() for c in codes if isinstance(c, str) and c.strip()]

        if not (isinstance(run_id, str) and run_id and isinstance(ts, str) and ts):
            return None
        if severity not in ("Low", "Medium", "High"):
            return None
        if urgency not in ("Later", "Soon", "Now"):
            return None

        if confidence not in ("Low", "Medium", "High"):
            confidence = None

        return {
            "runId": run_id,
            "ts": ts,
            "severity": severity,
            "urgency": urgency,
            "confidence": confidence,
            "codes": codes,
        }
    except Exception:
        return None


def _find_most_recent_prior_scan(vehicle_key: str, lookback: int) -> Optional[Dict[str, Any]]:
    if not vehicle_key:
        return None
    try:
        items = _read_last_jsonl_lines(TRACE_LOG_PATH, limit=max(1, lookback))
        now_utc = datetime.now(timezone.utc)

        for ev in reversed(items):
            req = ev.get("request") or {}
            if not isinstance(req, dict):
                continue
            if req.get("vehicleKey") != vehicle_key:
                continue

            snap = _extract_diag_snapshot_from_trace_event(ev)
            if not snap:
                continue

            if PRIOR_SCAN_MIN_AGE_SECONDS > 0:
                prior_dt = _parse_iso_ts(str(snap.get("ts", "")))
                if prior_dt is not None:
                    age_sec = (now_utc - prior_dt).total_seconds()
                    if age_sec < PRIOR_SCAN_MIN_AGE_SECONDS:
                        continue

            return snap
        return None
    except Exception:
        return None


def _build_prior_comparison(current_diag: ApiDiagnosticResult, prior_snap: Dict[str, Any]) -> PriorComparison:
    prior_codes = set(prior_snap.get("codes") or [])
    curr_codes = set(current_diag.codes or [])

    new_codes = sorted(list(curr_codes - prior_codes))
    cleared_codes = sorted(list(prior_codes - curr_codes))
    same_codes = sorted(list(curr_codes & prior_codes))

    prior_sev = prior_snap.get("severity")
    prior_urg = prior_snap.get("urgency")

    sev_change: Optional[Change] = None
    urg_change: Optional[Change] = None

    if prior_sev in ("Low", "Medium", "High"):
        sev_change = _change_label(_severity_rank(prior_sev), _severity_rank(current_diag.severity))
    if prior_urg in ("Later", "Soon", "Now"):
        urg_change = _change_label(_urgency_rank(prior_urg), _urgency_rank(current_diag.urgency))

    return PriorComparison(
        hasPrior=True,
        priorRunId=prior_snap.get("runId"),
        priorTs=prior_snap.get("ts"),
        severityChange=sev_change,
        urgencyChange=urg_change,
        newCodes=new_codes,
        clearedCodes=cleared_codes,
        sameCodes=same_codes,
    )


# -----------------------------
# Evidence + conflict detection
# -----------------------------
def _detect_conflicts(req: AnalyzeRequest) -> List[str]:
    conflicts: List[str] = []
    has_codes = len(req.dtcs) > 0
    has_symptoms = len([s for s in req.symptoms if s.strip()]) > 0
    symptom_blob = " ".join(req.symptoms).lower().strip()

    if req.celOn is False and has_codes and not has_symptoms:
        conflicts.append("CEL reported off, but codes provided and no symptoms reported.")
    if req.celFlashing is True and not has_symptoms:
        conflicts.append("CEL reported flashing, but no symptoms reported.")
    if ("no symptoms" in symptom_blob) and has_codes:
        conflicts.append("Driver reports no symptoms, but codes are present.")
    if "no symptoms" in symptom_blob and any(
        w in symptom_blob for w in ["rough", "shake", "overheat", "hot", "coolant", "stall", "smell", "power loss"]
    ):
        conflicts.append("Symptoms include both 'no symptoms' and other symptom descriptions.")

    return conflicts


def _evidence_from_live_pids(req: AnalyzeRequest) -> Tuple[List[str], List[str], List[str]]:
    observed: List[str] = []
    missing: List[str] = []
    risk_signals: List[str] = []

    if not req.livePids:
        missing.append("No live signals provided.")
        return observed, missing, risk_signals

    p = {str(k): v for k, v in req.livePids.items()}

    vbat = _to_float(p.get("vbat"))
    rpm = _to_float(p.get("rpm"))
    ect = _to_float(p.get("coolantTempC"))
    spd = _to_float(p.get("speedKph"))

    if vbat is not None:
        if vbat < 11.8:
            observed.append(f"Battery/charging voltage observed at {vbat}V (below typical range).")
            risk_signals.append("LowVoltageObserved")
        else:
            observed.append(f"Battery/charging voltage observed at {vbat}V.")
    else:
        missing.append("No battery/charging voltage (vbat) provided.")

    if rpm is None:
        missing.append("No engine speed (rpm) provided.")
    else:
        observed.append(f"Engine speed observed at {rpm} rpm.")

    if ect is not None:
        if ect >= 115:
            observed.append(f"Coolant temperature observed at {ect}°C (elevated).")
            risk_signals.append("HighCoolantTempObserved")
        else:
            observed.append(f"Coolant temperature observed at {ect}°C.")
    else:
        missing.append("No coolant temperature (coolantTempC) provided.")

    if spd is not None:
        observed.append(f"Vehicle speed observed at {spd} km/h.")
    else:
        missing.append("No vehicle speed (speedKph) provided.")

    return observed, missing, risk_signals


# -----------------------------
# Phase 11C — Confidence governance (pure, deterministic)
# -----------------------------
def _governed_confidence(
    req: AnalyzeRequest,
    evidence: EvidenceBundle,
    hypotheses: List[Hypothesis],
    prior_band: ConfidenceBand,
) -> Tuple[ConfidenceBand, ConfidenceDetail, ConfidenceHistory, Dict[str, Any]]:
    conflicts = evidence.conflicts or []
    missing = evidence.missing or []
    observed = evidence.observed or []

    def _band_rank(b: ConfidenceBand) -> int:
        return {"Low": 0, "Medium": 1, "High": 2}[b]

    def _min_band(a: ConfidenceBand, b: ConfidenceBand) -> ConfidenceBand:
        return a if _band_rank(a) <= _band_rank(b) else b

    has_codes = len(req.dtcs) > 0
    has_symptoms = len([s for s in req.symptoms if s.strip()]) > 0
    has_live = bool(req.livePids)
    has_live_observations = any("observed" in x.lower() for x in observed) and has_live
    multi_hyp = len(hypotheses) >= 2

    caps_applied: List[str] = []
    downgrade_reasons: List[str] = []
    limits: List[str] = []
    basis: List[str] = []
    what_next: List[str] = []

    band: ConfidenceBand = prior_band
    max_allowed: ConfidenceBand = "High"

    if has_codes:
        basis.append("OBD codes were provided.")
    if has_symptoms:
        basis.append("Driver symptoms were provided.")
    if has_live_observations:
        basis.append("Some live observations were provided.")

    for c in conflicts:
        if c and c not in limits:
            limits.append(c)
    for m in missing:
        if m and m not in limits:
            limits.append(m)

    if not has_symptoms:
        what_next.append("Adding symptom context (e.g., shaking, power loss, smells, overheating signs) would reduce uncertainty.")
    if not has_live:
        what_next.append("Providing any live signals (if available) would reduce uncertainty.")
    else:
        miss_blob = " ".join(missing).lower()
        if "vbat" in miss_blob:
            what_next.append("Battery/charging voltage (vbat) would reduce uncertainty about electrical state.")
        if "rpm" in miss_blob:
            what_next.append("Engine speed (rpm) would reduce uncertainty about operating state.")
        if "coolant" in miss_blob or "coolanttempc" in miss_blob:
            what_next.append("Coolant temperature (coolantTempC) would reduce uncertainty about heat-related risk.")
    if multi_hyp and (not has_symptoms or not has_live_observations):
        what_next.append("Confirming which symptoms are present (and when they occur) would help narrow the explanation space.")

    if conflicts:
        caps_applied.append("conflict_cap_low")
        max_allowed = _min_band(max_allowed, "Low")
        downgrade_reasons.append("conflicts_present")
        band = _min_band(band, max_allowed)

    if not has_live_observations and has_codes:
        caps_applied.append("no_live_observations_cap_low")
        max_allowed = _min_band(max_allowed, "Low")
        downgrade_reasons.append("no_live_observations")
        band = _min_band(band, max_allowed)

    symptom_blob = " ".join(req.symptoms).lower().strip()
    if has_codes and has_symptoms:
        heat_words = ["overheat", "hot", "coolant", "temperature"]
        if any(w in symptom_blob for w in heat_words) and all(_is_evap_code(c) for c in req.dtcs):
            caps_applied.append("symptom_code_mismatch_cap_low")
            max_allowed = _min_band(max_allowed, "Low")
            downgrade_reasons.append("symptom_code_mismatch")
            limits.append("Reported heat/temperature symptoms do not match the EVAP-only code family, so confidence is kept low.")
            what_next.append("If heat concerns persist, re-scan and include any warning lights, gauge behavior, and any available live coolant temperature.")
            band = _min_band(band, max_allowed)

    high_value_missing_count = 0
    if not has_symptoms:
        high_value_missing_count += 1
    if not has_live:
        high_value_missing_count += 1

    if high_value_missing_count >= 2 and band != "Low":
        downgrade_reasons.append("high_value_missing_multiple")
        band = "Low"

    if multi_hyp and (not has_symptoms or not has_live_observations):
        downgrade_reasons.append("multi_hypotheses_under_thin_evidence")
        band = "Low"

    if _band_rank(max_allowed) > _band_rank("Low"):
        if (not conflicts) and has_live_observations and has_symptoms:
            if band == "Low":
                band = "Medium"
            meaningful_missing = [m for m in missing if m and "no live signals provided" not in m.lower()]
            if len(observed) >= 3 and len(meaningful_missing) == 0:
                band = "High"

    band = _min_band(band, max_allowed)

    score_map = {"Low": 0.25, "Medium": 0.55, "High": 0.80}
    score = score_map[band]

    if not basis:
        basis.append("This assessment is based on the information provided so far.")
    if not limits and band != "High":
        limits.append("Some context that could reduce uncertainty was not provided.")

    def _dedupe(xs: List[str]) -> List[str]:
        seen = set()
        out: List[str] = []
        for x in xs:
            x2 = _sanitize_text(x)
            if x2 and x2 not in seen:
                seen.add(x2)
                out.append(x2)
        return out

    basis = _dedupe(basis)
    limits = _dedupe(limits)
    what_next = _dedupe(what_next)

    if caps_applied:
        change = f"capped to {band} due to governance rules"
    elif downgrade_reasons:
        change = f"set to {band} due to evidence limits"
    else:
        change = f"set to {band} based on evidence completeness/consistency"

    detail = ConfidenceDetail(
        band=band,
        score=score,
        basis=basis,
        limits=limits,
        whatWouldIncreaseConfidence=what_next,
        change=change,
    )

    history = ConfidenceHistory(previousBand=None, unchangedAcrossScans=None)

    confidence_trace = {
        "priorBand": prior_band,
        "newBand": band,
        "maxAllowed": max_allowed,
        "capsApplied": caps_applied,
        "downgradeReasons": downgrade_reasons,
        "counts": {
            "observed": len(observed),
            "missing": len(missing),
            "conflicts": len(conflicts),
            "hypotheses": len(hypotheses),
        },
        "has": {
            "codes": has_codes,
            "symptoms": has_symptoms,
            "livePids": bool(req.livePids),
            "liveObservations": has_live_observations,
        },
    }

    return band, detail, history, confidence_trace


# -----------------------------
# DTC enrichment (titles + short explanations)
# -----------------------------
_MIN_DTC_DB: Dict[str, Dict[str, str]] = {
    "P0300": {"title": "Random/Multiple Cylinder Misfire Detected", "explanation": "The engine computer detected misfires across more than one cylinder."},
    "P0301": {"title": "Cylinder 1 Misfire Detected", "explanation": "A misfire pattern was detected affecting cylinder 1."},
    "P0302": {"title": "Cylinder 2 Misfire Detected", "explanation": "A misfire pattern was detected affecting cylinder 2."},
    "P0303": {"title": "Cylinder 3 Misfire Detected", "explanation": "A misfire pattern was detected affecting cylinder 3."},
    "P0304": {"title": "Cylinder 4 Misfire Detected", "explanation": "A misfire pattern was detected affecting cylinder 4."},
    "P0420": {"title": "Catalyst System Efficiency Below Threshold (Bank 1)", "explanation": "The emissions system reported lower-than-expected catalytic converter efficiency."},
    "P0171": {"title": "System Too Lean (Bank 1)", "explanation": "The engine reported a lean condition (too much air / not enough fuel) on bank 1."},
    "P0172": {"title": "System Too Rich (Bank 1)", "explanation": "The engine reported a rich condition (too much fuel) on bank 1."},
    "P0442": {"title": "EVAP System Leak Detected (Small Leak)", "explanation": "A small leak was detected in the fuel vapor (EVAP) system."},
    "P0455": {"title": "EVAP System Leak Detected (Large Leak)", "explanation": "A large leak was detected in the fuel vapor (EVAP) system."},
}


def _load_dtc_db() -> Dict[str, Dict[str, str]]:
    path = os.getenv("OBD_DTC_DB_PATH", "").strip()
    if not path:
        return _MIN_DTC_DB
    try:
        if not os.path.exists(path):
            return _MIN_DTC_DB
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict):
            out: Dict[str, Dict[str, str]] = {}
            for k, v in data.items():
                if not isinstance(k, str) or not isinstance(v, dict):
                    continue
                kk = k.strip().upper()
                title = str(v.get("title", "")).strip()
                expl = str(v.get("explanation", "")).strip()
                out[kk] = {"title": title, "explanation": expl}
            return {**_MIN_DTC_DB, **out}
        return _MIN_DTC_DB
    except Exception:
        return _MIN_DTC_DB


_DTC_DB = _load_dtc_db()


def _dtc_fallback_title(code: str) -> str:
    if code.startswith("P03"):
        return "Misfire / ignition-related code"
    if code.startswith("P04"):
        return "Emissions/EVAP-related code"
    if code.startswith("P01") or code.startswith("P02"):
        return "Fuel/air metering-related code"
    return "Powertrain diagnostic code"


def _build_codes_detailed(codes: List[str]) -> List[CodeDetail]:
    out: List[CodeDetail] = []
    for c in codes:
        info = _DTC_DB.get(c)
        if info:
            out.append(CodeDetail(code=c, title=info.get("title", ""), explanation=info.get("explanation", "")))
        else:
            out.append(CodeDetail(code=c, title=_dtc_fallback_title(c), explanation=""))
    return out


# -----------------------------
# Phase 12: ranking gate
# -----------------------------
def _should_rank(req: AnalyzeRequest) -> bool:
    if not ENABLE_HYPOTHESIS_RANKING:
        return False
    if REQUIRE_LIVE_PIDS_FOR_RANKING:
        return bool(req.livePids)
    return True


# -----------------------------
# Hypotheses (deterministic; ranking is shadow-gated)
# -----------------------------
def _build_hypotheses(req: AnalyzeRequest, domains: List[str]) -> Tuple[List[Hypothesis], Optional[List[Dict[str, Any]]]]:
    codes = req.dtcs
    txt = " ".join(req.symptoms).lower()
    hyps: List[Hypothesis] = []

    if any(c.startswith("P03") for c in codes) or "rough" in txt or "shake" in txt:
        hyps.append(
            Hypothesis(
                hypothesisId="ignition_misfire_related",
                userExplanation=HypothesisUserExplanation(
                    summary="An ignition or misfire-related condition could be consistent with these signals.",
                    whyItMatters="Misfires can affect drivability and emissions, and sometimes become more concerning if severe.",
                ),
                evidencePrompts=[
                    EvidencePrompt(question="Did you notice shaking at idle or during acceleration?"),
                    EvidencePrompt(question="Is the engine running unevenly or lacking power?"),
                ],
            )
        )

    if any(_is_evap_code(c) for c in codes):
        hyps.append(
            Hypothesis(
                hypothesisId="evap_emissions_related",
                userExplanation=HypothesisUserExplanation(
                    summary="An emissions/EVAP-related condition could be present.",
                    whyItMatters="EVAP issues usually affect emissions and fuel vapor control and may not change drivability right away.",
                ),
                evidencePrompts=[
                    EvidencePrompt(question="Do you notice a fuel smell around the vehicle?"),
                    EvidencePrompt(question="Did this appear after refueling?"),
                ],
            )
        )

    if "overheat" in txt or "hot" in txt or "coolant" in txt:
        hyps.append(
            Hypothesis(
                hypothesisId="cooling_temperature_related",
                userExplanation=HypothesisUserExplanation(
                    summary="A temperature/cooling-related condition could be relevant.",
                    whyItMatters="Heat-related symptoms can change the risk profile, so confirming them helps prioritize next steps.",
                ),
                evidencePrompts=[
                    EvidencePrompt(question="Did the temperature gauge rise higher than normal?"),
                    EvidencePrompt(question="Did you notice coolant smell or steam?"),
                ],
            )
        )

    if not hyps:
        hyps.append(
            Hypothesis(
                hypothesisId="general_engine_management",
                userExplanation=HypothesisUserExplanation(
                    summary="A general engine-management or sensor-related condition could explain these codes.",
                    whyItMatters="Some conditions affect emissions or drivability subtly, so a bit more context can improve confidence.",
                ),
                evidencePrompts=[
                    EvidencePrompt(question="Any recent changes in fuel economy or idle quality?"),
                    EvidencePrompt(question="Did this start after weather changes or long trips?"),
                ],
            )
        )

    internal_ranking: Optional[List[Dict[str, Any]]] = None

    if _should_rank(req):
        ranked = _rank_hypotheses(req, hyps, domains)
        internal_ranking = [
            {
                "hypothesisId": h.hypothesisId,
                "score": float(h.score) if h.score is not None else None,
                "rankReason": h.rankReason,
            }
            for h in ranked
        ]

        if not EXPOSE_HYPOTHESIS_RANKING:
            for h in ranked:
                h.score = None
                h.rankReason = None

        hyps = ranked
    else:
        for h in hyps:
            h.score = None
            h.rankReason = None

    return hyps[:3], internal_ranking


def _rank_hypotheses(req: AnalyzeRequest, hyps: List[Hypothesis], domains: List[str]) -> List[Hypothesis]:
    code_blob = " ".join(req.dtcs)

    def score_h(h: Hypothesis) -> Tuple[float, str]:
        base = 0.50
        reason_bits: List[str] = []
        hid = h.hypothesisId

        if hid.startswith("ignition") and ("Ignition/Misfire" in domains or "P03" in code_blob):
            base += 0.20
            reason_bits.append("Matches misfire/ignition patterns.")
        if hid.startswith("evap") and any(c.startswith("P04") for c in req.dtcs):
            base += 0.15
            reason_bits.append("Matches EVAP/emissions code family.")
        if hid.startswith("cooling") and any(w in " ".join(req.symptoms).lower() for w in ["overheat", "hot", "coolant"]):
            base += 0.15
            reason_bits.append("Aligned with temperature-related symptoms.")
        if req.celFlashing is True:
            base += 0.05
            reason_bits.append("CEL flashing increases priority.")
        if not req.symptoms:
            base -= 0.05
            reason_bits.append("No symptoms reported, so explanation is less anchored.")

        base = max(0.0, min(1.0, base))
        if not reason_bits:
            reason_bits.append("General fit to available inputs.")
        return base, " ".join(reason_bits)

    for h in hyps:
        sc, rr = score_h(h)
        h.score = sc
        h.rankReason = rr

    hyps.sort(key=lambda x: (x.score or 0.0), reverse=True)
    return hyps


# -----------------------------
# LLM (optional; never trusted for Phase 10 fields)
# -----------------------------
LLM_SYSTEM_PROMPT = """You are OBD Agent, an automotive diagnostics assistant for non-technical drivers.
Return concise, non-procedural guidance. Avoid repair instructions.
Do not use absolute certainty or guidance-permission language. Avoid likelihood language."""

LLM_USER_PROMPT_TEMPLATE = """Input:
codes: {codes}
celOn: {celOn}
celFlashing: {celFlashing}
symptoms: {symptoms}
Return a short summary and 3-5 high-level next steps (no repair steps)."""


def _clean_llm_summary_line(line: str) -> str:
    s = (line or "").strip()
    s = re.sub(r"^\s*(summary\s*:\s*)", "", s, flags=re.IGNORECASE)
    s = re.sub(r"^\s*(result\s*:\s*)", "", s, flags=re.IGNORECASE)
    return _sanitize_text(s)


def _clean_llm_step_line(line: str) -> str:
    s = (line or "").strip()
    if re.match(r"^\s*(next steps?|steps?)\s*:?\s*$", s, flags=re.IGNORECASE):
        return ""
    s = re.sub(r"^[\-\*\u2022]\s*", "", s)
    s = re.sub(r"^\d+\s*[\.\)]\s*", "", s)
    s = re.sub(r"^\s*(next steps?|steps?)\s*:\s*", "", s, flags=re.IGNORECASE)
    return _sanitize_text(s)


def _try_llm_summary(req: AnalyzeRequest) -> Tuple[str, List[str]]:
    if DISABLE_LLM or OpenAI is None:
        return "", []

    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key:
        return "", []

    try:
        client = OpenAI(api_key=api_key)  # type: ignore[call-arg]

        user_prompt = LLM_USER_PROMPT_TEMPLATE.format(
            codes=req.dtcs,
            celOn=req.celOn,
            celFlashing=req.celFlashing,
            symptoms=req.symptoms,
        )

        resp = client.chat.completions.create(
            model=os.getenv("OBD_LLM_MODEL", "gpt-4.1-mini"),
            messages=[
                {"role": "system", "content": LLM_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.2,
        )

        text = (resp.choices[0].message.content or "").strip()
        if not text:
            return "", []

        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        if not lines:
            return "", []

        summary = _clean_llm_summary_line(lines[0])

        steps: List[str] = []
        for ln in lines[1:]:
            s = _clean_llm_step_line(ln)
            if s:
                steps.append(s)
        steps = steps[:6]

        if (
            not summary
            or _contains_forbidden_language(summary)
            or any(_contains_forbidden_language(s) for s in steps)
            or _looks_procedural(summary)
            or any(_looks_procedural(s) for s in steps)
        ):
            return "", []

        return summary, steps
    except Exception:
        return "", []


# -----------------------------
# Driving precautions (optional, omit when empty)
# -----------------------------
def _driving_precautions(req: AnalyzeRequest, severity: Severity, risk_signals: List[str]) -> Optional[List[str]]:
    precautions: List[str] = []

    if req.celFlashing is True:
        precautions.append("If the vehicle is shaking badly, losing power, or the light is flashing, avoid extended driving and consider stopping when safe.")
    if severity == "High":
        precautions.append("If the vehicle feels unsafe to operate (power loss, strong vibrations, burning smell), reduce driving and seek inspection.")
    if "HighCoolantTempObserved" in risk_signals:
        precautions.append("If the temperature gauge is high or rising, avoid continued driving until heat is clarified.")
    if "LowVoltageObserved" in risk_signals:
        precautions.append("If you notice dimming lights or repeated stalling, reduce driving until the electrical/charging state is clarified.")

    if not precautions:
        return None

    seen = set()
    out: List[str] = []
    for p in precautions:
        p2 = _sanitize_text(p)
        if p2 and p2 not in seen:
            seen.add(p2)
            out.append(p2)
    return out or None


# -----------------------------
# Core deterministic analysis
# -----------------------------
def _baseline_diagnosis(req: AnalyzeRequest) -> Tuple[ApiDiagnosticResult, Dict[str, Any], Optional[List[Dict[str, Any]]]]:
    severity: Severity = "Medium" if req.dtcs else "Low"
    urgency: Urgency = "Soon" if req.dtcs else "Later"
    confidence: ConfidenceBand = "Medium" if req.dtcs else "Low"

    domains = sorted({_domain_from_code(c) for c in req.dtcs}) if req.dtcs else ["Engine/General"]

    rule_triggers: List[str] = []
    risk_signals: List[str] = []
    confidence_basis: List[str] = []

    if req.celFlashing is True:
        severity, urgency = _escalate(severity, urgency, "High", "Now")
        rule_triggers.append("R1_CEL_FLASHING")
        risk_signals.append("FlashingCEL")
        confidence_basis.append("CEL reported flashing.")

    if req.dtcs and all(_is_evap_code(c) for c in req.dtcs):
        if _severity_rank(severity) <= _severity_rank("Medium") and _urgency_rank(urgency) <= _urgency_rank("Soon"):
            severity = "Low"
            urgency = "Later"
        confidence_basis.append("Codes fall in EVAP/emissions family, often lower immediate risk.")

    observed_pid_evidence, missing_pid_evidence, pid_risk = _evidence_from_live_pids(req)
    risk_signals.extend([r for r in pid_risk if r not in risk_signals])

    if ENABLE_LIVE_RULE_TRIGGERS:
        if "HighCoolantTempObserved" in pid_risk:
            severity, urgency = _escalate(severity, urgency, "High", "Now")
            rule_triggers.append("R_LIVE_ECT_ELEVATED")
            confidence_basis.append("Live coolant temperature observed elevated.")
        if "LowVoltageObserved" in pid_risk:
            confidence_basis.append("Live voltage observed below typical range.")

    if req.dtcs:
        confidence_basis.append("OBD codes provided.")
    if req.symptoms:
        confidence_basis.append("Driver symptoms provided.")
    else:
        confidence_basis.append("No driver symptoms provided.")

    llm_summary, llm_steps = _try_llm_summary(req)
    summary = llm_summary or "An engine control issue was detected. This assessment prioritizes safety and uncertainty handling."
    next_steps = llm_steps or [
        "If the vehicle feels unsafe to operate, reduce driving and prioritize safety.",
        "Note when symptoms happen (idle vs. acceleration), and whether they change over time.",
        "If the light stays on or returns, capture another scan (including any freeze-frame info if your tool provides it).",
    ]

    hyps, internal_hyp_ranking = _build_hypotheses(req, domains)
    codes_detailed = _build_codes_detailed(req.dtcs)

    diag = ApiDiagnosticResult(
        severity=severity,
        urgency=urgency,
        confidence=confidence,
        codes=req.dtcs.copy(),
        codesDetailed=codes_detailed,
        summary=summary,
        nextSteps=next_steps,
        drivingPrecautions=_driving_precautions(req, severity, risk_signals),
        domains=domains,
        ruleTriggers=rule_triggers,
        riskSignals=risk_signals,
        confidenceBasis=confidence_basis,
        hypotheses=hyps,
        priorComparison=None,
    )

    internal_confidence_trace: Dict[str, Any] = {}

    if ENABLE_EVIDENCE_AWARE_CONFIDENCE:
        conflicts = _detect_conflicts(req)

        observed: List[str] = []
        missing: List[str] = []

        if req.symptoms:
            observed.append("Driver symptoms were provided.")
        else:
            missing.append("No driver symptoms were provided.")

        observed.extend(observed_pid_evidence)
        missing.extend(missing_pid_evidence)

        evidence = EvidenceBundle(
            observed=[_sanitize_text(x) for x in observed],
            missing=[_sanitize_text(x) for x in missing],
            conflicts=[_sanitize_text(x) for x in conflicts],
        )
        diag.evidence = evidence

        prior_band = diag.confidence
        new_band, detail, history, conf_trace = _governed_confidence(
            req=req,
            evidence=evidence,
            hypotheses=hyps,
            prior_band=prior_band,
        )

        diag.confidenceDetail = detail
        diag.confidenceHistory = history
        diag.trend = "Unknown"
        diag.confidence = new_band

        internal_confidence_trace = conf_trace

    return diag, internal_confidence_trace, internal_hyp_ranking


# -----------------------------
# Health endpoints (for Render warmup)
# -----------------------------
@app.get("/")
def root() -> Dict[str, Any]:
    return {
        "name": "OBD Agent Backend",
        "status": "ok",
        "version": app.version,
        "rulesVersion": RULES_VERSION,
        "schemaVersion": SCHEMA_VERSION,
    }


@app.get("/health")
def health() -> Dict[str, Any]:
    # canonical warmup endpoint for the mobile app
    return {"ok": True}


@app.get("/healthz")
def healthz() -> Dict[str, Any]:
    # optional: friendly to platform health checks
    return {"status": "ok"}


# -----------------------------
# Main endpoint
# -----------------------------
@app.post("/analyze", response_model=AnalyzeResponse)
def analyze(req: AnalyzeRequest) -> AnalyzeResponse:
    run_id = str(uuid.uuid4())

    prior_snap: Optional[Dict[str, Any]] = None
    if req.vehicleKey:
        prior_snap = _find_most_recent_prior_scan(req.vehicleKey, lookback=PRIOR_SCAN_LOOKBACK)

    diag, confidence_trace, internal_hyp_ranking = _baseline_diagnosis(req)

    if prior_snap:
        diag.priorComparison = _build_prior_comparison(diag, prior_snap)

        if diag.confidenceHistory is None:
            diag.confidenceHistory = ConfidenceHistory()
        prior_band = prior_snap.get("confidence")
        if prior_band in ("Low", "Medium", "High"):
            diag.confidenceHistory.previousBand = prior_band
            diag.confidenceHistory.unchangedAcrossScans = (prior_band == diag.confidence)
        else:
            diag.confidenceHistory.previousBand = None
            diag.confidenceHistory.unchangedAcrossScans = None
    else:
        if req.vehicleKey:
            diag.priorComparison = PriorComparison(hasPrior=False)

    diag_dict = _sanitize_obj(diag.model_dump())
    diag = ApiDiagnosticResult(**diag_dict)

    if not EXPOSE_HYPOTHESIS_RANKING and diag.hypotheses:
        for h in diag.hypotheses:
            h.score = None
            h.rankReason = None

    resp = AnalyzeResponse(
        runId=run_id,
        rulesVersion=RULES_VERSION,
        explanationVersion=EXPLANATION_VERSION,
        promptVersion=PROMPT_VERSION,
        schemaVersion=SCHEMA_VERSION,
        diagnosis=diag,
    )

    trace_event: Dict[str, Any] = {
        "ts": _now_iso(),
        "runId": run_id,
        "rulesVersion": RULES_VERSION,
        "explanationVersion": EXPLANATION_VERSION,
        "promptVersion": PROMPT_VERSION,
        "schemaVersion": SCHEMA_VERSION,
        "request": req.model_dump(),
        "response": resp.model_dump(),
    }

    if ENABLE_EVIDENCE_AWARE_CONFIDENCE:
        trace_event["confidenceTrace"] = confidence_trace

    if req.vehicleKey:
        trace_event["priorScan"] = {
            "vehicleKey": req.vehicleKey,
            "found": bool(prior_snap),
            "lookback": PRIOR_SCAN_LOOKBACK,
            "minAgeSeconds": PRIOR_SCAN_MIN_AGE_SECONDS,
            "priorRunId": (prior_snap or {}).get("runId") if prior_snap else None,
            "priorTs": (prior_snap or {}).get("ts") if prior_snap else None,
        }

    trace_event["livePid"] = {
        "hasLivePids": bool(req.livePids),
        "quality": list(getattr(req, "_livePidQuality", [])),
    }
    trace_event["hypothesisRanking"] = {
        "enabled": bool(ENABLE_HYPOTHESIS_RANKING),
        "requireLive": bool(REQUIRE_LIVE_PIDS_FOR_RANKING),
        "exposed": bool(EXPOSE_HYPOTHESIS_RANKING),
        "computed": bool(internal_hyp_ranking),
        "ranking": internal_hyp_ranking or [],
    }

    _append_trace(trace_event)
    return resp


@app.get("/trace/recent")
def trace_recent(limit: int = Query(default=50, ge=1, le=500)) -> Dict[str, Any]:
    if not ENABLE_TRACE_ENDPOINT:
        raise HTTPException(status_code=404, detail="Not found")

    items = _read_last_jsonl_lines(TRACE_LOG_PATH, limit=limit)
    items = list(reversed(items))
    return {"count": len(items), "items": items}


# -----------------------------
# Local dev entrypoint
# Render will run uvicorn via its Start Command;
# this helps when you run: python server.py
# -----------------------------
if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "server:app",
        host=HOST,
        port=PORT,
        log_level=os.getenv("OBD_LOG_LEVEL", "info"),
    )
