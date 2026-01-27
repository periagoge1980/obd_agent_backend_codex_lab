import os
import re
import tempfile
import uuid

import pytest
from fastapi.testclient import TestClient

# -------------------------------
# Test environment (set BEFORE importing server)
# -------------------------------

# Ensure deterministic-only mode for tests (no OpenAI required)
os.environ["OBD_DISABLE_LLM"] = "1"
os.environ["OBD_ENABLE_EVIDENCE_V1"] = "1"

# Keep ranking OFF by default for Phase 11B compliance.
# If you want to run Phase 12+ ranking tests, set this to "1" in your shell.
os.environ.setdefault("OBD_ENABLE_HYP_RANKING", os.getenv("OBD_ENABLE_HYP_RANKING", "0"))

# IMPORTANT: isolate trace log so scan-comparison tests are deterministic
# Use a unique, per-test-run trace file.
_TRACE_TEST_PATH = os.path.join(tempfile.gettempdir(), f"obd_agent_trace_test_{uuid.uuid4().hex}.jsonl")
os.environ["OBD_TRACE_LOG_PATH"] = _TRACE_TEST_PATH

import server  # noqa: E402

client = TestClient(server.app)

FORBIDDEN = [
    r"\bdo not drive\b",
    r"\bdon't drive\b",
    r"\bmust\b",
    r"\bneed to\b",
    r"\bpermission\b",
    r"\breplace\b",
    r"\bguaranteed\b",
    r"\bdefinitely\b",
    r"\bcertainly\b",
]


@pytest.fixture(scope="session", autouse=True)
def _cleanup_trace_file():
    """
    Ensure the per-run trace file does not leak across runs.
    Autouse so it always cleans up even if tests fail partway through.
    """
    # Ensure clean start
    try:
        if os.path.exists(_TRACE_TEST_PATH):
            os.remove(_TRACE_TEST_PATH)
    except Exception:
        pass

    yield

    # Best-effort cleanup
    try:
        if os.path.exists(_TRACE_TEST_PATH):
            os.remove(_TRACE_TEST_PATH)
    except Exception:
        pass


def _blob(obj) -> str:
    import json

    return json.dumps(obj, ensure_ascii=False).lower()


def _assert_no_forbidden(obj):
    text = _blob(obj)
    for pat in FORBIDDEN:
        assert re.search(pat, text, flags=re.IGNORECASE) is None, f"Forbidden phrase matched: {pat}"


def _assert_contract(payload: dict, input_codes: list):
    # Validates AnalyzeResponse schema
    parsed = server.AnalyzeResponse.model_validate(payload)

    # One diagnosis.codes[] entry per input code (same set; order not enforced)
    assert sorted(parsed.diagnosis.codes) == sorted(input_codes)

    # Meta keys always present and are lists
    assert isinstance(parsed.diagnosis.domains, list)
    assert isinstance(parsed.diagnosis.ruleTriggers, list)
    assert isinstance(parsed.diagnosis.riskSignals, list)
    assert isinstance(parsed.diagnosis.confidenceBasis, list)

    # Forbidden language never appears anywhere
    _assert_no_forbidden(payload)

    return parsed


@pytest.mark.parametrize(
    "req,input_codes",
    [
        # 1) Flashing CEL + typical misfire
        ({"dtcs": ["P0300"], "celOn": True, "celFlashing": True, "symptoms": ["rough idle"]}, ["P0300"]),
        # 2) EVAP only (low urgency baseline)
        ({"dtcs": ["P0455"], "celOn": True, "celFlashing": False, "symptoms": []}, ["P0455"]),
        # 3) Flashing + EVAP present => EVAP must not override High/Now
        ({"dtcs": ["P0455"], "celOn": True, "celFlashing": True, "symptoms": []}, ["P0455"]),
        # 4) Multiple codes + symptoms
        (
            {"dtcs": ["P0171", "P0301"], "celOn": True, "celFlashing": False, "symptoms": ["hesitation"]},
            ["P0171", "P0301"],
        ),
        # 5) CEL off + codes + no symptoms => conflict
        ({"dtcs": ["P0442"], "celOn": False, "celFlashing": False, "symptoms": []}, ["P0442"]),
        # 6) Live PIDs: overheat risk escalates (NOTE: live-rule triggers are gated OFF by default in server)
        (
            {
                "dtcs": ["P0128"],
                "celOn": True,
                "celFlashing": False,
                "symptoms": ["hot smell"],
                "livePids": {"coolantTempC": 118, "rpm": 2200, "vbat": 12.2},
            },
            ["P0128"],
        ),
        # 7) Live PIDs: low voltage evidence
        (
            {"dtcs": ["P0562"], "celOn": True, "celFlashing": False, "symptoms": [], "livePids": {"vbat": 11.5, "rpm": 850}},
            ["P0562"],
        ),
        # 8) Backward compatible alias: `codes` instead of `dtcs`
        ({"codes": ["P0302"], "celOn": True, "celFlashing": False, "symptoms": ["shaking"]}, ["P0302"]),
    ],
)
def test_analyze_contract(req, input_codes):
    r = client.post("/analyze", json=req)
    assert r.status_code == 200
    parsed = _assert_contract(r.json(), input_codes)

    ranking_enabled = os.getenv("OBD_ENABLE_HYP_RANKING", "0") == "1"

    # Hypotheses present (1–3), each has required fields
    assert 1 <= len(parsed.diagnosis.hypotheses) <= 3
    for h in parsed.diagnosis.hypotheses:
        assert h.hypothesisId
        assert h.userExplanation.summary
        assert h.userExplanation.whyItMatters
        assert isinstance(h.evidencePrompts, list)

        # Phase 11B: ranking fields MUST NOT be present by default.
        # Phase 12+: if explicitly enabled, they MUST be present.
        if ranking_enabled:
            assert h.score is not None
            assert h.rankReason is not None
        else:
            assert h.score is None
            assert h.rankReason is None

    # Evidence bundle should exist when enabled
    assert parsed.diagnosis.evidence is not None
    assert isinstance(parsed.diagnosis.evidence.conflicts, list)


def test_flashing_cel_forces_high_now():
    r = client.post("/analyze", json={"dtcs": ["P0300"], "celFlashing": True})
    parsed = server.AnalyzeResponse.model_validate(r.json())
    assert parsed.diagnosis.severity == "High"
    assert parsed.diagnosis.urgency == "Now"
    assert "R1_CEL_FLASHING" in parsed.diagnosis.ruleTriggers


def test_evap_does_not_override_high_now():
    r = client.post("/analyze", json={"dtcs": ["P0455"], "celFlashing": True})
    parsed = server.AnalyzeResponse.model_validate(r.json())
    assert parsed.diagnosis.severity == "High"
    assert parsed.diagnosis.urgency == "Now"


def test_prior_scan_comparison_same_vehicle():
    """
    Phase 11D: Compare current scan vs most recent prior scan for same vehicleKey.
    This test is deterministic because we isolate TRACE_LOG_PATH to a unique temp file.
    """
    vehicle_key = "altima_2011"

    # Scan 1 (prior): EVAP-only baseline
    r1 = client.post(
        "/analyze",
        json={
            "vehicleKey": vehicle_key,
            "dtcs": ["P0455"],
            "celOn": True,
            "celFlashing": False,
            "symptoms": [],
        },
    )
    assert r1.status_code == 200

    # Scan 2 (current): flashing misfire (severity/urgency increase)
    r2 = client.post(
        "/analyze",
        json={
            "vehicleKey": vehicle_key,
            "dtcs": ["P0300"],
            "celOn": True,
            "celFlashing": True,
            "symptoms": ["rough idle"],
        },
    )
    assert r2.status_code == 200

    payload2 = r2.json()
    parsed2 = _assert_contract(payload2, ["P0300"])

    # priorComparison is currently additive; assert via raw payload (avoids tight coupling to model)
    pc = payload2.get("diagnosis", {}).get("priorComparison")
    assert pc is not None, "Expected diagnosis.priorComparison to be present for same vehicleKey"
    assert pc.get("hasPrior") is True

    assert pc.get("severityChange") == "increased"
    assert pc.get("urgencyChange") == "increased"

    # codes delta
    assert sorted(pc.get("newCodes") or []) == ["P0300"]
    assert sorted(pc.get("clearedCodes") or []) == ["P0455"]
    assert pc.get("sameCodes") == [] or pc.get("sameCodes") == []

    # sanity: current severity/urgency reflect flashing CEL rule
    assert parsed2.diagnosis.severity == "High"
    assert parsed2.diagnosis.urgency == "Now"
