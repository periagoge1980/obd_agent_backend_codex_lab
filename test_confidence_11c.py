import os
import importlib
from typing import Any, Dict

import pytest


def _load_server_module():
    """
    Set env gates BEFORE importing server.py, then reload to ensure module-level constants update.
    """
    os.environ["OBD_ENABLE_EVIDENCE_V1"] = "1"
    os.environ["OBD_DISABLE_LLM"] = "1"
    os.environ["OBD_ENABLE_HYP_RANKING"] = "0"
    os.environ["OBD_ENABLE_LIVE_RULES"] = "0"

    import server  # type: ignore
    importlib.reload(server)  # type: ignore
    return server


@pytest.fixture(scope="module")
def srv():
    return _load_server_module()


def _analyze(srv, payload: Dict[str, Any]) -> Dict[str, Any]:
    req = srv.AnalyzeRequest(**payload)
    resp = srv.analyze(req)  # FastAPI handler called directly
    return resp.model_dump()


def _assert_band_consistency(out: Dict[str, Any]) -> None:
    diag = out["diagnosis"]
    assert diag["confidenceDetail"] is not None
    assert diag["confidence"] == diag["confidenceDetail"]["band"], "Top-level confidence must match confidenceDetail.band"


def test_conflict_caps_low(srv):
    out = _analyze(srv, {"dtcs": ["P0171"], "celOn": False, "symptoms": []})
    diag = out["diagnosis"]
    assert diag["confidence"] == "Low"
    assert len(diag["evidence"]["conflicts"]) >= 1
    _assert_band_consistency(out)


def test_no_live_observations_with_codes_caps_low(srv):
    out = _analyze(srv, {"dtcs": ["P0301"], "symptoms": ["rough idle"]})
    diag = out["diagnosis"]
    assert diag["confidence"] == "Low"
    assert any("No live signals provided." in x for x in diag["evidence"]["missing"])
    _assert_band_consistency(out)


def test_partial_live_allows_medium_not_high(srv):
    out = _analyze(
        srv,
        {
            "dtcs": ["P0301"],
            "symptoms": ["rough idle"],
            "livePids": {"rpm": 850},
        },
    )
    diag = out["diagnosis"]
    assert diag["confidence"] in ("Low", "Medium")
    assert diag["confidence"] != "High"
    limits = diag["confidenceDetail"]["limits"]
    assert any("vbat" in x.lower() for x in limits)
    assert any("coolant" in x.lower() for x in limits)
    _assert_band_consistency(out)


def test_rich_evidence_can_reach_high(srv):
    out = _analyze(
        srv,
        {
            "dtcs": ["P0301"],
            "symptoms": ["rough idle", "shaking"],
            "livePids": {"vbat": 12.5, "rpm": 850, "coolantTempC": 90},
        },
    )
    diag = out["diagnosis"]
    assert diag["confidence"] == "High"
    assert diag["confidenceDetail"]["band"] == "High"
    _assert_band_consistency(out)


def test_symptom_code_mismatch_caps_low_and_is_explicit(srv):
    out = _analyze(
        srv,
        {
            "dtcs": ["P0455"],  # EVAP-only family
            "symptoms": ["overheating", "temperature gauge high"],
            "livePids": {"vbat": 12.4, "rpm": 800, "coolantTempC": 92},
        },
    )
    diag = out["diagnosis"]
    assert diag["confidence"] == "Low"

    # Must be explicit (avoid generic fallback)
    limits_join = " ".join(diag["confidenceDetail"]["limits"]).lower()
    assert "evap" in limits_join
    assert ("temperature" in limits_join) or ("heat" in limits_join)
    _assert_band_consistency(out)


def test_confidence_detail_always_present_when_enabled(srv):
    out = _analyze(srv, {"dtcs": ["P0301"], "symptoms": []})
    diag = out["diagnosis"]
    assert diag["confidenceDetail"] is not None
    assert isinstance(diag["confidenceDetail"]["limits"], list)
    _assert_band_consistency(out)
