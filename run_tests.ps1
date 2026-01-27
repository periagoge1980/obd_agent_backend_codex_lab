$env:OBD_DISABLE_LLM="1"
$env:OBD_ENABLE_EVIDENCE_V1="1"
python -m pytest -q
