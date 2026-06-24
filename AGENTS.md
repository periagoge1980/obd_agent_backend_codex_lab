# AGENTS.md

## Project

This is OBD Agent, a diagnostic decision-support app.

Frontend: Flutter.
Backend: FastAPI.
Trace format: JSONL.
Diagnosis style: deterministic rules first, AI explanation second.

The app must remain decision-support only. It must not present itself as a mechanic and must not provide step-by-step repair instructions.

## Safety constraints

Never weaken these constraints:

- The app is decision support only.
- Do not provide repair instructions such as "replace X", "remove Y", "bypass X", or "drive like this to fix it."
- Always distinguish observed data from inference.
- Always preserve confidence levels.
- For flashing CEL, oil pressure warning, overheating, charging-system risk, and severe misfire, use conservative warnings.
- Do not suppress high-risk warnings for UX reasons.
- Do not invent sensor values.
- Do not use real VINs, real user data, or production secrets in tests.
- Do not modify production deployment settings unless explicitly asked.

## Backend rules

The deterministic rules are safety-critical. Changes to rule behavior must include tests or golden-trace evaluations.

High-risk cases include:

- flashing check engine light
- oil pressure warning
- overheating
- charging-system warning
- active misfire
- catalyst-risk cases

## Frontend rules

The Flutter UI should clearly separate:

- observed codes
- likely interpretation
- confidence level
- risk/severity
- suggested next step

The UI must not exaggerate certainty.

## Before proposing a PR

Run the relevant tests where available:

```bash
flutter test
dart format --set-exit-if-changed .
pytest
python scripts/eval_golden_traces.py
