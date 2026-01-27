# test_hypotheses_smoke.py
from pathlib import Path
from hypotheses_runtime import ObservedEvidence, build_hypotheses_for_run
from hypotheses_models import SymptomGroup

templates_path = Path(__file__).parent / "hypothesis_templates_v0.1.json"

observed = ObservedEvidence(
    symptom_groups_observed={SymptomGroup.rough_idle},
    operating_states_observed=set(),
    dtc_families_observed={"misfire"},
    signal_patterns_observed=set(),
)

hypotheses, prompts = build_hypotheses_for_run(
    templates_json_path=templates_path,
    observed=observed,
)

print("hypotheses:", len(hypotheses))
print("prompts:", len(prompts))
print(hypotheses[0].model_dump())
