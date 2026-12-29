from __future__ import annotations

from .models import AthleteProfile, TrainingPlan
from .rules_engine import enforce_rules, validate_plan
from .triage import evaluate_triage


class PlanBlockedError(RuntimeError):
    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


def finalize_plan(
    user_message: str,
    draft_plan: TrainingPlan,
    profile: AthleteProfile,
    *,
    skip_triage: bool = False,
) -> tuple[TrainingPlan, list[str]]:
    if not skip_triage:
        triage = evaluate_triage(user_message)
        if triage.blocked:
            raise PlanBlockedError(triage.message or "Wymagana konsultacja ze specjalistą.")

    initial_violations = validate_plan(draft_plan, profile)
    repaired = enforce_rules(draft_plan, profile)
    remaining = validate_plan(repaired, profile)

    notes = [f"[przed naprawą] {v.code}: {v.message}" for v in initial_violations]
    notes.extend(f"[po naprawie] {v.code}: {v.message}" for v in remaining)
    return repaired, notes