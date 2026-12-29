from __future__ import annotations

from collections import defaultdict

from .models import AthleteProfile, MuscleGroup, RuleViolation, TrainingPlan


def weekly_sets_by_muscle(plan: TrainingPlan) -> dict[MuscleGroup, int]:
    totals: dict[MuscleGroup, int] = defaultdict(int)
    for day in plan.workouts:
        for item in day.items:
            for muscle in item.exercise.primary_muscles:
                totals[muscle] += item.sets
    return dict(totals)


def validate_plan(plan: TrainingPlan, profile: AthleteProfile) -> list[RuleViolation]:
    violations: list[RuleViolation] = []

    # 1. Objętość na partię w skali tygodnia
    totals = weekly_sets_by_muscle(plan)
    for muscle, sets in totals.items():
        if sets > profile.max_weekly_sets_per_muscle:
            violations.append(
                RuleViolation(
                    code="VOLUME_EXCEEDED",
                    message=(
                        f"Partia {muscle.value}: {sets} serii/tydz. "
                        f"przekracza limit {profile.max_weekly_sets_per_muscle}."
                    ),
                )
            )

    # 2. Dni przerwy między treningami tej samej partii
    last_day_for_muscle: dict[MuscleGroup, int] = {}
    sorted_days = sorted(plan.workouts, key=lambda d: d.day_index)
    for day in sorted_days:
        muscles_today = {
            m for item in day.items for m in item.exercise.primary_muscles
        }
        for muscle in muscles_today:
            if muscle in last_day_for_muscle:
                gap = day.day_index - last_day_for_muscle[muscle] - 1
                if gap < profile.min_rest_days_same_muscle:
                    violations.append(
                        RuleViolation(
                            code="INSUFFICIENT_REST",
                            message=(
                                f"Partia {muscle.value}: przerwa {gap} dni między dniem "
                                f"{last_day_for_muscle[muscle]} a {day.day_index} "
                                f"(wymagane min. {profile.min_rest_days_same_muscle})."
                            ),
                        )
                    )
            last_day_for_muscle[muscle] = day.day_index

    # 3. Przeciwwskazania (tagi ruchu i jawne ograniczenia profilu)
    blocked_tags = set(profile.restrictions) | set(plan.contraindications)
    for day in plan.workouts:
        for item in day.items:
            overlap = set(item.exercise.movement_tags) & blocked_tags
            if overlap:
                violations.append(
                    RuleViolation(
                        code="CONTRAINDICATION",
                        message=(
                            f"Dzień {day.day_index}: ćwiczenie '{item.exercise.name}' "
                            f"narusza ograniczenia: {sorted(overlap)}."
                        ),
                    )
                )

    return violations


def enforce_rules(plan: TrainingPlan, profile: AthleteProfile) -> TrainingPlan:
    """Deterministyczna naprawa: usuwa przeciwwskazania i przycina nadmiarowe serie."""
    blocked_tags = set(profile.restrictions) | set(plan.contraindications)

    # Usuń ćwiczenia naruszające przeciwwskazania
    for day in plan.workouts:
        day.items = [
            item
            for item in day.items
            if not (set(item.exercise.movement_tags) & blocked_tags)
        ]

    # Przytnij serie od końca planu, jeśli przekroczono limit tygodniowy
    totals = weekly_sets_by_muscle(plan)
    for muscle, total in list(totals.items()):
        excess = total - profile.max_weekly_sets_per_muscle
        if excess <= 0:
            continue
        for day in reversed(plan.workouts):
            for item in reversed(day.items):
                if muscle in item.exercise.primary_muscles and excess > 0:
                    reducible = min(item.sets - 1, excess)
                    if reducible > 0:
                        item.sets -= reducible
                        excess -= reducible

    return plan