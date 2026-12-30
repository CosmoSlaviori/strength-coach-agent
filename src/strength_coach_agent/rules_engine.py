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


def _repair_rest_days(plan: TrainingPlan, profile: AthleteProfile) -> None:
    """Shift day_index or drop conflicting repeated-muscle items to satisfy min_rest_days."""
    if profile.min_rest_days_same_muscle <= 0:
        return

    plan.workouts.sort(key=lambda d: d.day_index)
    last_day_for_muscle: dict[MuscleGroup, int] = {}
    used_day_indices: set[int] = set()

    for day in plan.workouts:
        if not day.items:
            continue

        muscles_today = {m for item in day.items for m in item.exercise.primary_muscles}
        min_required_day = max(
            (last_day_for_muscle[m] + profile.min_rest_days_same_muscle + 1 for m in muscles_today if m in last_day_for_muscle),
            default=day.day_index,
        )
        candidate_day = max(day.day_index, min_required_day)
        while candidate_day in used_day_indices and candidate_day <= 7:
            candidate_day += 1

        if candidate_day <= 7:
            day.day_index = candidate_day
        else:
            # Cannot shift further within a 7-day week: drop items whose muscles lack rest
            kept_items = []
            for item in day.items:
                conflict = any(
                    m in last_day_for_muscle
                    and (day.day_index - last_day_for_muscle[m] - 1) < profile.min_rest_days_same_muscle
                    for m in item.exercise.primary_muscles
                )
                if not conflict:
                    kept_items.append(item)
            day.items = kept_items

        if day.items:
            used_day_indices.add(day.day_index)
            for item in day.items:
                for m in item.exercise.primary_muscles:
                    last_day_for_muscle[m] = day.day_index

    plan.workouts = [day for day in plan.workouts if day.items]


def enforce_rules(plan: TrainingPlan, profile: AthleteProfile) -> TrainingPlan:
    """Deterministyczna naprawa: usuwa przeciwwskazania, naprawia przerwy i przycina objętość."""
    blocked_tags = set(profile.restrictions) | set(plan.contraindications)

    # 1. Usuń ćwiczenia naruszające przeciwwskazania oraz puste dni
    for day in plan.workouts:
        day.items = [
            item
            for item in day.items
            if not (set(item.exercise.movement_tags) & blocked_tags)
        ]
    plan.workouts = [day for day in plan.workouts if day.items]

    # 2. Napraw dni przerwy między treningami tej samej partii
    _repair_rest_days(plan, profile)

    # 3. Przytnij serie od końca planu, jeśli przekroczono limit tygodniowy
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

        # Jeśli nawet przy 1 serii na ćwiczenie limit nadal jest przekroczony, usuń nadmiarowe ćwiczenia od końca
        if excess > 0:
            for day in reversed(plan.workouts):
                remaining_items = []
                for item in reversed(day.items):
                    if muscle in item.exercise.primary_muscles and excess > 0:
                        excess -= item.sets
                    else:
                        remaining_items.append(item)
                day.items = list(reversed(remaining_items))

    plan.workouts = [day for day in plan.workouts if day.items]
    plan.days_per_week = len(plan.workouts)
    return plan