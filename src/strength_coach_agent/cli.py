from __future__ import annotations

import argparse
import os
import sys
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path

from .models import (
    AthleteProfile,
    Exercise,
    MuscleGroup,
    PlannedSet,
    TrainingPlan,
    WorkoutDay,
)
from .planner import PlanBlockedError, finalize_plan
from .selector import (
    SelectionResult,
    infer_target_muscles,
    select_draft_plan,
    suggested_day_indices,
)
from .triage import evaluate_triage
from .wger_client import WgerClient


def _load_dotenv() -> None:
    """Load key=value pairs from .env without overriding existing environment variables."""
    candidates = [
        Path.cwd() / ".env",
        Path(__file__).resolve().parents[2] / ".env",
    ]
    seen: set[Path] = set()
    for path in candidates:
        resolved = path.resolve()
        if resolved in seen or not resolved.is_file():
            continue
        seen.add(resolved)
        try:
            content = resolved.read_text(encoding="utf-8")
        except OSError:
            continue
        for raw_line in content.splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("export "):
                line = line[7:].strip()
            if "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip()
            if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
                value = value[1:-1]
            if key:
                os.environ.setdefault(key, value)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="strength-coach-agent",
        description="Strength training planner with deterministic rules and specialist triage.",
    )
    parser.add_argument(
        "prompt",
        help="Training request or note from the athlete (checked by triage first).",
    )
    parser.add_argument(
        "--days",
        type=int,
        default=3,
        help="Training days per week (default: 3).",
    )
    parser.add_argument(
        "--max-sets",
        type=int,
        default=16,
        help="Max weekly working sets per muscle group (default: 16).",
    )
    parser.add_argument(
        "--min-rest-days",
        type=int,
        default=1,
        help="Minimum full rest days between sessions for the same muscle (default: 1).",
    )
    parser.add_argument(
        "--restrict",
        action="append",
        default=[],
        metavar="TAG",
        help="Movement tag to block (repeatable, e.g. --restrict overhead_press).",
    )
    parser.add_argument(
        "--language-id",
        type=int,
        default=2,
        help="wger language ID (default: 2 for English).",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Skip live wger API calls and use built-in sample exercises.",
    )
    parser.add_argument(
        "--no-llm",
        action="store_true",
        help="Skip Gemini/Ollama selection and use the deterministic draft builder.",
    )
    parser.add_argument(
        "--gemini-model",
        default="gemini-3.5-flash-lite",
        help="Gemini model name (default: gemini-3.5-flash-lite).",
    )
    parser.add_argument(
        "--ollama-model",
        default="qwen2.5:14b",
        help="Local Ollama fallback model (default: qwen2.5:14b).",
    )
    parser.add_argument(
        "--ollama-url",
        default=None,
        help="Override Ollama base URL (defaults to OLLAMA_HOST or http://127.0.0.1:11434).",
    )
    return parser


def _fallback_exercises() -> list[Exercise]:
    return [
        # Chest
        Exercise(id=1, name="Barbell Bench Press", primary_muscles=(MuscleGroup.CHEST,), equipment=("Barbell",)),
        Exercise(id=2, name="Incline Dumbbell Press", primary_muscles=(MuscleGroup.CHEST,), equipment=("Dumbbell",)),
        Exercise(id=3, name="Cable Chest Fly", primary_muscles=(MuscleGroup.CHEST,), equipment=("Cable",)),
        Exercise(id=4, name="Chest Dips", primary_muscles=(MuscleGroup.CHEST,), equipment=("Bodyweight",)),
        # Back
        Exercise(id=5, name="Barbell Row", primary_muscles=(MuscleGroup.BACK,), movement_tags=("spinal_loading",), equipment=("Barbell",)),
        Exercise(id=6, name="Pull-Ups", primary_muscles=(MuscleGroup.BACK,), equipment=("Bodyweight",)),
        Exercise(id=7, name="Seated Cable Row", primary_muscles=(MuscleGroup.BACK,), equipment=("Cable",)),
        Exercise(id=8, name="Lat Pulldown", primary_muscles=(MuscleGroup.BACK,), equipment=("Cable",)),
        # Quads
        Exercise(id=9, name="Back Squat", primary_muscles=(MuscleGroup.QUADS,), movement_tags=("spinal_loading", "deep_knee_flexion"), equipment=("Barbell",)),
        Exercise(id=10, name="Leg Press", primary_muscles=(MuscleGroup.QUADS,), movement_tags=("deep_knee_flexion",), equipment=("Machine",)),
        Exercise(id=11, name="Bulgarian Split Squat", primary_muscles=(MuscleGroup.QUADS,), movement_tags=("deep_knee_flexion",), equipment=("Dumbbell",)),
        Exercise(id=12, name="Leg Extension", primary_muscles=(MuscleGroup.QUADS,), equipment=("Machine",)),
        # Hamstrings / Glutes / Calves
        Exercise(id=13, name="Romanian Deadlift", primary_muscles=(MuscleGroup.HAMSTRINGS,), movement_tags=("spinal_loading",), equipment=("Barbell",)),
        Exercise(id=14, name="Lying Leg Curl", primary_muscles=(MuscleGroup.HAMSTRINGS,), equipment=("Machine",)),
        Exercise(id=15, name="Barbell Hip Thrust", primary_muscles=(MuscleGroup.HAMSTRINGS,), equipment=("Barbell",)),
        Exercise(id=16, name="Standing Calf Raise", primary_muscles=(MuscleGroup.HAMSTRINGS,), equipment=("Machine",)),
        # Shoulders
        Exercise(id=17, name="Overhead Press", primary_muscles=(MuscleGroup.SHOULDERS,), movement_tags=("overhead_press",), equipment=("Barbell",)),
        Exercise(id=18, name="Dumbbell Lateral Raise", primary_muscles=(MuscleGroup.SHOULDERS,), equipment=("Dumbbell",)),
        Exercise(id=19, name="Face Pull", primary_muscles=(MuscleGroup.SHOULDERS,), equipment=("Cable",)),
        Exercise(id=20, name="Rear Delt Fly", primary_muscles=(MuscleGroup.SHOULDERS,), equipment=("Dumbbell",)),
        # Arms
        Exercise(id=21, name="Barbell Biceps Curl", primary_muscles=(MuscleGroup.ARMS,), equipment=("Barbell",)),
        Exercise(id=22, name="Triceps Rope Pushdown", primary_muscles=(MuscleGroup.ARMS,), equipment=("Cable",)),
        Exercise(id=23, name="Incline Dumbbell Curl", primary_muscles=(MuscleGroup.ARMS,), equipment=("Dumbbell",)),
        Exercise(id=24, name="Overhead Triceps Extension", primary_muscles=(MuscleGroup.ARMS,), equipment=("Cable",)),
        # Core
        Exercise(id=25, name="Hanging Leg Raise", primary_muscles=(MuscleGroup.CORE,), equipment=("Bodyweight",)),
        Exercise(id=26, name="Cable Woodchopper", primary_muscles=(MuscleGroup.CORE,), equipment=("Cable",)),
        Exercise(id=27, name="Ab Wheel Rollout", primary_muscles=(MuscleGroup.CORE,), equipment=("Bodyweight",)),
        Exercise(id=28, name="Plank", primary_muscles=(MuscleGroup.CORE,), equipment=("Bodyweight",)),
    ]


def _load_exercises(
    offline: bool,
    language_id: int,
    target_muscles: Sequence[MuscleGroup] = (),
) -> list[Exercise]:
    if offline:
        catalog = _fallback_exercises()
    else:
        client = WgerClient()
        catalog = client.fetch_exercises(
            language_id=language_id,
            limit=60,
            target_muscles=target_muscles or None,
        ) or _fallback_exercises()

    if target_muscles:
        target_set = set(target_muscles)
        matched = [ex for ex in catalog if set(ex.primary_muscles) & target_set]
        if matched:
            return matched
    return catalog


def _draft_plan_from_catalog(
    exercises: list[Exercise],
    days_per_week: int,
    *,
    prompt: str = "",
    min_rest_days: int = 1,
    max_weekly_sets: int = 16,
    restrictions: Sequence[str] = (),
) -> TrainingPlan:
    blocked_tags = set(restrictions)
    safe_exercises = [
        ex for ex in exercises if not (set(ex.movement_tags) & blocked_tags)
    ] or exercises
    by_muscle: dict[MuscleGroup, list[Exercise]] = defaultdict(list)
    for ex in safe_exercises:
        for muscle in ex.primary_muscles:
            if ex not in by_muscle[muscle]:
                by_muscle[muscle].append(ex)

    day_indices = suggested_day_indices(days_per_week, min_rest_days)
    target_muscles = infer_target_muscles(prompt)

    if target_muscles:
        available_targets = [m for m in target_muscles if by_muscle.get(m)]
        if available_targets:
            focus_title = " / ".join(m.value.title() for m in available_targets)
            cursors: dict[MuscleGroup, int] = {m: 0 for m in available_targets}
            remaining_sets: dict[MuscleGroup, int] = {m: max_weekly_sets for m in available_targets}
            max_ex_per_muscle = 4 if len(available_targets) == 1 else max(1, 4 // len(available_targets))
            workouts: list[WorkoutDay] = []

            for idx, day_index in enumerate(day_indices, start=1):
                days_left = len(day_indices) - idx + 1
                items: list[PlannedSet] = []
                seen_ids: set[int] = set()

                for muscle in available_targets:
                    pool = by_muscle[muscle]
                    day_budget = max(1, remaining_sets[muscle] // days_left)
                    max_for_budget = max(1, day_budget // 2)
                    count = min(len(pool), max_ex_per_muscle, max_for_budget)

                    chosen_for_muscle: list[Exercise] = []
                    for _ in range(len(pool)):
                        if len(chosen_for_muscle) >= count:
                            break
                        ex = pool[cursors[muscle] % len(pool)]
                        cursors[muscle] += 1
                        if ex.id in seen_ids:
                            continue
                        seen_ids.add(ex.id)
                        chosen_for_muscle.append(ex)

                    if not chosen_for_muscle:
                        continue

                    base_sets = min(4, max(1, day_budget // len(chosen_for_muscle)))
                    remainder = max(0, min(day_budget - base_sets * len(chosen_for_muscle), len(chosen_for_muscle)))
                    allocated = 0
                    for ex_i, ex in enumerate(chosen_for_muscle):
                        ex_sets = min(4, base_sets + (1 if ex_i < remainder else 0))
                        allocated += ex_sets
                        items.append(PlannedSet(exercise=ex, sets=ex_sets, reps="8-12", rpe=7.5))
                    remaining_sets[muscle] = max(0, remaining_sets[muscle] - allocated)

                workouts.append(
                    WorkoutDay(
                        day_index=day_index,
                        label=f"Day {idx} - {focus_title} Focus",
                        items=items,
                    )
                )
            return TrainingPlan(days_per_week=len(workouts), workouts=workouts)

    split_templates: list[tuple[str, list[MuscleGroup]]] = [
        ("Upper A", [MuscleGroup.CHEST, MuscleGroup.BACK, MuscleGroup.SHOULDERS, MuscleGroup.ARMS]),
        ("Lower A", [MuscleGroup.QUADS, MuscleGroup.HAMSTRINGS, MuscleGroup.CORE]),
        ("Full Body", [MuscleGroup.CHEST, MuscleGroup.BACK, MuscleGroup.QUADS, MuscleGroup.SHOULDERS]),
        ("Upper B", [MuscleGroup.BACK, MuscleGroup.CHEST, MuscleGroup.ARMS, MuscleGroup.SHOULDERS]),
        ("Lower B", [MuscleGroup.HAMSTRINGS, MuscleGroup.QUADS, MuscleGroup.CORE]),
        ("Accessories", [MuscleGroup.SHOULDERS, MuscleGroup.ARMS, MuscleGroup.CORE]),
        ("Full Body B", [MuscleGroup.CHEST, MuscleGroup.BACK, MuscleGroup.HAMSTRINGS]),
    ]
    cursors_general: dict[MuscleGroup, int] = defaultdict(int)
    workouts = []
    for idx, day_index in enumerate(day_indices, start=1):
        label_suffix, muscles = split_templates[(idx - 1) % len(split_templates)]
        items = []
        seen_ids = set()
        for m in muscles:
            pool = by_muscle.get(m)
            if not pool:
                continue
            ex = pool[cursors_general[m] % len(pool)]
            cursors_general[m] += 1
            if ex.id in seen_ids:
                continue
            seen_ids.add(ex.id)
            items.append(PlannedSet(exercise=ex, sets=4, reps="6-10", rpe=7.5))
        workouts.append(
            WorkoutDay(day_index=day_index, label=f"Day {idx} - {label_suffix}", items=items)
        )

    return TrainingPlan(days_per_week=len(workouts), workouts=workouts)


def _format_plan(plan: TrainingPlan, selection: SelectionResult, notes: list[str]) -> str:
    model_label = f"{selection.provider}" + (f" ({selection.model})" if selection.model else "")
    lines: list[str] = [
        f"Draft selector: {model_label}",
        f"Plan ({plan.days_per_week} days/week):",
    ]
    if selection.fallback_reason:
        lines.append(f"Fallback reason: {selection.fallback_reason}")

    for day in plan.workouts:
        lines.append(f"\n{day.label} [day_index={day.day_index}]")
        for item in day.items:
            rpe_part = f" @ RPE {item.rpe}" if item.rpe is not None else ""
            lines.append(f"  - {item.exercise.name}: {item.sets}x{item.reps}{rpe_part}")

    if notes:
        lines.append("\nRule engine notes:")
        lines.extend(f"  * {note}" for note in notes)
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    _load_dotenv()
    args = _build_parser().parse_args(argv)

    triage = evaluate_triage(
        args.prompt,
        use_llm=not args.no_llm,
        gemini_model=args.gemini_model,
        ollama_model=args.ollama_model,
        ollama_url=args.ollama_url,
    )
    if triage.blocked:
        print(triage.message or "Wymagana konsultacja ze specjalistą.")
        if triage.reason:
            print(f"[triage reason: {triage.reason}]", file=sys.stderr)
        return 2

    profile = AthleteProfile(
        days_per_week=args.days,
        restrictions=list(args.restrict),
        max_weekly_sets_per_muscle=args.max_sets,
        min_rest_days_same_muscle=args.min_rest_days,
    )

    try:
        target_muscles = infer_target_muscles(args.prompt)
        exercises = _load_exercises(
            offline=args.offline,
            language_id=args.language_id,
            target_muscles=target_muscles,
        )
        deterministic_draft = _draft_plan_from_catalog(
            exercises,
            days_per_week=args.days,
            prompt=args.prompt,
            min_rest_days=args.min_rest_days,
            max_weekly_sets=args.max_sets,
            restrictions=args.restrict,
        )

        if args.no_llm:
            selection = SelectionResult(
                plan=deterministic_draft,
                provider="deterministic",
                model=None,
                fallback_reason="disabled_by_cli",
            )
        else:
            selection = select_draft_plan(
                prompt=args.prompt,
                profile=profile,
                catalog=exercises,
                deterministic_fallback=deterministic_draft,
                gemini_model=args.gemini_model,
                ollama_model=args.ollama_model,
                ollama_url=args.ollama_url,
            )

        final_plan, notes = finalize_plan(
            user_message=args.prompt,
            draft_plan=selection.plan,
            profile=profile,
        )
    except PlanBlockedError as exc:
        print(exc.message)
        return 2
    except Exception as exc:
        print(f"Error building plan: {exc}", file=sys.stderr)
        return 1

    print(_format_plan(final_plan, selection, notes))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())