from __future__ import annotations

import argparse
import sys

from .models import (
    AthleteProfile,
    Exercise,
    MuscleGroup,
    PlannedSet,
    TrainingPlan,
    WorkoutDay,
)
from .planner import PlanBlockedError, finalize_plan
from .selector import SelectionResult, select_draft_plan
from .triage import evaluate_triage
from .wger_client import WgerClient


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
        default="gemini-2.5-flash",
        help="Gemini model name (default: gemini-2.5-flash).",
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
        Exercise(id=1, name="Barbell Bench Press", primary_muscles=(MuscleGroup.CHEST,)),
        Exercise(id=2, name="Barbell Row", primary_muscles=(MuscleGroup.BACK,)),
        Exercise(
            id=3,
            name="Back Squat",
            primary_muscles=(MuscleGroup.QUADS,),
            movement_tags=("spinal_loading",),
        ),
        Exercise(
            id=4,
            name="Romanian Deadlift",
            primary_muscles=(MuscleGroup.HAMSTRINGS,),
            movement_tags=("spinal_loading",),
        ),
        Exercise(
            id=5,
            name="Overhead Press",
            primary_muscles=(MuscleGroup.SHOULDERS,),
            movement_tags=("overhead_press",),
        ),
    ]


def _load_exercises(offline: bool, language_id: int) -> list[Exercise]:
    if offline:
        return _fallback_exercises()
    client = WgerClient()
    exercises = client.fetch_exercises(language_id=language_id, limit=50)
    return exercises or _fallback_exercises()


def _draft_plan_from_catalog(exercises: list[Exercise], days_per_week: int) -> TrainingPlan:
    by_muscle: dict[MuscleGroup, Exercise] = {}
    for ex in exercises:
        muscle = ex.primary_muscles[0]
        by_muscle.setdefault(muscle, ex)

    day_specs = [
        (1, "Day 1 - Upper A", [MuscleGroup.CHEST, MuscleGroup.BACK, MuscleGroup.SHOULDERS]),
        (3, "Day 2 - Lower A", [MuscleGroup.QUADS, MuscleGroup.HAMSTRINGS, MuscleGroup.CORE]),
        (5, "Day 3 - Full Body", [MuscleGroup.CHEST, MuscleGroup.BACK, MuscleGroup.QUADS]),
    ]
    workouts: list[WorkoutDay] = []
    for day_index, label, muscles in day_specs[: max(1, min(days_per_week, len(day_specs)))]:
        items = [
            PlannedSet(exercise=by_muscle[m], sets=4, reps="6-10", rpe=7.5)
            for m in muscles
            if m in by_muscle
        ]
        workouts.append(WorkoutDay(day_index=day_index, label=label, items=items))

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
        exercises = _load_exercises(offline=args.offline, language_id=args.language_id)
        deterministic_draft = _draft_plan_from_catalog(exercises, days_per_week=args.days)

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