from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from dataclasses import dataclass

from .models import AthleteProfile, Exercise, MuscleGroup, PlannedSet, TrainingPlan, WorkoutDay


@dataclass(frozen=True)
class SelectionResult:
    plan: TrainingPlan
    provider: str  # e.g. "gemini", "ollama", "deterministic"
    model: str | None = None
    fallback_reason: str | None = None


_LOWER_TOKENS = ("nogi", "legs", "lower body", "lower", "łydki", "dwójki", "czwórki")
_FOCUSED_TOKENS = (
    "barki", "shoulders", "delts", "ohp",
    "brzuch", "abs", "core",
    "plecy", "back", "klatka", "chest",
    "ręce", "arms", "biceps", "triceps",
)


def _assert_draft_complete(
    plan: TrainingPlan,
    profile: AthleteProfile,
    catalog: list[Exercise],
    prompt: str = "",
) -> None:
    if not plan.workouts:
        raise ValueError("incomplete_draft:empty_workouts")

    covered = {
        m
        for day in plan.workouts
        for item in day.items
        for m in item.exercise.primary_muscles
    }
    available = {m for ex in catalog for m in ex.primary_muscles}
    lower_prompt = prompt.lower()

    issues: list[str] = []
    if len(plan.workouts) < profile.days_per_week:
        issues.append(f"short_week({len(plan.workouts)}/{profile.days_per_week})")

    if any(tok in lower_prompt for tok in _FOCUSED_TOKENS):
        required_muscles: tuple[MuscleGroup, ...] = ()
    elif any(tok in lower_prompt for tok in _LOWER_TOKENS):
        required_muscles = (MuscleGroup.QUADS,)
    else:
        required_muscles = (MuscleGroup.CHEST, MuscleGroup.BACK, MuscleGroup.QUADS)

    for required in required_muscles:
        if required in available and required not in covered:
            issues.append(f"missing_{required.value}")

    hard_issues = [i for i in issues if not i.startswith("short_week(")]
    if hard_issues:
        raise ValueError("incomplete_draft:" + ",".join(issues))


def _post_json(url: str, payload: dict, headers: dict[str, str], timeout: float) -> dict:
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _extract_json_object(text: str) -> dict:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        lines = [ln for ln in cleaned.splitlines() if not ln.strip().startswith("```")]
        cleaned = "\n".join(lines).strip()
    return json.loads(cleaned)


def _build_prompt(
    prompt: str,
    profile: AthleteProfile,
    catalog: list[Exercise],
    retry_feedback: str | None = None,
) -> str:
    compact_catalog = [
        {
            "id": ex.id,
            "name": ex.name,
            "muscles": [m.value for m in ex.primary_muscles],
            "tags": list(ex.movement_tags),
        }
        for ex in catalog
    ]
    schema_hint = {
        "workouts": [
            {
                "day_index": 1,
                "label": "Day 1 - Focus",
                "items": [{"exercise_id": 1, "sets": 3, "reps": "6-10", "rpe": 7.5}],
            }
        ]
    }
    retry_line = f"Retry requirement: {retry_feedback}\n" if retry_feedback else ""
    return (
        "Select exercises strictly from catalog ids for a strength training draft.\n"
        "Do not diagnose, treat, or prescribe rehab.\n"
        f"Return EXACTLY {profile.days_per_week} workout objects with day_index 1..{profile.days_per_week}.\n"
        "Include at least 2-3 exercises per day when the catalog has enough matches for the user request.\n"
        "Prioritize exercises matching the requested focus (e.g. abs/core for 'brzuch').\n"
        f"{retry_line}"
        f"User request: {prompt}\n"
        f"Days per week: {profile.days_per_week}\n"
        f"Max weekly sets per muscle: {profile.max_weekly_sets_per_muscle}\n"
        f"Blocked movement tags: {profile.restrictions}\n"
        f"Catalog: {json.dumps(compact_catalog)}\n"
        f"Return ONLY JSON matching: {json.dumps(schema_hint)}"
    )


def _hydrate_plan(
    raw: dict,
    catalog: list[Exercise],
    profile: AthleteProfile,
    prompt: str = "",
) -> TrainingPlan:
    by_id = {ex.id: ex for ex in catalog}
    workouts: list[WorkoutDay] = []
    for idx, day_obj in enumerate(raw.get("workouts", [])[: profile.days_per_week], start=1):
        items: list[PlannedSet] = []
        for item in day_obj.get("items", []):
            ex = by_id.get(item.get("exercise_id"))
            if ex is None:
                continue
            sets = max(1, min(int(item.get("sets", 3)), 8))
            reps = str(item.get("reps", "6-10"))
            rpe_raw = item.get("rpe")
            rpe = float(rpe_raw) if isinstance(rpe_raw, (int, float)) else None
            items.append(PlannedSet(exercise=ex, sets=sets, reps=reps, rpe=rpe))
        if items:
            workouts.append(
                WorkoutDay(
                    day_index=int(day_obj.get("day_index", idx)),
                    label=str(day_obj.get("label", f"Day {idx}")),
                    items=items,
                )
            )
    if not workouts:
        raise ValueError("Model returned no valid catalog exercises.")

    plan = TrainingPlan(days_per_week=len(workouts), workouts=workouts)
    _assert_draft_complete(plan, profile, catalog, prompt)
    return plan


def _call_gemini_raw(
    prompt: str,
    profile: AthleteProfile,
    catalog: list[Exercise],
    model: str,
    api_key: str,
    timeout: float,
    retry_feedback: str | None = None,
) -> dict:
    url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"{model}:generateContent?key={api_key}"
    )
    payload = {
        "contents": [
            {"parts": [{"text": _build_prompt(prompt, profile, catalog, retry_feedback)}]}
        ],
        "generationConfig": {
            "temperature": 0.2,
            "responseMimeType": "application/json",
        },
    }
    data = _post_json(url, payload, {"Content-Type": "application/json"}, timeout=timeout)
    text = data["candidates"][0]["content"]["parts"][0]["text"]
    return _extract_json_object(text)


def _call_ollama_raw(
    prompt: str,
    profile: AthleteProfile,
    catalog: list[Exercise],
    model: str,
    base_url: str,
    timeout: float,
    retry_feedback: str | None = None,
) -> dict:
    url = f"{base_url.rstrip('/')}/api/chat"
    payload = {
        "model": model,
        "stream": False,
        "format": "json",
        "keep_alive": "30m",
        "messages": [
            {"role": "system", "content": "Output valid JSON only."},
            {
                "role": "user",
                "content": _build_prompt(prompt, profile, catalog, retry_feedback),
            },
        ],
        "options": {"temperature": 0.2},
    }
    data = _post_json(url, payload, {"Content-Type": "application/json"}, timeout=timeout)
    text = data["message"]["content"]
    return _extract_json_object(text)


def _select_via_gemini(
    prompt: str,
    profile: AthleteProfile,
    catalog: list[Exercise],
    model: str,
    api_key: str,
    timeout: float,
) -> TrainingPlan:
    raw = _call_gemini_raw(prompt, profile, catalog, model, api_key, timeout)
    plan = _hydrate_plan(raw, catalog, profile, prompt)
    if len(plan.workouts) < profile.days_per_week:
        feedback = (
            f"returned {len(plan.workouts)}/{profile.days_per_week} days; "
            f"output all {profile.days_per_week} days with distinct day_index 1..{profile.days_per_week}."
        )
        raw_retry = _call_gemini_raw(
            prompt, profile, catalog, model, api_key, timeout, retry_feedback=feedback
        )
        retry_plan = _hydrate_plan(raw_retry, catalog, profile, prompt)
        if len(retry_plan.workouts) >= len(plan.workouts):
            plan = retry_plan
    return plan


def _select_via_ollama(
    prompt: str,
    profile: AthleteProfile,
    catalog: list[Exercise],
    model: str,
    base_url: str,
    timeout: float,
) -> TrainingPlan:
    raw = _call_ollama_raw(prompt, profile, catalog, model, base_url, timeout)
    plan = _hydrate_plan(raw, catalog, profile, prompt)
    if len(plan.workouts) < profile.days_per_week:
        feedback = (
            f"returned {len(plan.workouts)}/{profile.days_per_week} days; "
            f"output all {profile.days_per_week} days with distinct day_index 1..{profile.days_per_week}."
        )
        raw_retry = _call_ollama_raw(
            prompt, profile, catalog, model, base_url, timeout, retry_feedback=feedback
        )
        retry_plan = _hydrate_plan(raw_retry, catalog, profile, prompt)
        if len(retry_plan.workouts) >= len(plan.workouts):
            plan = retry_plan
    return plan


def select_draft_plan(
    prompt: str,
    profile: AthleteProfile,
    catalog: list[Exercise],
    deterministic_fallback: TrainingPlan,
    *,
    gemini_model: str = "gemini-2.5-flash",
    ollama_model: str = "qwen2.5:14b",
    ollama_url: str | None = None,
    timeout: float = 180.0,
) -> SelectionResult:
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    ollama_endpoint = ollama_url or os.getenv("OLLAMA_HOST", "http://127.0.0.1:11434")

    fallback_reason: str | None = None

    if api_key:
        try:
            plan = _select_via_gemini(prompt, profile, catalog, gemini_model, api_key, timeout)
            return SelectionResult(plan=plan, provider="gemini", model=gemini_model)
        except (urllib.error.URLError, TimeoutError, KeyError, ValueError, json.JSONDecodeError) as exc:
            fallback_reason = f"gemini_failed: {type(exc).__name__}: {exc}"
    else:
        fallback_reason = "gemini_key_missing"

    try:
        plan = _select_via_ollama(prompt, profile, catalog, ollama_model, ollama_endpoint, timeout)
        return SelectionResult(
            plan=plan,
            provider="ollama",
            model=ollama_model,
            fallback_reason=fallback_reason,
        )
    except (urllib.error.URLError, TimeoutError, KeyError, ValueError, json.JSONDecodeError) as exc:
        combined_reason = f"{fallback_reason}; ollama_failed: {type(exc).__name__}: {exc}"
        return SelectionResult(
            plan=deterministic_fallback,
            provider="deterministic",
            model=None,
            fallback_reason=combined_reason,
        )