from __future__ import annotations

import json
import os
import re
import time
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


_FULL_BODY_PATTERN = re.compile(
    r"\b(fbw|full[\s-]*body|cał\w*\s+ciał\w*|ogólnorozwoj\w*)\b",
    re.I,
)

_MUSCLE_PATTERNS: tuple[tuple[re.Pattern[str], tuple[MuscleGroup, ...]], ...] = (
    (
        re.compile(
            r"\b(klatk\w*|klat[ęyiaą]|piersiow\w*|chest|pecs?|pectoral\w*)\b",
            re.I,
        ),
        (MuscleGroup.CHEST,),
    ),
    (
        re.compile(
            r"\b(plec\w*|grzbiet\w*|najszersz\w*|kaptur\w*|back|lats?|traps?|rhomboid\w*)\b",
            re.I,
        ),
        (MuscleGroup.BACK,),
    ),
    (
        re.compile(
            r"\b(czwórk\w*|czworogłow\w*|quads?|quadriceps?)\b",
            re.I,
        ),
        (MuscleGroup.QUADS,),
    ),
    (
        re.compile(
            r"\b(dwójk\w*|dwugłow\w*|poślad\w*|łydk\w*|łydek|hamstrings?|glutes?|calves|calf)\b",
            re.I,
        ),
        (MuscleGroup.HAMSTRINGS,),
    ),
    (
        re.compile(
            r"\b(nog\w*|nóg|nóżk\w*|ud|uda|udach|udami|udo|legs?|lower[\s-]*body|lower|dół\s+ciała|doln\w*\s+parti\w*)\b",
            re.I,
        ),
        (MuscleGroup.QUADS, MuscleGroup.HAMSTRINGS),
    ),
    (
        re.compile(
            r"\b(bark\w*|naramienn\w*|ohp|shoulders?|delts?|deltoid\w*)\b",
            re.I,
        ),
        (MuscleGroup.SHOULDERS,),
    ),
    (
        re.compile(
            r"\b(ręc\w*|rąk|ręk\w*|ramion\w*|rami[ęe]\w*|biceps\w*|bic[aeu]\w*|bicek|triceps\w*|tric[aeu]\w*|tricek|przedram\w*|arms?|biceps?|triceps?|forearms?)\b",
            re.I,
        ),
        (MuscleGroup.ARMS,),
    ),
    (
        re.compile(
            r"\b(brzuch\w*|brzuszk\w*|korpus\w*|skośn\w*|abs|abdominal\w*|core|obliques?)\b",
            re.I,
        ),
        (MuscleGroup.CORE,),
    ),
    (
        re.compile(
            r"\b(upper[\s-]*body|upper|gór\w*\s+ciał\w*|górn\w*\s+parti\w*)\b",
            re.I,
        ),
        (MuscleGroup.CHEST, MuscleGroup.BACK, MuscleGroup.SHOULDERS, MuscleGroup.ARMS),
    ),
    (
        re.compile(r"\bpush\b", re.I),
        (MuscleGroup.CHEST, MuscleGroup.SHOULDERS, MuscleGroup.ARMS),
    ),
    (
        re.compile(r"\bpull\b", re.I),
        (MuscleGroup.BACK, MuscleGroup.ARMS),
    ),
)


def infer_target_muscles(prompt: str) -> tuple[MuscleGroup, ...]:
    """Extract requested muscle groups from Polish or English prompt (including inflections)."""
    if not prompt:
        return ()

    matched: list[MuscleGroup] = []
    for pattern, groups in _MUSCLE_PATTERNS:
        if pattern.search(prompt):
            for group in groups:
                if group not in matched:
                    matched.append(group)

    if not matched and _FULL_BODY_PATTERN.search(prompt):
        return ()

    return tuple(matched)


def suggested_day_indices(days_per_week: int, min_rest_days: int = 1) -> list[int]:
    days = max(1, min(days_per_week, 7))
    if min_rest_days >= 2:
        step = min_rest_days + 1
        spaced = [1 + i * step for i in range(days) if 1 + i * step <= 7]
        if len(spaced) == days:
            return spaced
    presets: dict[int, list[int]] = {
        1: [1],
        2: [1, 4],
        3: [1, 3, 5],
        4: [1, 3, 5, 7] if min_rest_days >= 1 else [1, 2, 4, 5],
        5: [1, 2, 3, 5, 6],
        6: [1, 2, 3, 4, 5, 6],
        7: [1, 2, 3, 4, 5, 6, 7],
    }
    return presets[days]


def _prioritize_catalog(
    catalog: list[Exercise],
    target_muscles: tuple[MuscleGroup, ...],
) -> list[Exercise]:
    if not target_muscles:
        return catalog
    target_set = set(target_muscles)
    matching = [ex for ex in catalog if set(ex.primary_muscles) & target_set]
    if len(matching) >= 4:
        return matching
    others = [ex for ex in catalog if not (set(ex.primary_muscles) & target_set)]
    return matching + others


def _assert_draft_complete(
    plan: TrainingPlan,
    profile: AthleteProfile,
    catalog: list[Exercise],
    prompt: str = "",
) -> None:
    if not plan.workouts:
        raise ValueError("incomplete_draft:empty_workouts")

    all_items = [item for day in plan.workouts for item in day.items]
    covered = {
        m
        for item in all_items
        for m in item.exercise.primary_muscles
    }
    available = {m for ex in catalog for m in ex.primary_muscles}
    target_muscles = infer_target_muscles(prompt)

    issues: list[str] = []
    if len(plan.workouts) < profile.days_per_week:
        issues.append(f"short_week({len(plan.workouts)}/{profile.days_per_week})")

    if target_muscles:
        available_targets = [m for m in target_muscles if m in available]
        if available_targets:
            target_set = set(available_targets)
            if not (covered & target_set):
                missing = ",".join(m.value for m in available_targets)
                issues.append(f"missing_target({missing})")
            else:
                on_topic = sum(
                    1 for item in all_items if set(item.exercise.primary_muscles) & target_set
                )
                if on_topic * 2 < len(all_items):
                    issues.append("off_topic_plan")
    else:
        for required in (MuscleGroup.CHEST, MuscleGroup.BACK, MuscleGroup.QUADS):
            if required in available and required not in covered:
                issues.append(f"missing_{required.value}")

    hard_issues = [i for i in issues if not i.startswith("short_week(")]
    if hard_issues:
        raise ValueError("incomplete_draft:" + ",".join(issues))


_RETRYABLE_HTTP_CODES = {429, 500, 502, 503, 504}


def _post_json(
    url: str,
    payload: dict,
    headers: dict[str, str],
    timeout: float,
    max_retries: int = 3,
) -> dict:
    body = json.dumps(payload).encode("utf-8")
    for attempt in range(max_retries + 1):
        req = urllib.request.Request(url, data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            if exc.code in _RETRYABLE_HTTP_CODES and attempt < max_retries:
                time.sleep(1.5 * (2**attempt))
                continue
            raise
    raise RuntimeError("unreachable")


def _extract_json_object(text: str) -> dict | list:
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
    target_muscles = infer_target_muscles(prompt)
    effective_catalog = _prioritize_catalog(catalog, target_muscles)
    compact_catalog = [
        {
            "id": ex.id,
            "name": ex.name,
            "muscles": [m.value for m in ex.primary_muscles],
            "tags": list(ex.movement_tags),
        }
        for ex in effective_catalog
    ]
    day_hint = suggested_day_indices(profile.days_per_week, profile.min_rest_days_same_muscle)
    schema_hint = {
        "workouts": [
            {
                "day_index": day_hint[0],
                "label": "Day 1 - Focus",
                "items": [{"exercise_id": 1, "sets": 3, "reps": "6-10", "rpe": 7.5}],
            }
        ]
    }
    if target_muscles:
        focus_names = ", ".join(m.value for m in target_muscles)
        focus_instruction = (
            f"Requested muscle group focus: [{focus_names}]. "
            "Select exercises strictly matching these requested muscle groups (do NOT add unrelated muscle groups). "
            "Vary exercises across workout days so each day is distinct when catalog has enough options.\n"
        )
    else:
        focus_instruction = (
            "No single muscle focus specified: build a balanced multi-muscle strength plan "
            "covering chest, back, legs (quads/hamstrings), shoulders, arms, and core across the week, "
            "varying exercises between days.\n"
        )
    retry_line = f"Retry requirement: {retry_feedback}\n" if retry_feedback else ""
    return (
        "Select exercises strictly from catalog ids for a strength training draft.\n"
        "Do not diagnose, treat, or prescribe rehab.\n"
        f"Return EXACTLY {profile.days_per_week} workout objects with distinct day_index values in 1..7 "
        f"(recommended day_index sequence: {day_hint}).\n"
        f"Respect at least {profile.min_rest_days_same_muscle} full rest day(s) between sessions training the same muscle group.\n"
        "Include 3-4 exercises per day when the catalog has enough matching exercises.\n"
        f"{focus_instruction}"
        f"{retry_line}"
        f"User request: {prompt}\n"
        f"Days per week: {profile.days_per_week}\n"
        f"Max weekly sets per muscle: {profile.max_weekly_sets_per_muscle}\n"
        f"Blocked movement tags: {profile.restrictions}\n"
        f"Catalog: {json.dumps(compact_catalog)}\n"
        f"Return ONLY JSON matching: {json.dumps(schema_hint)}"
    )


def _hydrate_plan(
    raw: dict | list,
    catalog: list[Exercise],
    profile: AthleteProfile,
    prompt: str = "",
) -> TrainingPlan:
    if isinstance(raw, list):
        workouts_raw = raw
    elif isinstance(raw, dict):
        workouts_raw = raw.get("workouts", [])
    else:
        raise ValueError("Model returned unexpected JSON payload type.")

    if not isinstance(workouts_raw, list):
        raise ValueError("Model returned non-list workouts payload.")

    by_id = {ex.id: ex for ex in catalog}
    workouts: list[WorkoutDay] = []
    for idx, day_obj in enumerate(workouts_raw[: profile.days_per_week], start=1):
        if not isinstance(day_obj, dict):
            continue
        items: list[PlannedSet] = []
        raw_items = day_obj.get("items", [])
        if not isinstance(raw_items, list):
            continue
        for item in raw_items:
            if not isinstance(item, dict):
                continue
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
    try:
        plan = _hydrate_plan(raw, catalog, profile, prompt)
    except ValueError as exc:
        raw_retry = _call_gemini_raw(
            prompt, profile, catalog, model, api_key, timeout, retry_feedback=str(exc)
        )
        return _hydrate_plan(raw_retry, catalog, profile, prompt)

    if len(plan.workouts) < profile.days_per_week:
        day_hint = suggested_day_indices(profile.days_per_week, profile.min_rest_days_same_muscle)
        feedback = (
            f"returned {len(plan.workouts)}/{profile.days_per_week} days; "
            f"output all {profile.days_per_week} days with day_index {day_hint}."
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
    try:
        plan = _hydrate_plan(raw, catalog, profile, prompt)
    except ValueError as exc:
        raw_retry = _call_ollama_raw(
            prompt, profile, catalog, model, base_url, timeout, retry_feedback=str(exc)
        )
        return _hydrate_plan(raw_retry, catalog, profile, prompt)

    if len(plan.workouts) < profile.days_per_week:
        day_hint = suggested_day_indices(profile.days_per_week, profile.min_rest_days_same_muscle)
        feedback = (
            f"returned {len(plan.workouts)}/{profile.days_per_week} days; "
            f"output all {profile.days_per_week} days with day_index {day_hint}."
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
    gemini_model: str = "gemini-3.5-flash-lite",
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
        except (urllib.error.URLError, TimeoutError, KeyError, ValueError, TypeError, AttributeError, json.JSONDecodeError) as exc:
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
    except (urllib.error.URLError, TimeoutError, KeyError, ValueError, TypeError, AttributeError, json.JSONDecodeError) as exc:
        combined_reason = f"{fallback_reason}; ollama_failed: {type(exc).__name__}: {exc}"
        return SelectionResult(
            plan=deterministic_fallback,
            provider="deterministic",
            model=None,
            fallback_reason=combined_reason,
        )