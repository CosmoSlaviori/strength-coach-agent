from __future__ import annotations

from collections.abc import Sequence

import httpx

from .models import Exercise, MuscleGroup

# Real wger /api/v2/exercisecategory/ IDs:
# 8=Arms, 9=Legs, 10=Abs, 11=Chest, 12=Back, 13=Shoulders, 14=Calves, 15=Cardio
WGER_CATEGORY_MAP: dict[int, MuscleGroup] = {
    8: MuscleGroup.ARMS,
    9: MuscleGroup.QUADS,
    10: MuscleGroup.CORE,
    11: MuscleGroup.CHEST,
    12: MuscleGroup.BACK,
    13: MuscleGroup.SHOULDERS,
    14: MuscleGroup.HAMSTRINGS,
}

# Real wger /api/v2/muscle/ IDs used to split Legs (category 9) into QUADS vs HAMSTRINGS
# and as fallback when category is missing.
WGER_MUSCLE_MAP: dict[int, MuscleGroup] = {
    1: MuscleGroup.ARMS,        # Biceps brachii
    2: MuscleGroup.SHOULDERS,   # Anterior deltoid
    4: MuscleGroup.CHEST,       # Pectoralis major
    5: MuscleGroup.ARMS,        # Triceps brachii
    6: MuscleGroup.CORE,        # Rectus abdominis
    7: MuscleGroup.HAMSTRINGS,  # Gastrocnemius (Calves)
    8: MuscleGroup.HAMSTRINGS,  # Gluteus maximus (Glutes)
    9: MuscleGroup.BACK,        # Trapezius
    10: MuscleGroup.QUADS,      # Quadriceps femoris
    11: MuscleGroup.HAMSTRINGS, # Biceps femoris (Hamstrings)
    12: MuscleGroup.BACK,       # Latissimus dorsi
    13: MuscleGroup.ARMS,       # Brachialis
    14: MuscleGroup.CORE,       # Obliquus externus abdominis
    15: MuscleGroup.HAMSTRINGS, # Soleus
}

MUSCLE_TO_WGER_CATEGORIES: dict[MuscleGroup, tuple[int, ...]] = {
    MuscleGroup.ARMS: (8,),
    MuscleGroup.CORE: (10,),
    MuscleGroup.CHEST: (11,),
    MuscleGroup.BACK: (12,),
    MuscleGroup.SHOULDERS: (13,),
    MuscleGroup.QUADS: (9,),
    MuscleGroup.HAMSTRINGS: (9, 14),
}

_DEFAULT_STRENGTH_CATEGORIES: tuple[int, ...] = (11, 12, 9, 13, 8, 10)
_LEG_MUSCLES = {MuscleGroup.QUADS, MuscleGroup.HAMSTRINGS}


def _extract_translation_name(translations: list[dict], language_id: int) -> str | None:
    preferred = next(
        (
            str(t["name"]).strip()
            for t in translations
            if t.get("language") == language_id and str(t.get("name") or "").strip()
        ),
        None,
    )
    if preferred:
        return preferred

    if language_id != 2:
        english = next(
            (
                str(t["name"]).strip()
                for t in translations
                if t.get("language") == 2 and str(t.get("name") or "").strip()
            ),
            None,
        )
        if english:
            return english

    return next(
        (str(t["name"]).strip() for t in translations if str(t.get("name") or "").strip()),
        None,
    )


def _infer_movement_tags(name: str) -> tuple[str, ...]:
    lower = name.lower()
    tags: list[str] = []
    if any(tok in lower for tok in ("overhead", "military press", "shoulder press", "arnold press")):
        tags.append("overhead_press")
    if any(tok in lower for tok in ("squat", "deadlift", "good morning", "barbell row")):
        tags.append("spinal_loading")
    if "squat" in lower or "lunge" in lower:
        tags.append("deep_knee_flexion")
    return tuple(tags)


def _resolve_primary_muscles(row: dict) -> tuple[MuscleGroup, ...]:
    cat_id = (row.get("category") or {}).get("id")
    if cat_id == 15:  # Cardio
        return ()

    if cat_id == 9:  # Legs: distinguish quads vs hamstrings/glutes via wger muscle IDs
        leg_muscles: list[MuscleGroup] = []
        for m in row.get("muscles") or []:
            mapped = WGER_MUSCLE_MAP.get(m.get("id"))
            if mapped in _LEG_MUSCLES and mapped not in leg_muscles:
                leg_muscles.append(mapped)
        if leg_muscles:
            return tuple(leg_muscles)
        return (MuscleGroup.QUADS,)

    cat_muscle = WGER_CATEGORY_MAP.get(cat_id)
    if cat_muscle is not None:
        return (cat_muscle,)

    inferred: list[MuscleGroup] = []
    for m in row.get("muscles") or []:
        mapped = WGER_MUSCLE_MAP.get(m.get("id"))
        if mapped is not None and mapped not in inferred:
            inferred.append(mapped)
    return tuple(inferred[:2])


class WgerClient:
    def __init__(self, base_url: str = "https://wger.de/api/v2", timeout: float = 10.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def _parse_rows(self, rows: list[dict], language_id: int) -> list[Exercise]:
        results: list[Exercise] = []
        for row in rows:
            muscles = _resolve_primary_muscles(row)
            if not muscles:
                continue

            translations = row.get("translations") or []
            name = _extract_translation_name(translations, language_id)
            if not name:
                continue

            equipment = tuple(
                str(eq.get("name")).strip()
                for eq in (row.get("equipment") or [])
                if eq.get("name")
            )
            results.append(
                Exercise(
                    id=int(row["id"]),
                    name=name,
                    primary_muscles=muscles,
                    movement_tags=_infer_movement_tags(name),
                    equipment=equipment,
                )
            )
        return results

    def fetch_exercises(
        self,
        language_id: int = 2,
        limit: int = 100,
        target_muscles: Sequence[MuscleGroup] | None = None,
    ) -> list[Exercise]:
        url = f"{self.base_url}/exerciseinfo/"
        categories: list[int] = []
        if target_muscles:
            for muscle in target_muscles:
                for cat_id in MUSCLE_TO_WGER_CATEGORIES.get(muscle, ()):
                    if cat_id not in categories:
                        categories.append(cat_id)
        if not categories:
            categories = list(_DEFAULT_STRENGTH_CATEGORIES)

        per_category_limit = max(10, (limit + len(categories) - 1) // len(categories))
        seen_ids: set[int] = set()
        results: list[Exercise] = []

        with httpx.Client(timeout=self.timeout) as client:
            for cat_id in categories:
                params = {"category": cat_id, "limit": per_category_limit}
                resp = client.get(url, params=params)
                resp.raise_for_status()
                payload = resp.json()
                for ex in self._parse_rows(payload.get("results", []), language_id):
                    if ex.id in seen_ids:
                        continue
                    seen_ids.add(ex.id)
                    results.append(ex)

        if target_muscles:
            target_set = set(target_muscles)
            matched = [ex for ex in results if set(ex.primary_muscles) & target_set]
            if matched:
                return matched[:limit]

        return results[:limit]