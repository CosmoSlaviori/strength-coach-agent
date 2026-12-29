from __future__ import annotations

import httpx

from .models import Exercise, MuscleGroup

WGER_CATEGORY_MAP: dict[int, MuscleGroup] = {
    8: MuscleGroup.ARMS,
    9: MuscleGroup.HAMSTRINGS,
    10: MuscleGroup.CHEST,
    11: MuscleGroup.BACK,
    12: MuscleGroup.SHOULDERS,
    13: MuscleGroup.SHOULDERS,
    14: MuscleGroup.CORE,
    15: MuscleGroup.QUADS,
}


class WgerClient:
    def __init__(self, base_url: str = "https://wger.de/api/v2", timeout: float = 10.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def fetch_exercises(self, language_id: int = 2, limit: int = 100) -> list[Exercise]:
        url = f"{self.base_url}/exerciseinfo/"
        params = {"language": language_id, "limit": limit}
        with httpx.Client(timeout=self.timeout) as client:
            resp = client.get(url, params=params)
            resp.raise_for_status()
            payload = resp.json()

        results: list[Exercise] = []
        for row in payload.get("results", []):
            cat_id = (row.get("category") or {}).get("id")
            muscle = WGER_CATEGORY_MAP.get(cat_id)
            if muscle is None:
                continue

            translations = row.get("translations") or []
            name = next(
                (t.get("name") for t in translations if t.get("name")),
                f"Exercise #{row.get('id')}",
            )
            results.append(
                Exercise(
                    id=int(row["id"]),
                    name=name.strip(),
                    primary_muscles=(muscle,),
                )
            )
        return results