from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class MuscleGroup(str, Enum):
    CHEST = "chest"
    BACK = "back"
    QUADS = "quads"
    HAMSTRINGS = "hamstrings"
    SHOULDERS = "shoulders"
    ARMS = "arms"
    CORE = "core"


@dataclass(frozen=True)
class Exercise:
    id: int
    name: str
    primary_muscles: tuple[MuscleGroup, ...]
    movement_tags: tuple[str, ...] = ()  # np. "spinal_loading", "overhead_press", "deep_knee_flexion"
    equipment: tuple[str, ...] = ()


@dataclass
class PlannedSet:
    exercise: Exercise
    sets: int
    reps: str
    rpe: float | None = None


@dataclass
class WorkoutDay:
    day_index: int          # np. 1, 2, 4, 5
    label: str
    items: list[PlannedSet] = field(default_factory=list)


@dataclass
class TrainingPlan:
    days_per_week: int
    workouts: list[WorkoutDay]
    contraindications: list[str] = field(default_factory=list)


@dataclass
class RuleViolation:
    code: str
    message: str
    severity: str = "error"  # "error" | "warning"


@dataclass
class AthleteProfile:
    level: str = "intermediate"
    days_per_week: int = 3
    restrictions: list[str] = field(default_factory=list)  # np. ["overhead_press"]
    max_weekly_sets_per_muscle: int = 16
    min_rest_days_same_muscle: int = 1