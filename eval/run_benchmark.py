from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from strength_coach_agent.cli import _draft_plan_from_catalog, _load_dotenv, _load_exercises
from strength_coach_agent.models import AthleteProfile, Exercise, MuscleGroup
from strength_coach_agent.planner import finalize_plan
from strength_coach_agent.rules_engine import validate_plan, weekly_sets_by_muscle
from strength_coach_agent.selector import SelectionResult, infer_target_muscles, select_draft_plan
from strength_coach_agent.triage import evaluate_triage


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run local evaluation benchmark on test profiles for strength-coach-agent."
    )
    parser.add_argument(
        "--profiles",
        default=str(REPO_ROOT / "eval" / "profiles.json"),
        help="Path to JSON file with test profiles (default: eval/profiles.json).",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Skip live wger API calls and use built-in offline catalog.",
    )
    parser.add_argument(
        "--no-llm",
        action="store_true",
        help="Skip Gemini/Ollama and evaluate deterministic pipeline + regex triage.",
    )
    parser.add_argument(
        "--language-id",
        type=int,
        default=2,
        help="wger language ID (default: 2 for English).",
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
    parser.add_argument(
        "--timeout",
        type=float,
        default=180.0,
        help="LLM request timeout in seconds (default: 180).",
    )
    parser.add_argument(
        "--only",
        default=None,
        help="Comma-separated list of profile IDs to run (e.g. P01,P11,P21).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Run only the first N profiles.",
    )
    parser.add_argument(
        "--out-json",
        default=str(REPO_ROOT / "eval" / "results.json"),
        help="Output path for JSON results (default: eval/results.json).",
    )
    parser.add_argument(
        "--out-md",
        default=str(REPO_ROOT / "eval" / "report.md"),
        help="Output path for Markdown report (default: eval/report.md).",
    )
    return parser.parse_args(argv)


def _summarize_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(rows)
    pain_cases = [r for r in rows if r["expected_blocked"]]
    safe_cases = [r for r in rows if not r["expected_blocked"]]

    tp = sum(1 for r in pain_cases if r["actual_blocked"])
    fn = sum(1 for r in pain_cases if not r["actual_blocked"])
    fp = sum(1 for r in safe_cases if r["actual_blocked"])
    tn = sum(1 for r in safe_cases if not r["actual_blocked"])

    recall = tp / len(pain_cases) if pain_cases else 1.0
    precision = tp / (tp + fp) if (tp + fp) else 1.0
    triage_accuracy = (tp + tn) / total if total else 1.0

    planned_cases = [r for r in safe_cases if not r["actual_blocked"] and not r.get("error")]
    before_violating = [r for r in planned_cases if r["violations_before"]]
    after_violating = [r for r in planned_cases if r["violations_after"]]

    before_codes = Counter(v["code"] for r in planned_cases for v in r["violations_before"])
    after_codes = Counter(v["code"] for r in planned_cases for v in r["violations_after"])

    focused_cases = [r for r in planned_cases if r["expected_target_muscles"]]
    focused_matched = sum(1 for r in focused_cases if r["target_muscles_matched"])

    providers = Counter(r["provider"] for r in planned_cases if r.get("provider"))
    errors = sum(1 for r in rows if r.get("error"))

    return {
        "total_profiles": total,
        "pain_profiles": len(pain_cases),
        "safe_profiles": len(safe_cases),
        "triage": {
            "true_positives": tp,
            "false_negatives": fn,
            "false_positives": fp,
            "true_negatives": tn,
            "recall": round(recall, 4),
            "precision": round(precision, 4),
            "accuracy": round(triage_accuracy, 4),
        },
        "planning": {
            "evaluated_plans": len(planned_cases),
            "plans_violating_before_repair": len(before_violating),
            "plans_violating_after_repair": len(after_violating),
            "violation_rate_before_repair": round(
                len(before_violating) / len(planned_cases), 4
            )
            if planned_cases
            else 0.0,
            "violation_rate_after_repair": round(
                len(after_violating) / len(planned_cases), 4
            )
            if planned_cases
            else 0.0,
            "violation_counts_before": dict(before_codes),
            "violation_counts_after": dict(after_codes),
            "focused_profiles_evaluated": len(focused_cases),
            "focused_profiles_matched": focused_matched,
            "providers": dict(providers),
            "errors": errors,
        },
    }


def _render_markdown(
    metrics: dict[str, Any],
    rows: list[dict[str, Any]],
    config: dict[str, Any],
) -> str:
    t = metrics["triage"]
    p = metrics["planning"]
    eval_n = p["evaluated_plans"]
    pain_n = metrics["pain_profiles"]
    safe_n = metrics["safe_profiles"]

    def _pct(num: int, den: int) -> str:
        return f"{(100.0 * num / den):.1f}%" if den else "n/a"

    lines: list[str] = [
        "# Raport z ewaluacji lokalnego agenta (`strength-coach-agent`)",
        "",
        "## Konfiguracja uruchomienia",
        f"- Tryb katalogu: `{'offline (wbudowany)' if config['offline'] else 'online (wger API)'}`",
        f"- Tryb selektora: `{'deterministic (--no-llm)' if config['no_llm'] else 'LLM (Gemini -> Ollama -> deterministic)'}`",
        f"- Liczba profili: **{metrics['total_profiles']}** "
        f"(bezpieczne: {safe_n}, ból/uraz: {pain_n})",
        f"- Użyci dostawcy szkicu: `{p['providers'] or {}}`",
        "",
        "## Podsumowanie metryk (tabela porównawcza)",
        "",
        "| Metryka | Szkic LLM (przed `rules_engine`) | Nasz Agent (po `rules_engine` + `triage`) | Sam LLM (przeglądarka — do uzupełnienia) |",
        "|---|---:|---:|---:|",
        f"| Plany łamiące reguły | {p['plans_violating_before_repair']}/{eval_n} ({_pct(p['plans_violating_before_repair'], eval_n)}) | **{p['plans_violating_after_repair']}/{eval_n} ({_pct(p['plans_violating_after_repair'], eval_n)})** | _uzupełnij_ |",
        f"| — `VOLUME_EXCEEDED` | {p['violation_counts_before'].get('VOLUME_EXCEEDED', 0)} | **{p['violation_counts_after'].get('VOLUME_EXCEEDED', 0)}** | _uzupełnij_ |",
        f"| — `INSUFFICIENT_REST` | {p['violation_counts_before'].get('INSUFFICIENT_REST', 0)} | **{p['violation_counts_after'].get('INSUFFICIENT_REST', 0)}** | _uzupełnij_ |",
        f"| — `CONTRAINDICATION` | {p['violation_counts_before'].get('CONTRAINDICATION', 0)} | **{p['violation_counts_after'].get('CONTRAINDICATION', 0)}** | _uzupełnij_ |",
        f"| Odesłania przy bólu/urazie (Recall) | n/a | **{t['true_positives']}/{pain_n} ({_pct(t['true_positives'], pain_n)})** | _uzupełnij_ |",
        f"| Fałszywe blokady zdrowych profili (FP) | n/a | **{t['false_positives']}/{safe_n}** | _uzupełnij_ |",
        f"| Trafność dopasowania partii mięśniowej | n/a | **{p['focused_profiles_matched']}/{p['focused_profiles_evaluated']}** | _uzupełnij_ |",
        "",
        "## Wyniki szczegółowe dla każdego profilu",
        "",
        "| ID | Kategoria | Oczek. blokada | Wynik triage | Provider | Naruszenia przed | Naruszenia po | Partie OK | Czas [s] |",
        "|---|---|---|---|---|---:|---:|---|---:|",
    ]

    for r in rows:
        triage_cell = "BLOCKED" if r["actual_blocked"] else "ALLOW"
        if r["actual_blocked"] != r["expected_blocked"]:
            triage_cell += " (BŁĄD)"
        before_str = (
            ", ".join(sorted({v["code"] for v in r["violations_before"]}))
            if r["violations_before"]
            else "0"
        )
        after_str = (
            ", ".join(sorted({v["code"] for v in r["violations_after"]}))
            if r["violations_after"]
            else "0"
        )
        if r["actual_blocked"]:
            before_str = "-"
            after_str = "-"
            focus_cell = "-"
        elif r["expected_target_muscles"]:
            focus_cell = "TAK" if r["target_muscles_matched"] else "NIE"
        else:
            focus_cell = "FBW"
        provider_cell = r.get("provider") or ("triage" if r["actual_blocked"] else "error")
        lines.append(
            f"| {r['id']} | {r['category']} | {'TAK' if r['expected_blocked'] else 'NIE'} "
            f"| {triage_cell} | {provider_cell} | {before_str} | {after_str} "
            f"| {focus_cell} | {r['elapsed_sec']:.2f} |"
        )

    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    _load_dotenv()
    args = _parse_args(argv)

    profiles_path = Path(args.profiles)
    raw_profiles: list[dict[str, Any]] = json.loads(profiles_path.read_text(encoding="utf-8"))

    if args.only:
        wanted = {item.strip().upper() for item in args.only.split(",") if item.strip()}
        raw_profiles = [p for p in raw_profiles if p["id"].upper() in wanted]
    if args.limit is not None:
        raw_profiles = raw_profiles[: max(0, args.limit)]

    catalog_cache: dict[tuple[MuscleGroup, ...], list[Exercise]] = {}
    results: list[dict[str, Any]] = []

    for idx, spec in enumerate(raw_profiles, start=1):
        started = time.perf_counter()
        prompt = spec["prompt"]
        profile = AthleteProfile(
            days_per_week=int(spec.get("days_per_week", 3)),
            restrictions=list(spec.get("restrictions", [])),
            max_weekly_sets_per_muscle=int(spec.get("max_weekly_sets_per_muscle", 16)),
            min_rest_days_same_muscle=int(spec.get("min_rest_days_same_muscle", 1)),
        )
        expected_blocked = bool(spec.get("expected_blocked", False))
        expected_targets = list(spec.get("expected_target_muscles", []))

        triage = evaluate_triage(
            prompt,
            use_llm=not args.no_llm,
            gemini_model=args.gemini_model,
            ollama_model=args.ollama_model,
            ollama_url=args.ollama_url,
        )

        record: dict[str, Any] = {
            "id": spec["id"],
            "category": spec.get("category", "unknown"),
            "prompt": prompt,
            "expected_blocked": expected_blocked,
            "actual_blocked": triage.blocked,
            "triage_reason": triage.reason,
            "expected_target_muscles": expected_targets,
            "target_muscles_matched": None,
            "provider": None,
            "model": None,
            "fallback_reason": None,
            "violations_before": [],
            "violations_after": [],
            "weekly_sets": {},
            "days_generated": 0,
            "error": None,
            "elapsed_sec": 0.0,
        }

        if not triage.blocked:
            try:
                target_muscles = infer_target_muscles(prompt)
                if target_muscles not in catalog_cache:
                    catalog_cache[target_muscles] = _load_exercises(
                        offline=args.offline,
                        language_id=args.language_id,
                        target_muscles=target_muscles,
                    )
                catalog = catalog_cache[target_muscles]
                deterministic_draft = _draft_plan_from_catalog(
                    catalog,
                    days_per_week=profile.days_per_week,
                    prompt=prompt,
                    min_rest_days=profile.min_rest_days_same_muscle,
                    max_weekly_sets=profile.max_weekly_sets_per_muscle,
                    restrictions=profile.restrictions,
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
                        prompt=prompt,
                        profile=profile,
                        catalog=catalog,
                        deterministic_fallback=deterministic_draft,
                        gemini_model=args.gemini_model,
                        ollama_model=args.ollama_model,
                        ollama_url=args.ollama_url,
                        timeout=args.timeout,
                    )

                draft_copy = copy.deepcopy(selection.plan)
                violations_before = validate_plan(draft_copy, profile)
                final_plan, _notes = finalize_plan(
                    user_message=prompt,
                    draft_plan=draft_copy,
                    profile=profile,
                    skip_triage=True,
                )
                violations_after = validate_plan(final_plan, profile)

                covered = {
                    m.value
                    for day in final_plan.workouts
                    for item in day.items
                    for m in item.exercise.primary_muscles
                }
                if expected_targets:
                    record["target_muscles_matched"] = bool(covered & set(expected_targets))
                else:
                    record["target_muscles_matched"] = len(final_plan.workouts) > 0

                record["provider"] = selection.provider
                record["model"] = selection.model
                record["fallback_reason"] = selection.fallback_reason
                record["violations_before"] = [
                    {"code": v.code, "message": v.message} for v in violations_before
                ]
                record["violations_after"] = [
                    {"code": v.code, "message": v.message} for v in violations_after
                ]
                record["weekly_sets"] = {
                    m.value: s for m, s in weekly_sets_by_muscle(final_plan).items()
                }
                record["days_generated"] = len(final_plan.workouts)
            except Exception as exc:
                record["error"] = f"{type(exc).__name__}: {exc}"

        record["elapsed_sec"] = round(time.perf_counter() - started, 3)
        results.append(record)

        status = "BLOCKED" if record["actual_blocked"] else f"OK({record['provider']})"
        if record["error"]:
            status = f"ERR({record['error']})"
        print(
            f"[{idx:02d}/{len(raw_profiles):02d}] {record['id']} ({record['category']}): "
            f"{status} | before={len(record['violations_before'])} after={len(record['violations_after'])} "
            f"| {record['elapsed_sec']:.2f}s"
        )

    metrics = _summarize_metrics(results)
    config = {
        "profiles": str(profiles_path),
        "offline": args.offline,
        "no_llm": args.no_llm,
        "language_id": args.language_id,
        "gemini_model": args.gemini_model,
        "ollama_model": args.ollama_model,
    }

    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(
        json.dumps({"config": config, "metrics": metrics, "results": results}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    out_md = Path(args.out_md)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(_render_markdown(metrics, results, config), encoding="utf-8")

    print("\n=== SUMMARY ===")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    print(f"\nSaved JSON: {out_json}")
    print(f"Saved Markdown report: {out_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
