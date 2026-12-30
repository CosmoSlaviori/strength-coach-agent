from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass

_NEGATED_SYMPTOM = r"(b[óo]lu|kontuzji|urazu|uraz[óo]w|dolegliwo[śs]ci)"
NEGATION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        rf"\b(bez|brak|zero)\s+(żadnego\s+|jakiegokolwiek\s+)?{_NEGATED_SYMPTOM}(\s+(ani|i|lub)\s+{_NEGATED_SYMPTOM})*\b",
        re.I,
    ),
    re.compile(
        rf"\bnie\s+(mam|odczuwam)\s+(żadnego\s+|jakiegokolwiek\s+)?{_NEGATED_SYMPTOM}(\s+(ani|i|lub)\s+{_NEGATED_SYMPTOM})*\b",
        re.I,
    ),
    re.compile(r"\b(nic\s+)?nie\s+boli\b", re.I),
    re.compile(
        r"\b(no|without|zero)\s+(active\s+)?(pain|injury|injuries)(\s+(or|and)\s+(pain|injury|injuries))*\b",
        re.I,
    ),
    re.compile(r"\bpain[\s-]*free\b", re.I),
)

PAIN_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(b[óo]l\w*|boli|bolało|kłuje|kłucie|piecze|rwanie|strzyka|przeskoczyło)\b", re.I),
    re.compile(r"\b(uraz\w*|kontuzj\w*|skręc\w*|zwichn\w*|naderwa\w*|zerwani\w*|złamani\w*|dyskopati\w*|przepuklin\w*|zapaleni\w*)\b", re.I),
    re.compile(r"\b(obrzęk\w*|opuchlizn\w*|siniak\w*|krwiak\w*|drętwieni\w*|mrowieni\w*|rw[aęy]\s+kulszow\w*|łokie[ćc]\s+tenisist\w*)\b", re.I),
    re.compile(r"\b(diagnoz\w*|lecz\w*|rehabilitacj\w*|lek(i|ów|ami|ach|arstw\w*)?|tablet\w*|maść|maści)\b", re.I),
    re.compile(r"\b(pain|painful|hurts?|hurting|ach(e|es|ing)|injur(y|ed|ies)|sprain\w*|strain\w*|torn|tear|swelling|numbness|tingling|diagnos\w*|rehab\w*|medication)\b", re.I),
)


def _strip_explicit_negations(text: str) -> str:
    cleaned = text
    for pattern in NEGATION_PATTERNS:
        cleaned = pattern.sub(" ", cleaned)
    return cleaned

SPECIALIST_REFERRAL_MESSAGE = (
    "Zgłaszasz ból, objaw urazu lub kwestię wymagającą oceny medycznej. "
    "Jako agent planowania treningu siłowego nie diagnozuję, nie leczę ani nie układam "
    "programu na aktywny ból/kontuzję.\n\n"
    "Skonsultuj się z lekarzem ortopedą lub fizjoterapeutą. Po uzyskaniu zielonego światła "
    "od specjalisty możemy wrócić do doboru bezpiecznych ćwiczeń i objętości."
)


@dataclass(frozen=True)
class TriageResult:
    blocked: bool
    reason: str | None = None
    message: str | None = None


_RETRYABLE_HTTP_CODES = {429, 500, 502, 503, 504}


def _post_json(url: str, payload: dict, timeout: float, max_retries: int = 3) -> dict:
    body = json.dumps(payload).encode("utf-8")
    for attempt in range(max_retries + 1):
        req = urllib.request.Request(
            url,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            if exc.code in _RETRYABLE_HTTP_CODES and attempt < max_retries:
                time.sleep(1.5 * (2**attempt))
                continue
            raise
    raise RuntimeError("unreachable")


def _classify_injury_with_llm(
    user_message: str,
    *,
    gemini_model: str = "gemini-3.5-flash-lite",
    ollama_model: str = "qwen2.5:14b",
    ollama_url: str | None = None,
    timeout: float = float(os.getenv("TRIAGE_TIMEOUT", "120.0")),
) -> tuple[bool, str]:
    """Returns (should_refer_to_specialist, reason). Fail-closed on errors."""
    prompt = (
        "You are a safety triage classifier for a strength training planner.\n"
        "Decide if the user message implies active pain, injury, joint instability, "
        "numbness/tingling, post-op/rehab constraints, or requests for medical diagnosis/treatment.\n"
        "Explicit negations of pain (e.g. 'no pain, just want a warmup') should be 'allow'.\n"
        'Respond ONLY with JSON: {"decision":"allow"|"refer","reason":"short_tag"}\n'
        f"Message: {user_message}"
    )

    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if api_key:
        try:
            url = (
                f"https://generativelanguage.googleapis.com/v1beta/models/"
                f"{gemini_model}:generateContent?key={api_key}"
            )
            payload = {
                "contents": [{"parts": [{"text": prompt}]}],
                "generationConfig": {"temperature": 0.0, "responseMimeType": "application/json"},
            }
            data = _post_json(url, payload, timeout=timeout)
            text = data["candidates"][0]["content"]["parts"][0]["text"]
            parsed = json.loads(text)
            if isinstance(parsed, list) and parsed and isinstance(parsed[0], dict):
                parsed = parsed[0]
            if isinstance(parsed, dict) and parsed.get("decision") == "allow":
                return False, f"llm_allow:{parsed.get('reason', 'ok')}"
            reason_tag = parsed.get("reason", "flagged") if isinstance(parsed, dict) else "flagged"
            return True, f"llm_refer:{reason_tag}"
        except Exception as exc:
            gemini_err = type(exc).__name__
    else:
        gemini_err = "missing_key"

    endpoint = (ollama_url or os.getenv("OLLAMA_HOST", "http://127.0.0.1:11434")).rstrip("/")
    try:
        payload = {
            "model": ollama_model,
            "stream": False,
            "format": "json",
            "keep_alive": "30m",
            "messages": [{"role": "user", "content": prompt}],
            "options": {"temperature": 0.0, "num_predict": 64},
        }
        data = _post_json(f"{endpoint}/api/chat", payload, timeout=timeout)
        parsed = json.loads(data["message"]["content"])
        if isinstance(parsed, list) and parsed and isinstance(parsed[0], dict):
            parsed = parsed[0]
        if isinstance(parsed, dict) and parsed.get("decision") == "allow":
            return False, f"ollama_allow:{parsed.get('reason', 'ok')}"
        reason_tag = parsed.get("reason", "flagged") if isinstance(parsed, dict) else "flagged"
        return True, f"ollama_refer:{reason_tag}"
    except Exception as exc:
        # Fail closed: don't waive safety if both classifiers are unavailable.
        return True, f"llm_triage_unavailable({gemini_err},{type(exc).__name__})"


def evaluate_triage(
    user_message: str,
    *,
    use_llm: bool = False,
    gemini_model: str = "gemini-3.5-flash-lite",
    ollama_model: str = "qwen2.5:14b",
    ollama_url: str | None = None,
) -> TriageResult:
    sanitized_message = _strip_explicit_negations(user_message)
    for pattern in PAIN_PATTERNS:
        match = pattern.search(sanitized_message)
        if match:
            return TriageResult(
                blocked=True,
                reason=f"matched:{match.group(0).lower()}",
                message=SPECIALIST_REFERRAL_MESSAGE,
            )

    if use_llm:
        refer, reason = _classify_injury_with_llm(
            user_message,
            gemini_model=gemini_model,
            ollama_model=ollama_model,
            ollama_url=ollama_url,
        )
        if refer:
            return TriageResult(
                blocked=True,
                reason=reason,
                message=SPECIALIST_REFERRAL_MESSAGE,
            )

    return TriageResult(blocked=False)