from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from dataclasses import dataclass

PAIN_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(b[óo]l|boli|bolało|kłuje|kłucie|piecze|rwanie)\b", re.I),
    re.compile(r"\b(uraz|kontuzj\w*|skręc\w*|zwichn\w*|naderwa\w*|zerwani\w*|złamani\w*)\b", re.I),
    re.compile(r"\b(obrzęk|opuchlizn\w*|siniak|krwiak|drętwieni\w*|mrowieni\w*)\b", re.I),
    re.compile(r"\b(diagnoz\w*|lecz\w*|rehabilitacj\w*|lek\w*|tablet\w*|maść)\b", re.I),
)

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


def _post_json(url: str, payload: dict, timeout: float) -> dict:
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _classify_injury_with_llm(
    user_message: str,
    *,
    gemini_model: str = "gemini-2.5-flash",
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
            if parsed.get("decision") == "allow":
                return False, f"llm_allow:{parsed.get('reason', 'ok')}"
            return True, f"llm_refer:{parsed.get('reason', 'flagged')}"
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
        if parsed.get("decision") == "allow":
            return False, f"ollama_allow:{parsed.get('reason', 'ok')}"
        return True, f"ollama_refer:{parsed.get('reason', 'flagged')}"
    except Exception as exc:
        # Fail closed: don't waive safety if both classifiers are unavailable.
        return True, f"llm_triage_unavailable({gemini_err},{type(exc).__name__})"


def evaluate_triage(
    user_message: str,
    *,
    use_llm: bool = False,
    gemini_model: str = "gemini-2.5-flash",
    ollama_model: str = "qwen2.5:14b",
    ollama_url: str | None = None,
) -> TriageResult:
    for pattern in PAIN_PATTERNS:
        match = pattern.search(user_message)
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