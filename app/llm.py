"""
llm.py
------
Thin wrapper around whichever LLM provider is configured via environment
variables. The agent only ever asks the LLM for two things:

  1. Structured JSON (intent classification + slot extraction) - see
     agent.py's EXTRACTION_SYSTEM_PROMPT.
  2. Short natural-language phrasing of a clarifying question or a
     comparison answer, ALWAYS constrained to facts we pass in (grounding).

The LLM is never the source of truth for which assessments exist or what
their URLs are - that always comes from catalog.py. If no API key is
configured, or the call fails for any reason, the agent falls back to
deterministic templates (see agent.py) so the service keeps working
end-to-end (important given the 30s per-call timeout and the "must not
fall apart" requirement).

Supported providers (checked in this order):
  - ANTHROPIC_API_KEY  -> Claude (api.anthropic.com)
  - GROQ_API_KEY        -> Groq's free OpenAI-compatible endpoint (fast, good default)
  - OPENAI_API_KEY      -> OpenAI-compatible endpoint
"""
import json
import os
import re
from typing import Optional

import httpx

LLM_TIMEOUT_S = float(os.getenv("LLM_TIMEOUT_S", "12"))


def _extract_json(text: str) -> Optional[dict]:
    text = text.strip()
    text = re.sub(r"^```(json)?", "", text).strip()
    text = re.sub(r"```$", "", text).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, re.S)
        if match:
            try:
                return json.loads(match.group(0))
            except json.JSONDecodeError:
                return None
    return None


def _call_anthropic(system: str, user: str) -> Optional[str]:
    key = os.getenv("ANTHROPIC_API_KEY")
    if not key:
        return None
    model = os.getenv("ANTHROPIC_MODEL", "claude-haiku-4-5-20251001")
    try:
        resp = httpx.post(
            "https://api.anthropic.com/v1/messages",
            headers={
                "x-api-key": key,
                "anthropic-version": "2023-06-01",
                "content-type": "application/json",
            },
            json={
                "model": model,
                "max_tokens": 500,
                "system": system,
                "messages": [{"role": "user", "content": user}],
            },
            timeout=LLM_TIMEOUT_S,
        )
        resp.raise_for_status()
        data = resp.json()
        return "".join(b.get("text", "") for b in data.get("content", []))
    except Exception:
        return None


def _call_openai_compatible(base_url: str, key_env: str, model_env: str, default_model: str, system: str, user: str) -> Optional[str]:
    key = os.getenv(key_env)
    if not key:
        return None
    model = os.getenv(model_env, default_model)
    try:
        resp = httpx.post(
            f"{base_url}/chat/completions",
            headers={"Authorization": f"Bearer {key}", "content-type": "application/json"},
            json={
                "model": model,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                "temperature": 0.2,
                "max_tokens": 500,
            },
            timeout=LLM_TIMEOUT_S,
        )
        resp.raise_for_status()
        data = resp.json()
        return data["choices"][0]["message"]["content"]
    except Exception:
        return None


def call_llm_text(system: str, user: str) -> Optional[str]:
    """Returns raw text from whichever provider is configured, or None."""
    out = _call_anthropic(system, user)
    if out is not None:
        return out
    out = _call_openai_compatible(
        "https://api.groq.com/openai/v1", "GROQ_API_KEY", "GROQ_MODEL",
        "llama-3.3-70b-versatile", system, user,
    )
    if out is not None:
        return out
    out = _call_openai_compatible(
        "https://api.openai.com/v1", "OPENAI_API_KEY", "OPENAI_MODEL",
        "gpt-4o-mini", system, user,
    )
    return out


def call_llm_json(system: str, user: str) -> Optional[dict]:
    text = call_llm_text(system, user)
    if text is None:
        return None
    return _extract_json(text)


def llm_available() -> bool:
    return bool(os.getenv("ANTHROPIC_API_KEY") or os.getenv("GROQ_API_KEY") or os.getenv("OPENAI_API_KEY"))
