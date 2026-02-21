"""Lightweight LLM client abstraction with safe JSON extraction and retries.

This module provides a minimal wrapper around the OpenAI Python client (optional)
and implements robust JSON extraction from model outputs (code fences, inline
JSON or the first balanced JSON object). It is purposely small and provider-
agnostic so it can be extended later.
"""
from __future__ import annotations

import json
import os
import re
import time
import logging
from typing import Any, Dict, List, Optional, Sequence

try:
    from openai import OpenAI
except Exception:
    OpenAI = None

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass  # dotenv is optional

_LOG = logging.getLogger(__name__)


def _extract_json_from_text(text: str) -> Optional[str]:
    """Try to extract the most plausible JSON substring from a model response.

    Strategy:
    1. If there's a ```json ... ``` fence, extract its contents.
    2. If there's any ``` fenced block, extract first fenced content.
    3. Otherwise, find the first balanced JSON object starting at the first '{'.
    """
    if not text:
        return None

    # 1) fenced ```json ... ```
    m = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", text, flags=re.IGNORECASE)
    if m:
        return m.group(1).strip()

    # 2) any fenced content ``` ... ```
    m2 = re.search(r"```\s*([\s\S]*?)\s*```", text)
    if m2:
        return m2.group(1).strip()

    # 3) find the first balanced JSON object
    start = text.find("{")
    if start == -1:
        return None

    in_string = False
    escape = False
    depth = 0
    for idx in range(start, len(text)):
        ch = text[idx]
        if escape:
            escape = False
            continue
        if ch == "\\":
            escape = True
            continue
        if ch == '"':
            in_string = not in_string
            continue
        if in_string:
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start : idx + 1]
    return None


def _safe_json_loads(s: str) -> Optional[Dict[str, Any]]:
    """Attempt to parse JSON with a few simple cleanup strategies."""
    if s is None:
        return None
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        # Try to remove common markdown artifacts
        s2 = s.strip()
        # Remove leading/trailing backticks
        s2 = re.sub(r"^`+|`+$", "", s2).strip()
        # Remove trailing commas before object/array close: "...,}"
        s2 = re.sub(r",\s*([}\]])", r"\1", s2)
        try:
            return json.loads(s2)
        except Exception:
            _LOG.debug("JSON parse failed after cleanup", exc_info=True)
            return None


class LLMClient:
    """Simple LLM client abstraction (OpenAI provider currently).

    The class provides:
    - retries with exponential backoff
    - robust JSON extraction and parsing
    - configuration via parameters (model, temperature, max_tokens, timeout)
    """

    def __init__(
        self,
        provider: str = "openai",
        model: str | None = None,
        api_key_env: str = "OPENAI_API_KEY",
        temperature: float = 0.1,
        max_tokens: int = 500,
        retries: int = 2,
        timeout: int = 30,
    ) -> None:
        self.provider = provider
        self.model = model or os.getenv("OPENAI_MODEL")

        self.api_key_env = api_key_env
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.retries = max(0, int(retries))
        self.timeout = timeout
        self._client = self._load_openai_client() if provider == "openai" else None

    def _load_openai_client(self) -> Optional[Any]:
        """Return an OpenAI client instance if available and API key is present."""
        api_key = os.getenv(self.api_key_env)
        if not api_key or OpenAI is None:
            _LOG.debug("OpenAI client not available or API key missing")
            return None
        return OpenAI(api_key=api_key)

    def generate(self, system_prompt: str, user_prompt: str) -> Optional[Dict[str, Any]]:
        """Call the underlying LLM and return a parsed JSON dict or None.

        If the provider is unavailable or responses cannot be parsed as JSON,
        None is returned. The method will retry on exceptions.
        """
        if self.provider == "openai" and self._client is None:
            _LOG.debug("OpenAI provider selected but client is not initialized")
            return None

        messages: List[Dict[str, str]] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

        last_exc: Optional[Exception] = None
        for attempt in range(self.retries + 1):
            try:
                if self.provider == "openai":
                    # Prepare API parameters
                    api_params = {
                        "model": self.model,
                        "messages": messages,
                        "max_completion_tokens": int(self.max_tokens),
                    }
                    
                    # Only add temperature if not using models that restrict it (o1, gpt-5, etc.)
                    if not (self.model and (
                        "o1" in self.model.lower() or
                        "gpt-5" in self.model.lower() or
                        "gpt-4o-realtime" in self.model.lower()
                    )):
                        api_params["temperature"] = float(self.temperature)
                    
                    resp = self._client.chat.completions.create(**api_params)
                    # Response shape: choices[0].message.content
                    response_text = getattr(resp.choices[0].message, "content", "").strip()
                else:
                    _LOG.debug("Unsupported provider: %s", self.provider)
                    return None

                # Attempt to extract JSON
                json_blob = _extract_json_from_text(response_text)
                if json_blob is None:
                    # If no explicit block found, try to parse the whole text
                    json_blob = response_text

                parsed = _safe_json_loads(json_blob)
                if parsed is None:
                    _LOG.debug("Could not parse JSON from LLM response (attempt %d)", attempt + 1)
                    return None

                # Normalize simple fields if necessary
                if isinstance(parsed, dict):
                    parsed.setdefault("raw_text", response_text)
                return parsed

            except Exception as exc:  # pragma: no cover - network / provider errors
                last_exc = exc
                wait = min(2 ** attempt, 10)
                _LOG.warning("LLM call failed (attempt %d/%d): %s. Retrying in %ds", attempt + 1, self.retries + 1, exc, wait)
                time.sleep(wait)

        _LOG.error("LLM call failed after retries: %s", last_exc)
        return None