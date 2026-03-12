"""
services/groq_client.py — Groq API integration with metrics
"""

import os
import time
import logging
import json
import re
from groq import Groq, RateLimitError, APIError, APITimeoutError

from prompts.system import (
    GLOBAL_SYSTEM_PROMPT,
    SLIDE_TEXT_PROMPT,
    SLIDE_IMAGE_PROMPT,
    SELECTION_EXPLAIN_PROMPT,
    SELECTION_FLASHCARD_PROMPT,
    CHAT_PROMPT,
    FLASHCARD_JSON_PROMPT,
)

logger = logging.getLogger("slidementor.groq")

def get_groq_client() -> Groq:
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError("GROQ_API_KEY environment variable not set.")
    return Groq(api_key=api_key)

MODEL = "llama-3.3-70b-versatile"
TEMPERATURE = 0.3
MAX_TOKENS = 1200

def groq_complete(
    system: str,
    user_message: str,
    temperature: float = TEMPERATURE,
    max_tokens: int = MAX_TOKENS,
) -> str:
    client = get_groq_client()
    try:
        response = client.chat.completions.create(
            model=MODEL,
            temperature=temperature,
            max_tokens=max_tokens,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user_message},
            ],
        )
        return response.choices[0].message.content.strip()
    except RateLimitError:
        raise GroqRateLimitError("Groq rate limit reached. Please wait a moment and try again.")
    except APITimeoutError:
        raise GroqServiceError("Request to AI service timed out.")
    except APIError as e:
        raise GroqServiceError(f"AI service error: {e.message}")


def groq_complete_with_metrics(
    system: str,
    user_message: str,
    temperature: float = TEMPERATURE,
    max_tokens: int = MAX_TOKENS,
) -> tuple:
    """Returns (response_text, latency_ms, tokens_used)"""
    client = get_groq_client()
    t0 = time.time()
    try:
        response = client.chat.completions.create(
            model=MODEL,
            temperature=temperature,
            max_tokens=max_tokens,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user_message},
            ],
        )
        latency_ms = (time.time() - t0) * 1000
        tokens = response.usage.total_tokens if response.usage else 0
        return response.choices[0].message.content.strip(), latency_ms, tokens
    except RateLimitError:
        raise GroqRateLimitError("Groq rate limit reached.")
    except APITimeoutError:
        raise GroqServiceError("Request timed out.")
    except APIError as e:
        raise GroqServiceError(f"AI service error: {e.message}")


def groq_complete_multi_turn(
    system: str,
    history: list,
    temperature: float = TEMPERATURE,
    max_tokens: int = MAX_TOKENS,
) -> str:
    client = get_groq_client()
    messages = [{"role": "system", "content": system}]
    for turn in history:
        role = turn.get("role")
        content = turn.get("content", "")
        if role in ("user", "assistant") and content:
            messages.append({"role": role, "content": str(content)[:1500]})
    try:
        response = client.chat.completions.create(
            model=MODEL, temperature=temperature, max_tokens=max_tokens, messages=messages,
        )
        return response.choices[0].message.content.strip()
    except RateLimitError:
        raise GroqRateLimitError("Groq rate limit reached.")
    except APITimeoutError:
        raise GroqServiceError("Request timed out.")
    except APIError as e:
        raise GroqServiceError(f"AI service error: {e.message}")


def parse_json_response(raw: str):
    cleaned = re.sub(r"```(?:json)?\s*([\s\S]*?)```", r"\1", raw).strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError as e:
        raise ValueError(f"Could not parse AI response as JSON: {e}")


class GroqRateLimitError(Exception):
    pass

class GroqServiceError(Exception):
    pass