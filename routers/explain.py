"""
routers/explain.py
==================
POST /explain-slide     → Explain a slide (text or image mode)
POST /explain-selection → Explain or flashcard a highlighted selection
"""

import json
import re
import base64
import hashlib
import logging
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field, field_validator

from services.groq_client import (
    groq_complete,
    parse_json_response,
    GroqRateLimitError,
    GroqServiceError,
)
from prompts.system import (
    GLOBAL_SYSTEM_PROMPT,
    SLIDE_TEXT_PROMPT,
    SLIDE_IMAGE_PROMPT,
    SELECTION_EXPLAIN_PROMPT,
    SELECTION_FLASHCARD_PROMPT,
    FLASHCARD_JSON_PROMPT,
)
from middleware.sanitizer import sanitize_input

logger = logging.getLogger("slidementor.explain")
router = APIRouter()

# ─── Cache ────────────────────────────────────────────────────────────────────

_slide_cache: dict = {}
CACHE_MAX = 50

def _cache_key(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:16]

def _cache_get(key: str):
    return _slide_cache.get(key)

def _cache_set(key: str, value: dict):
    if len(_slide_cache) >= CACHE_MAX:
        oldest = next(iter(_slide_cache))
        del _slide_cache[oldest]
    _slide_cache[key] = value

# ─── Models ───────────────────────────────────────────────────────────────────

class SlideMetadata(BaseModel):
    title: str = "Untitled"
    slideIndex: int = 0
    totalSlides: int = 1

class ExplainSlideRequest(BaseModel):
    mode: str = Field(..., pattern="^(text|image|flashcard)$")
    text: str | None = Field(default=None, max_length=4000)
    screenshot: str | None = None
    context: str | None = Field(default=None, max_length=4000)
    metadata: SlideMetadata = SlideMetadata()

    @field_validator("text", "context", mode="before")
    @classmethod
    def sanitize_fields(cls, v):
        if v is None:
            return v
        return sanitize_input(v)

class ExplainSelectionRequest(BaseModel):
    selectedText: str = Field(..., min_length=5, max_length=600)
    slideContext: str = Field(default="", max_length=2000)
    mode: str = Field(..., pattern="^(explain|flashcard)$")

    @field_validator("selectedText", "slideContext", mode="before")
    @classmethod
    def sanitize_fields(cls, v):
        if isinstance(v, str):
            return sanitize_input(v)
        return v

# ─── /explain-slide ───────────────────────────────────────────────────────────

@router.post("/explain-slide")
async def explain_slide(req: ExplainSlideRequest):
    try:
        if req.mode == "flashcard":
            return await _handle_flashcard(req.context or "")
        if req.mode == "text":
            return await _handle_text_slide(req.text or "", req.metadata)
        if req.mode == "image":
            return await _handle_image_slide(req.screenshot, req.metadata)
    except GroqRateLimitError as e:
        raise HTTPException(status_code=429, detail=str(e))
    except GroqServiceError as e:
        raise HTTPException(status_code=502, detail=str(e))
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"explain-slide error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail="Explanation failed. Please retry.")


async def _handle_text_slide(text: str, metadata: SlideMetadata) -> dict:
    if not text.strip():
        raise HTTPException(status_code=422, detail="No slide text provided.")

    truncated = text[:3500]
    cache_key = _cache_key(truncated)
    cached = _cache_get(cache_key)
    if cached:
        return cached

    user_message = SLIDE_TEXT_PROMPT.format(
        slide_title=metadata.title,
        slide_index=metadata.slideIndex + 1,
        total_slides=metadata.totalSlides,
        slide_text=truncated,
    )

    raw = groq_complete(
        system=GLOBAL_SYSTEM_PROMPT,
        user_message=user_message,
        max_tokens=1200,
    )

    result = _parse_explanation_response(raw)
    _cache_set(cache_key, result)
    return result


async def _handle_image_slide(screenshot_data_url: str | None, metadata: SlideMetadata) -> dict:
    if not screenshot_data_url:
        raise HTTPException(status_code=422, detail="Screenshot required but none provided.")

    user_message = SLIDE_IMAGE_PROMPT.format(
        slide_title=metadata.title,
        slide_index=metadata.slideIndex + 1,
        total_slides=metadata.totalSlides,
    )

    raw = groq_complete(
        system=GLOBAL_SYSTEM_PROMPT,
        user_message=user_message,
        max_tokens=900,
    )

    return _parse_explanation_response(raw)


async def _handle_flashcard(context: str) -> dict:
    if not context.strip():
        raise HTTPException(status_code=422, detail="No context provided for flashcards. Explain a slide first.")

    user_message = FLASHCARD_JSON_PROMPT.format(
        context=sanitize_input(context)[:3000]
    )

    try:
        raw = groq_complete(
            system=GLOBAL_SYSTEM_PROMPT,
            user_message=user_message,
            temperature=0.4,
            max_tokens=1200,
        )

        flashcards = None

        # Strategy 1: direct JSON parse
        try:
            flashcards = json.loads(raw)
        except Exception:
            pass

        # Strategy 2: extract JSON array with regex
        if flashcards is None:
            try:
                match = re.search(r'\[\s*\{.*?\}\s*\]', raw, re.DOTALL)
                if match:
                    flashcards = json.loads(match.group())
            except Exception:
                pass

        # Strategy 3: strip markdown fences
        if flashcards is None:
            try:
                cleaned = re.sub(r'```(?:json)?\s*', '', raw).replace('```', '').strip()
                flashcards = json.loads(cleaned)
            except Exception:
                pass

        # Strategy 4: manual Q&A line parsing
        if flashcards is None:
            flashcards = []
            q, a = None, None
            for line in raw.split('\n'):
                line = line.strip()
                if '"question"' in line.lower() or line.lower().startswith('question'):
                    q = re.sub(r'^[^:]+:\s*', '', line).strip('",').strip()
                elif '"answer"' in line.lower() or line.lower().startswith('answer'):
                    a = re.sub(r'^[^:]+:\s*', '', line).strip('",').strip()
                if q and a:
                    flashcards.append({"question": q, "answer": a})
                    q, a = None, None

        if not flashcards:
            raise HTTPException(status_code=422, detail="Could not parse flashcards from AI response.")

        # Normalize cards
        normalized = []
        for card in flashcards:
            if isinstance(card, dict):
                q = str(card.get("question") or card.get("q") or card.get("front") or "").strip()
                a = str(card.get("answer") or card.get("a") or card.get("back") or "").strip()
                if q and a:
                    normalized.append({"question": q, "answer": a})

        if not normalized:
            raise HTTPException(status_code=422, detail="Flashcards had wrong format.")

        return {"flashcards": normalized}

    except HTTPException:
        raise
    except GroqRateLimitError as e:
        raise HTTPException(status_code=429, detail=str(e))
    except GroqServiceError as e:
        raise HTTPException(status_code=502, detail=str(e))


# ─── /explain-selection ───────────────────────────────────────────────────────

@router.post("/explain-selection")
async def explain_selection(req: ExplainSelectionRequest):
    try:
        if req.mode == "explain":
            user_message = SELECTION_EXPLAIN_PROMPT.format(
                selected_text=req.selectedText,
                slide_context=req.slideContext[:1000],
            )
            raw = groq_complete(
                system=GLOBAL_SYSTEM_PROMPT,
                user_message=user_message,
                max_tokens=900,
            )
            return _parse_explanation_response(raw)

        if req.mode == "flashcard":
            user_message = SELECTION_FLASHCARD_PROMPT.format(
                selected_text=req.selectedText,
            )
            raw = groq_complete(
                system=GLOBAL_SYSTEM_PROMPT,
                user_message=user_message,
                temperature=0.4,
                max_tokens=800,
            )
            try:
                cards = parse_json_response(raw)
                if isinstance(cards, list):
                    return {"flashcards": cards}
            except Exception:
                pass
            return {"flashcards": []}

    except GroqRateLimitError as e:
        raise HTTPException(status_code=429, detail=str(e))
    except GroqServiceError as e:
        raise HTTPException(status_code=502, detail=str(e))
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"explain-selection error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail="Selection explanation failed.")


# ─── Response Parser ──────────────────────────────────────────────────────────

def _parse_explanation_response(raw: str) -> dict:
    result = {
        "summary": "",
        "keyPoints": [],
        "terms": [],
        "deepDive": "",
        "explanation": raw,
    }

    lines = raw.split("\n")
    section = None
    summary_lines = []
    deep_dive_lines = []

    for line in lines:
        line = line.strip()
        if not line:
            continue

        upper = line.upper()
        if upper.startswith("SUMMARY:"):
            section = "summary"
            rest = line[8:].strip()
            if rest:
                summary_lines.append(rest)
        elif upper.startswith("KEY_POINTS:") or upper == "KEY POINTS:":
            section = "key_points"
        elif upper.startswith("TERMS:"):
            section = "terms"
        elif upper.startswith("DEEP_DIVE:") or upper.startswith("DEEP DIVE:"):
            section = "deep_dive"
            rest = re.sub(r'^DEEP[_ ]DIVE:\s*', '', line, flags=re.IGNORECASE).strip()
            if rest:
                deep_dive_lines.append(rest)
        elif section == "summary":
            summary_lines.append(line)
        elif section == "key_points" and line.startswith("-"):
            point = line[1:].strip()
            if point:
                result["keyPoints"].append(point)
        elif section == "terms" and line.startswith("-"):
            if ":" in line:
                term, _, defn = line[1:].partition(":")
                result["terms"].append({
                    "term": term.strip(),
                    "definition": defn.strip(),
                })
        elif section == "deep_dive":
            deep_dive_lines.append(line)

    result["summary"] = " ".join(summary_lines).strip()
    result["deepDive"] = " ".join(deep_dive_lines).strip()

    if not result["summary"]:
        sentences = raw.split(". ")
        result["summary"] = ". ".join(sentences[:2]).strip()

    return result