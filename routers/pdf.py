"""
routers/pdf.py
==============
PDF extraction, URL fetching, and deep explanation with:
- RAG (chunk retrieval for context)
- Response caching (SHA-256 LRU)
- Metrics tracking (latency, tokens, cache hit rate)
- Ollama vision for image slides
"""

import logging
import time
import fitz
import httpx
from pathlib import Path
from urllib.parse import unquote, urlparse
from fastapi import APIRouter, UploadFile, File, HTTPException
from pydantic import BaseModel

from services.groq_client import (
    groq_complete_with_metrics, groq_complete,
    GroqRateLimitError, GroqServiceError
)
from services.ollama_client import describe_slide_image, check_ollama_available
from services.rag import (
    index_pdf, retrieve_context, response_cache,
    metrics, RequestMetrics, get_chunk_stats, chunk_pdf_pages
)
from prompts.system import GLOBAL_SYSTEM_PROMPT, SLIDE_TEXT_PROMPT
from middleware.sanitizer import sanitize_input

logger = logging.getLogger("slidementor.pdf")
router = APIRouter()


def extract_pages_from_doc(doc) -> list:
    pages = []
    for i, page in enumerate(doc):

        # ── Text extraction (rich mode for math symbol detection) ──
        raw_dict = page.get_text("rawdict", flags=fitz.TEXT_PRESERVE_WHITESPACE)
        text_parts = []
        has_math = False

        for block in raw_dict.get("blocks", []):
            if block.get("type") != 0:
                continue
            for line in block.get("lines", []):
                line_text = ""
                for span in line.get("spans", []):
                    t = span.get("text", "").strip()
                    if not t:
                        continue
                    font = span.get("font", "").lower()
                    if any(c in t for c in ["α","β","γ","δ","ε","θ","λ","μ","π","σ","φ","ω",
                                             "∑","∏","∫","∂","∇","√","∞","≈","≠","≤","≥",
                                             "→","←","↔","⊕","⊗","∈","∉","∀","∃"]):
                        has_math = True
                        t = f"[MATH: {t}]"
                    elif any(x in font for x in ["math", "symbol", "cmr", "cmmi", "cmsym"]):
                        has_math = True
                        t = f"[MATH: {t}]"
                    line_text += t + " "
                if line_text.strip():
                    text_parts.append(line_text.strip())

        rich_text = " ".join(text_parts)
        plain_text = page.get_text("text").strip()
        all_text = rich_text if len(rich_text) >= len(plain_text) else plain_text

        # ── Raster images (JPEGs, PNGs embedded in PDF) ──
        raster_images = page.get_images(full=False)
        has_raster = len(raster_images) > 0

        # ── Vector drawings analysis ──
        drawings = page.get_drawings()
        # Filter out tiny decorative elements (borders, underlines, bullets)
        significant_drawings = [
            d for d in drawings
            if d.get("rect") is not None
            and d["rect"].width > 30
            and d["rect"].height > 30
        ]
        has_vector_diagram = len(significant_drawings) > 8
        # Pure vector math: lots of paths, almost no extractable text
        has_vector_math = len(significant_drawings) > 15 and len(plain_text) < 40

        # ── Classify slide type ──
        text_len = len(all_text.strip())
        has_meaningful_text = text_len > 40

        # Case 1: text only           → has_meaningful_text=T, has_raster=F, has_vector_diagram=F
        # Case 2: text + raster image → has_meaningful_text=T, has_raster=T
        # Case 3: text + diagram      → has_meaningful_text=T, has_vector_diagram=T
        # Case 4: text + math         → has_meaningful_text=T, has_math=T
        # Case 5: image only          → has_meaningful_text=F, has_raster=T
        # Case 6: diagram only        → has_meaningful_text=F, has_vector_diagram=T

        has_visual = has_raster or has_vector_diagram

        # ── Build context hints for LLM ──
        hints = []
        if has_math:
            hints.append("[NOTE: This slide contains mathematical formulas. Explain every symbol, the intuition, and give a concrete example.]")
        if has_vector_math:
            hints.append("[NOTE: Equations appear to be rendered as vector graphics and may not be fully captured as text. Describe what equations likely appear based on context.]")
        if has_raster and has_meaningful_text:
            hints.append("[NOTE: This slide contains both text and embedded images/figures. Explain the text content AND describe what the visual figure is likely showing based on context.]")
        if has_raster and not has_meaningful_text:
            hints.append("[NOTE: This is a visual-only slide with an embedded image/figure. Describe what the diagram, chart, or figure is showing based on any labels or the slide title.]")
        if has_vector_diagram and has_meaningful_text:
            hints.append(f"[NOTE: This slide contains a diagram or architecture figure ({len(significant_drawings)} vector elements). Explain the text AND describe the diagram flow, components, and what it illustrates.]")
        if has_vector_diagram and not has_meaningful_text:
            hints.append(f"[NOTE: This slide is primarily a diagram ({len(significant_drawings)} vector elements, minimal text). Describe the architecture, flow, or concept the diagram illustrates based on its labels and title.]")

        hint_text = "\n".join(hints)
        full_text = (all_text + ("\n\n" + hint_text if hint_text else "")).strip()

        pages.append({
            "page": i + 1,
            "text": sanitize_input(full_text)[:3500],
            "has_text": has_meaningful_text,
            "has_images": has_visual,          # true for raster OR vector diagram
            "image_count": len(raster_images),
            "has_math": has_math or has_vector_math,
            "has_vector_diagram": has_vector_diagram,
            "slide_type": (
                "math" if (has_math or has_vector_math) and not has_visual else
                "image_only" if not has_meaningful_text and has_visual else
                "mixed" if has_meaningful_text and has_visual else
                "text"
            ),
        })
    return pages


# ─── Upload ───────────────────────────────────────────────────────────────────

@router.post("/extract-pdf")
async def extract_pdf(file: UploadFile = File(...)):
    content = await file.read()
    if len(content) > 50 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="PDF too large. Max 50MB.")
    try:
        doc = fitz.open(stream=content, filetype="pdf")
        pages = extract_pages_from_doc(doc)
        doc.close()
        # Build RAG index
        index_pdf(pages)
        stats = get_chunk_stats()
        return {"total_pages": len(pages), "pages": pages, "source": "upload", "chunks": stats["total_chunks"]}
    except Exception as e:
        logger.error(f"extract-pdf error: {e}")
        raise HTTPException(status_code=500, detail="Failed to extract PDF.")


# ─── Fetch from URL ───────────────────────────────────────────────────────────

class FetchPdfRequest(BaseModel):
    url: str
    cookies: dict = {}

@router.post("/fetch-pdf-url")
async def fetch_pdf_url(req: FetchPdfRequest):
    url = req.url.strip()
    try:
        if url.startswith("file://"):
            parsed = urlparse(url)
            file_path = unquote(parsed.path)
            path = Path(file_path)
            if not path.exists():
                raise HTTPException(status_code=404, detail=f"File not found: {file_path}")
            if path.suffix.lower() != ".pdf":
                raise HTTPException(status_code=422, detail="Only PDF files supported.")
            content = path.read_bytes()
            filename = path.name

        elif url.startswith("http://") or url.startswith("https://"):
            headers = {
                "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 Chrome/120.0.0.0 Safari/537.36",
                "Referer": url,
            }
            async with httpx.AsyncClient(
                timeout=30.0, cookies=req.cookies, headers=headers, follow_redirects=True,
            ) as client:
                res = await client.get(url)
                if res.status_code in (401, 403):
                    raise HTTPException(status_code=401, detail="Authentication required — make sure you are logged in.")
                res.raise_for_status()
                content = res.content
            filename = url.split("/")[-1].split("?")[0] or "slide.pdf"
            if not filename.endswith(".pdf"):
                filename = "slide.pdf"
        else:
            raise HTTPException(status_code=422, detail="URL must start with file://, http://, or https://")

        if len(content) > 50 * 1024 * 1024:
            raise HTTPException(status_code=413, detail="PDF too large. Max 50MB.")
        if not content.startswith(b"%PDF"):
            raise HTTPException(status_code=422, detail="URL did not return a valid PDF.")

        doc = fitz.open(stream=content, filetype="pdf")
        pages = extract_pages_from_doc(doc)
        doc.close()

        # Build RAG index
        index_pdf(pages)
        stats = get_chunk_stats()

        return {
            "total_pages": len(pages), "pages": pages,
            "filename": filename, "source": "url",
            "chunks": stats["total_chunks"]
        }

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"fetch-pdf-url error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ─── Explain Page with RAG + Cache + Metrics ──────────────────────────────────

class ExplainPageRequest(BaseModel):
    text: str = ""
    page_number: int = 1
    total_pages: int = 1
    title: str = "Slide"
    has_images: bool = False
    image_count: int = 0
    has_vector_diagram: bool = False
    slide_type: str = "text"   # text | mixed | image_only | math
    prev_page_text: str = ""
    next_page_text: str = ""
    screenshot_b64: str = ""

@router.post("/explain-pdf-page")
async def explain_pdf_page(req: ExplainPageRequest):
    t_start = time.time()
    slide_text = sanitize_input(req.text)[:3500]

    # ── Cache check ──
    cached = response_cache.get(slide_text, "explain", req.page_number)
    if cached:
        latency_ms = (time.time() - t_start) * 1000
        metrics.record(RequestMetrics(
            endpoint="explain-pdf-page", latency_ms=latency_ms,
            tokens_used=0, cache_hit=True, page_number=req.page_number
        ))
        cached.pop("_cache_hit", None)
        cached["_meta"] = {"cache_hit": True, "latency_ms": round(latency_ms, 1)}
        return cached

    # ── Ollama vision for image/diagram slides ──
    visual_desc = ""
    needs_vision = req.has_images or req.has_vector_diagram or req.slide_type in ("mixed", "image_only")
    if needs_vision and req.screenshot_b64:
        ollama_ok = await check_ollama_available()
        if ollama_ok and needs_vision:
            try:
                context = f"{req.prev_page_text[:300]} {req.next_page_text[:300]}".strip()
                visual_desc = await describe_slide_image(req.screenshot_b64, context)
                logger.info(f"Page {req.page_number}: Ollama vision used")
            except Exception as e:
                logger.warning(f"Ollama fallback: {e}")

    # ── RAG context retrieval ──
    rag_query = f"{req.title} {slide_text[:200]}"
    rag_context = retrieve_context(rag_query, top_k=3, page_hint=req.page_number)

    # ── Build explanation text ──
    explanation_text = slide_text
    if visual_desc:
        explanation_text += f"\n\n[Visual elements on this slide]: {visual_desc}"
    if len(slide_text) < 50 and (req.prev_page_text or req.next_page_text):
        explanation_text += f"\n\nAdjacent slides: Previous: {req.prev_page_text[:400]} | Next: {req.next_page_text[:400]}"
    if rag_context and rag_context not in explanation_text:
        explanation_text += f"\n\nRelated context from this PDF:\n{rag_context}"

    if not explanation_text.strip():
        explanation_text = f"Slide {req.page_number} of {req.total_pages} — appears to be a visual/diagram slide."

    user_message = SLIDE_TEXT_PROMPT.format(
        slide_title=sanitize_input(req.title),
        slide_index=req.page_number,
        total_slides=req.total_pages,
        slide_text=explanation_text[:4500],
    )

    try:
        raw, latency_ms, tokens = groq_complete_with_metrics(
            system=GLOBAL_SYSTEM_PROMPT,
            user_message=user_message,
            max_tokens=1200,
        )

        # Parse structured response
        result = parse_explanation_response(raw)
        result["page"] = req.page_number
        result["_meta"] = {
            "cache_hit": False,
            "latency_ms": round(latency_ms, 1),
            "tokens": tokens,
            "rag_chunks_used": len(rag_context.split("\n\n")) if rag_context else 0,
            "vision_used": bool(visual_desc),
        }

        # Cache it
        response_cache.set(slide_text, "explain", req.page_number, result)

        # Record metrics
        metrics.record(RequestMetrics(
            endpoint="explain-pdf-page", latency_ms=latency_ms,
            tokens_used=tokens, cache_hit=False, page_number=req.page_number,
            chunk_count=get_chunk_stats()["total_chunks"],
            retrieved_chunks=result["_meta"]["rag_chunks_used"],
        ))

        return result

    except GroqRateLimitError as e:
        raise HTTPException(status_code=429, detail=str(e))
    except GroqServiceError as e:
        raise HTTPException(status_code=502, detail=str(e))


def parse_explanation_response(raw: str) -> dict:
    """Parse the structured SUMMARY/KEY_POINTS/TERMS/DEEP_DIVE response."""
    result = {"explanation": raw, "summary": "", "keyPoints": [], "terms": [], "deepDive": ""}

    lines = raw.split("\n")
    current_section = None
    buffer = []

    def flush(section, buf):
        text = "\n".join(buf).strip()
        if section == "summary":
            result["summary"] = text
        elif section == "keypoints":
            points = [l.lstrip("- •*").strip() for l in buf if l.strip() and not l.strip().startswith("#")]
            result["keyPoints"] = [p for p in points if len(p) > 5]
        elif section == "terms":
            for line in buf:
                line = line.lstrip("- •*").strip()
                if ":" in line and len(line) > 5:
                    parts = line.split(":", 1)
                    result["terms"].append({"term": parts[0].strip(), "definition": parts[1].strip()})
        elif section == "deepdive":
            result["deepDive"] = text

    for line in lines:
        stripped = line.strip()
        upper = stripped.upper()
        if upper.startswith("SUMMARY"):
            flush(current_section, buffer); current_section = "summary"; buffer = []
        elif upper.startswith("KEY_POINTS") or upper.startswith("KEY POINTS"):
            flush(current_section, buffer); current_section = "keypoints"; buffer = []
        elif upper.startswith("TERMS"):
            flush(current_section, buffer); current_section = "terms"; buffer = []
        elif upper.startswith("DEEP_DIVE") or upper.startswith("DEEP DIVE"):
            flush(current_section, buffer); current_section = "deepdive"; buffer = []
        elif stripped:
            buffer.append(stripped)

    flush(current_section, buffer)

    # Fallback
    if not result["summary"] and raw:
        result["summary"] = raw[:500]

    return result


# ─── Metrics endpoint ─────────────────────────────────────────────────────────

@router.get("/metrics")
async def get_metrics():
    return {
        "metrics": metrics.summary(),
        "rag": get_chunk_stats(),
        "cache": {
            "size": response_cache.size,
            "hit_rate": response_cache.hit_rate,
        }
    }


# ─── Ollama status ────────────────────────────────────────────────────────────

@router.get("/ollama-status")
async def ollama_status():
    available = await check_ollama_available()
    return {"available": available, "model": "llava"}