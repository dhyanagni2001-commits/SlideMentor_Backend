"""
routers/chat.py — Chat with RAG context retrieval
"""

import logging
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field, field_validator

from services.groq_client import (
    groq_complete_multi_turn,
    GroqRateLimitError,
    GroqServiceError,
)
from services.rag import retrieve_context, metrics, RequestMetrics
from prompts.system import GLOBAL_SYSTEM_PROMPT, CHAT_PROMPT
from middleware.sanitizer import sanitize_input, is_off_topic
import time

logger = logging.getLogger("slidementor.chat")
router = APIRouter()

MAX_HISTORY_TURNS = 10

class ChatTurn(BaseModel):
    role: str = Field(..., pattern="^(user|assistant)$")
    content: str = Field(..., max_length=1500)

    @field_validator("content", mode="before")
    @classmethod
    def sanitize(cls, v):
        return sanitize_input(str(v))

class ChatRequest(BaseModel):
    history: list[ChatTurn] = Field(default=[], max_length=MAX_HISTORY_TURNS)
    slideContext: str = Field(default="", max_length=3000)

    @field_validator("slideContext", mode="before")
    @classmethod
    def sanitize_context(cls, v):
        return sanitize_input(str(v)) if v else ""

@router.post("/chat")
async def chat(req: ChatRequest):
    t_start = time.time()
    if not req.history:
        raise HTTPException(status_code=422, detail="Chat history cannot be empty.")

    last_user_msg = next(
        (t.content for t in reversed(req.history) if t.role == "user"), ""
    )
    if not last_user_msg.strip():
        raise HTTPException(status_code=422, detail="No user message found.")

    # RAG: retrieve relevant chunks for the user's question
    rag_context = retrieve_context(last_user_msg, top_k=3)

    off_topic_note = ""
    if is_off_topic(last_user_msg):
        off_topic_note = "\n\n[Note: Please focus on educational content related to the slides.]"

    # Combine slide context + RAG context
    full_context = req.slideContext[:1500] or ""
    if rag_context:
        full_context += f"\n\nRelevant content from the PDF:\n{rag_context}"
    if not full_context.strip():
        full_context = "No slide context provided."

    system = CHAT_PROMPT.format(slide_context=full_context + off_topic_note)
    history_dicts = [{"role": t.role, "content": t.content} for t in req.history[-MAX_HISTORY_TURNS:]]

    try:
        reply = groq_complete_multi_turn(
            system=system,
            history=history_dicts,
            max_tokens=900,
        )
        latency_ms = (time.time() - t_start) * 1000
        metrics.record(RequestMetrics(
            endpoint="chat", latency_ms=latency_ms, tokens_used=0,
            cache_hit=False, retrieved_chunks=len(rag_context.split("\n\n")) if rag_context else 0
        ))
        return {"reply": reply}

    except GroqRateLimitError as e:
        raise HTTPException(status_code=429, detail=str(e))
    except GroqServiceError as e:
        raise HTTPException(status_code=502, detail=str(e))
    except Exception as e:
        logger.error(f"chat error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail="Chat failed. Please retry.")