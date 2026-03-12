"""
services/ollama_client.py
Ollama local vision model for image-heavy slides
"""
import base64
import httpx
import logging

logger = logging.getLogger("slidementor.ollama")

OLLAMA_URL = "http://localhost:11434/api/generate"
VISION_MODEL = "moondream"  # faster, smaller (1.7GB)

async def describe_slide_image(image_base64: str, context: str = "") -> str:
    prompt = f"""You are analyzing an academic lecture slide.
{f'Context from surrounding slides: {context}' if context else ''}

Describe what this slide contains in detail:
- What is the title or main topic?
- What text, bullet points, or equations are visible?
- What diagrams, charts, or images are shown and what do they illustrate?
- What is the key concept being taught?

Be specific and educational."""

    payload = {
        "model": VISION_MODEL,
        "prompt": prompt,
        "images": [image_base64],
        "stream": False,
    }

    try:
        async with httpx.AsyncClient(timeout=60.0) as client:
            res = await client.post(OLLAMA_URL, json=payload)
            res.raise_for_status()
            data = res.json()
            return data.get("response", "Could not analyze image.")
    except httpx.ConnectError:
        raise RuntimeError("Ollama not running. Start it with: ollama serve")
    except Exception as e:
        logger.error(f"Ollama error: {e}")
        raise RuntimeError(f"Vision model error: {str(e)}")


async def check_ollama_available() -> bool:
    try:
        async with httpx.AsyncClient(timeout=3.0) as client:
            res = await client.get("http://localhost:11434/api/tags")
            return res.status_code == 200
    except:
        return False