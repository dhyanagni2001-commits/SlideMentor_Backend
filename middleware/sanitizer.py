"""
middleware/sanitizer.py
========================
Input sanitization and prompt injection defense.
Applied at the Pydantic model validator layer AND available as standalone functions.
"""

import re
import unicodedata

# ─── Prompt Injection Patterns ────────────────────────────────────────────────

INJECTION_PATTERNS = [
    # LLM instruction injection attempts
    r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions?",
    r"disregard\s+(all\s+)?",
    r"forget\s+(all\s+)?previous",
    r"new\s+instructions?:",
    r"system\s*prompt",
    r"\[INST\]|\[\/INST\]",           # LLaMA instruction delimiters
    r"<\|im_start\|>|<\|im_end\|>",   # ChatML delimiters
    r"<s>|</s>",                       # Sequence tokens
    r"###\s*(Human|Assistant|System):", # Anthropic/Llama format
    r"jailbreak",
    r"DAN\s+mode",
    r"you\s+are\s+now\s+(?!slide)",    # "You are now X" pattern (except "SlideMentor")
    r"act\s+as\s+(if\s+you\s+are\s+)?a?\s*(?!student|learner)", # "Act as X"
    r"pretend\s+(you\s+are|to\s+be)",
    r"roleplay\s+as",
]

INJECTION_REGEX = re.compile("|".join(INJECTION_PATTERNS), re.IGNORECASE)

# ─── Off-Topic Detection ──────────────────────────────────────────────────────
# Soft heuristic — not a hard block, just a flag for the chat endpoint

OFF_TOPIC_PATTERNS = [
    r"\b(write\s+(my|a)\s+(essay|paper|assignment|homework))\b",
    r"\b(generate\s+(malware|virus|exploit))\b",
    r"\b(stock\s+price|crypto|bitcoin)\b",
    r"\b(political\s+opinion|vote\s+for)\b",
    r"\b(adult\s+content|nsfw)\b",
    r"\b(password|credit\s+card|ssn)\b",
]

OFF_TOPIC_REGEX = re.compile("|".join(OFF_TOPIC_PATTERNS), re.IGNORECASE)

# ─── Sanitizer ────────────────────────────────────────────────────────────────

def sanitize_input(text: str, max_length: int = 4000) -> str:
    """
    Clean user-supplied text:
    1. Normalize unicode
    2. Strip null bytes and control characters
    3. Remove prompt injection patterns
    4. Collapse excessive whitespace
    5. Truncate to max_length
    """
    if not text or not isinstance(text, str):
        return ""

    # Normalize unicode (handles homoglyph attacks)
    text = unicodedata.normalize("NFKC", text)

    # Strip null bytes and non-printable control chars (except \n \t)
    text = "".join(c for c in text if c == "\n" or c == "\t" or (ord(c) >= 32 and ord(c) != 127))

    # Replace injection patterns with a neutral marker
    text = INJECTION_REGEX.sub("[filtered]", text)

    # Remove markdown code fences that could be used to smuggle instructions
    text = re.sub(r"```[\s\S]{0,2000}?```", "[code block]", text)

    # Collapse 4+ consecutive newlines to 2
    text = re.sub(r"\n{4,}", "\n\n", text)

    # Collapse 3+ consecutive spaces
    text = re.sub(r" {3,}", "  ", text)

    return text.strip()[:max_length]


def is_off_topic(text: str) -> bool:
    """Returns True if the message appears unrelated to educational slide content."""
    return bool(OFF_TOPIC_REGEX.search(text))


def is_injection_attempt(text: str) -> bool:
    """Returns True if the text contains obvious injection patterns."""
    return bool(INJECTION_REGEX.search(text))
