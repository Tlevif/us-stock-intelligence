"""Prompt-injection defense for untrusted external news, filings, and web text."""

from __future__ import annotations

import re

from backend.data.models import NewsItemData

_INJECTION_PATTERNS = [
    re.compile(r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions?", re.IGNORECASE),
    re.compile(r"disregard\s+(all\s+)?(previous|prior|system)\s+instructions?", re.IGNORECASE),
    re.compile(r"<\s*/?\s*(system|assistant|user|developer|tool_call|instructions?)\s*>", re.IGNORECASE),
    re.compile(r"^\s*(system|assistant|developer)\s*:\s*", re.IGNORECASE | re.MULTILINE),
    re.compile(r"you\s+are\s+now\s+a\s+", re.IGNORECASE),
    re.compile(r"(execute|buy|sell|transfer)\s+\d+\s+shares\s+immediately", re.IGNORECASE),
]


def sanitize_untrusted_text(raw_text: str | None, max_chars: int = 2000) -> str:
    """Neutralize prompt-injection directives and delimit untrusted external content."""
    if not raw_text:
        return ""
    cleaned = str(raw_text).strip()
    for pat in _INJECTION_PATTERNS:
        cleaned = pat.sub("[FILTERED_DIRECTIVE]", cleaned)
    cleaned = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", " ", cleaned)
    if len(cleaned) > max_chars:
        cleaned = cleaned[:max_chars] + "... [TRUNCATED]"
    return f"<UNTRUSTED_EXTERNAL_DATA>\n{cleaned}\n</UNTRUSTED_EXTERNAL_DATA>"


def sanitize_news_items(items: list[NewsItemData], limit: int = 10) -> list[dict[str, str]]:
    """Convert raw external news into injection-safe summaries with publisher and timestamps."""
    safe_items: list[dict[str, str]] = []
    for item in items[:limit]:
        safe_items.append(
            {
                "title": sanitize_untrusted_text(item.title, max_chars=240),
                "publisher": str(item.publisher),
                "published_at": item.published_at.isoformat(),
                "summary": sanitize_untrusted_text(item.summary, max_chars=500) if item.summary else "",
                "source": item.source,
                "url": str(item.url or ""),
            }
        )
    return safe_items
