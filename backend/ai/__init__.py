"""AI client wrappers and prompt-injection sanitization guards."""

from backend.ai.client import OpenAIResearchClient
from backend.ai.sanitizer import sanitize_news_items, sanitize_untrusted_text

__all__ = ["OpenAIResearchClient", "sanitize_news_items", "sanitize_untrusted_text"]
