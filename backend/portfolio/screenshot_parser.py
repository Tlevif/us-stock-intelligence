"""Vision LLM brokerage screenshot parser producing pending_review drafts."""

from __future__ import annotations

import base64
import io
import json
from dataclasses import dataclass, field
from typing import Any, Protocol

from openai import OpenAI
from PIL import Image

from backend.portfolio.validation import PositionInput, compute_source_hash
from config.logging import get_logger
from config.settings import get_settings

logger = get_logger(__name__)

_EXTRACTION_PROMPT = """You are parsing a personal brokerage portfolio screenshot.
Extract ONLY the structured holdings and cash balance clearly visible in the image.
Never invent tickers, prices, or share quantities that are not visibly present.
Return strictly valid JSON matching this schema:
{
  "positions": [
    {
      "ticker": "NVDA",
      "quantity": 10.0,
      "average_cost": 120.5,
      "current_price": 138.2,
      "market_value": 1382.0,
      "unrealized_pnl": 177.0,
      "currency": "USD"
    }
  ],
  "cash_balance": 2500.0,
  "reported_total_equity": 3882.0,
  "currency": "USD",
  "confidence": 0.92,
  "notes": "Any OCR ambiguities or unreadable fields"
}"""


@dataclass
class ScreenshotExtractionResult:
    """Structured result from brokerage screenshot vision extraction."""

    positions: list[PositionInput] = field(default_factory=list)
    cash_balance: float = 0.0
    reported_total_equity: float | None = None
    currency: str = "USD"
    confidence: float = 0.0
    source_hash: str = ""
    raw_payload: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    vision_used: bool = False


class VisionClient(Protocol):
    """Protocol for multimodal vision model adapters."""

    def extract_holdings_json(self, image_bytes: bytes, mime_type: str) -> dict[str, Any]:
        """Extract raw structured holdings JSON from screenshot bytes."""
        ...


class OpenAIVisionClient:
    """OpenAI Vision implementation using configured OPENAI_API_KEY and vision model."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        base_url: str | None = None,
    ) -> None:
        settings = get_settings()
        self.api_key = (api_key if api_key is not None else settings.openai_api_key) or ""
        self.model = model or settings.openai_vision_model
        self.base_url = base_url if base_url is not None else settings.openai_base_url

    @property
    def is_configured(self) -> bool:
        return bool(self.api_key.strip())

    def extract_holdings_json(self, image_bytes: bytes, mime_type: str) -> dict[str, Any]:
        if not self.is_configured:
            raise RuntimeError("OPENAI_API_KEY is not configured for vision parsing.")

        b64 = base64.b64encode(image_bytes).decode("ascii")
        client = OpenAI(
            api_key=self.api_key.strip(),
            base_url=self.base_url if self.base_url else None,
        )
        response = client.chat.completions.create(
            model=self.model,
            response_format={"type": "json_object"},
            temperature=0.0,
            messages=[
                {
                    "role": "system",
                    "content": "You extract structured portfolio tables accurately into JSON.",
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": _EXTRACTION_PROMPT},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:{mime_type};base64,{b64}"},
                        },
                    ],
                },
            ],
        )
        content = response.choices[0].message.content or "{}"
        return json.loads(content)


def _validate_image_bytes(image_bytes: bytes) -> tuple[str, list[str]]:
    """Verify uploaded file is a valid raster image and detect MIME format."""
    warnings: list[str] = []
    try:
        with Image.open(io.BytesIO(image_bytes)) as img:
            fmt = (img.format or "PNG").upper()
            width, height = img.size
            if width < 100 or height < 100:
                warnings.append(
                    f"Low resolution image ({width}x{height}); OCR extraction accuracy may be reduced."
                )
            mime = f"image/{'jpeg' if fmt == 'JPG' else fmt.lower()}"
            return mime, warnings
    except Exception as exc:
        raise ValueError(f"Uploaded file is not a valid image: {exc}") from exc


def parse_brokerage_screenshot(
    image_bytes: bytes,
    vision_client: VisionClient | None = None,
) -> ScreenshotExtractionResult:
    """Parse brokerage screenshot into an unconfirmed pending_review draft."""
    src_hash = compute_source_hash(image_bytes)
    mime_type, img_warnings = _validate_image_bytes(image_bytes)

    client: VisionClient = vision_client or OpenAIVisionClient()
    if isinstance(client, OpenAIVisionClient) and not client.is_configured:
        return ScreenshotExtractionResult(
            positions=[],
            cash_balance=0.0,
            currency="USD",
            confidence=0.0,
            source_hash=src_hash,
            raw_payload={},
            warnings=[
                *img_warnings,
                "OPENAI_API_KEY is not configured. Created an empty pending_review draft so you can enter/edit holdings manually or configure OPENAI_API_KEY.",
            ],
            vision_used=False,
        )

    try:
        raw = client.extract_holdings_json(image_bytes, mime_type)
    except Exception as exc:
        logger.warning("Screenshot vision extraction failed: %s", exc)
        return ScreenshotExtractionResult(
            positions=[],
            cash_balance=0.0,
            currency="USD",
            confidence=0.0,
            source_hash=src_hash,
            raw_payload={"error": str(exc)},
            warnings=[
                *img_warnings,
                f"Vision parsing error ({exc}). Please review and fill positions manually before confirming.",
            ],
            vision_used=False,
        )

    positions: list[PositionInput] = []
    warnings = list(img_warnings)
    for row in raw.get("positions", []) or []:
        ticker = str(row.get("ticker", "")).strip().upper()
        qty = row.get("quantity")
        if not ticker or qty is None:
            warnings.append("Skipped malformed row missing ticker or quantity in screenshot OCR.")
            continue
        positions.append(
            PositionInput(
                ticker=ticker,
                quantity=float(qty),
                average_cost=_opt_float(row.get("average_cost")),
                current_price=_opt_float(row.get("current_price")),
                market_value=_opt_float(row.get("market_value")),
                unrealized_pnl=_opt_float(row.get("unrealized_pnl")),
                currency=str(row.get("currency") or raw.get("currency") or "USD").upper(),
            )
        )

    notes = raw.get("notes")
    if notes:
        warnings.append(f"Vision OCR notes: {notes}")

    return ScreenshotExtractionResult(
        positions=positions,
        cash_balance=float(raw.get("cash_balance") or 0.0),
        reported_total_equity=_opt_float(raw.get("reported_total_equity")),
        currency=str(raw.get("currency") or "USD").upper(),
        confidence=float(raw.get("confidence") or 0.0),
        source_hash=src_hash,
        raw_payload=raw,
        warnings=warnings,
        vision_used=True,
    )


def _opt_float(val: Any) -> float | None:
    if val is None or val == "":
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None
