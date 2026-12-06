"""CLI utility to sync the full US listed stock & ETF master directory (Nasdaq Trader)."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.scanner.service import MarketScannerService  # noqa: E402
from database.base import get_session_factory  # noqa: E402


def main() -> None:
    factory = get_session_factory()
    scanner = MarketScannerService()
    with factory() as db:
        result = scanner.sync_universe(db)
    print(f"Universe sync complete: {result}")


if __name__ == "__main__":
    main()
