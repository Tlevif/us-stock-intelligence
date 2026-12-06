"""APScheduler periodic background check manager for lightweight event monitoring."""

from __future__ import annotations

from apscheduler.schedulers.background import BackgroundScheduler

from backend.events.engine import EventEngine
from config.logging import get_logger
from config.settings import get_settings
from database.base import get_session_factory
from database.models import Account

logger = get_logger(__name__)


class EventSchedulerManager:
    """Manages APScheduler periodic checks without overlapping test environments."""

    def __init__(self, interval_minutes: int | None = None) -> None:
        settings = get_settings()
        self.interval_minutes = interval_minutes or settings.event_check_interval_minutes
        self._scheduler: BackgroundScheduler | None = None

    @property
    def is_running(self) -> bool:
        return self._scheduler is not None and self._scheduler.running

    def start(self) -> None:
        if self.is_running:
            return
        self._scheduler = BackgroundScheduler(daemon=True)
        self._scheduler.add_job(
            self.run_periodic_check,
            trigger="interval",
            minutes=self.interval_minutes,
            id="lightweight_market_event_check",
            replace_existing=True,
        )
        self._scheduler.start()
        logger.info("APScheduler started (interval=%d min).", self.interval_minutes)

    def shutdown(self) -> None:
        if self._scheduler is not None:
            self._scheduler.shutdown(wait=False)
            self._scheduler = None
            logger.info("APScheduler shut down cleanly.")

    @staticmethod
    def run_periodic_check() -> None:
        """Execute lightweight market & portfolio event check across default accounts."""
        factory = get_session_factory()
        engine = EventEngine()
        with factory() as db:
            accounts = db.query(Account).all()
            default_acc = next((a for a in accounts if a.is_default), accounts[0] if accounts else None)
            acc_id = default_acc.id if default_acc else None
            events = engine.scan_for_events(db, account_id=acc_id)
            for ev in events:
                if ev.severity == "P0" and ev.status == "NEW":
                    try:
                        engine.process_event(db, ev.id, account_id=acc_id)
                    except Exception as exc:
                        logger.warning("Scheduled P0 event processing failed for %d: %s", ev.id, exc)
