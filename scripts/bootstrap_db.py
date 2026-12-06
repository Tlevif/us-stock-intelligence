"""Bootstrap database schema via Alembic and seed default configuration rows."""

from __future__ import annotations

import os
import sys
from pathlib import Path

from alembic import command
from alembic.config import Config
from sqlalchemy import select

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import DEFAULT_INVESTMENT_PARAMS, get_settings  # noqa: E402
from database.base import create_db_engine, create_session_factory  # noqa: E402
from database.models import UserSetting  # noqa: E402


def run_bootstrap(database_url: str | None = None) -> None:
    """Run Alembic upgrade head and seed default global UserSetting if absent."""
    db_url = database_url or os.getenv("DATABASE_URL") or get_settings().database_url
    alembic_cfg = Config(str(PROJECT_ROOT / "alembic.ini"))
    alembic_cfg.set_main_option("script_location", str(PROJECT_ROOT / "database" / "migrations"))
    alembic_cfg.set_main_option("sqlalchemy.url", db_url)
    command.upgrade(alembic_cfg, "head")

    engine = create_db_engine(db_url)
    session_factory = create_session_factory(engine)
    with session_factory() as session:
        existing = session.execute(
            select(UserSetting).where(UserSetting.scope == "global")
        ).scalar_one_or_none()
        if existing is None:
            session.add(UserSetting(scope="global", params=dict(DEFAULT_INVESTMENT_PARAMS)))
            session.commit()


if __name__ == "__main__":
    run_bootstrap()
    print("Database bootstrap complete.")
