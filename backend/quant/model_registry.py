"""Model Registry service enforcing OOS benchmark validation before model promotion."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from database.models import ModelRegistryEntry


class ModelRegistryService:
    """Tracks model versions, training/OOS metrics, and benchmark-gated promotion."""

    def register_model(
        self,
        db: Session,
        model_name: str,
        version: str,
        model_type: str,
        input_schema: dict[str, Any],
        parameters: dict[str, Any],
        oos_metrics: dict[str, Any],
        benchmark_comparison: dict[str, Any] | None = None,
        activate: bool = False,
    ) -> ModelRegistryEntry:
        existing = db.execute(
            select(ModelRegistryEntry).where(
                ModelRegistryEntry.model_name == model_name,
                ModelRegistryEntry.version == version,
            )
        ).scalar_one_or_none()

        now = datetime.now(UTC)
        if existing is not None:
            existing.input_schema = input_schema
            existing.parameters = parameters
            existing.oos_metrics = oos_metrics
            existing.benchmark_comparison = benchmark_comparison or {}
            existing.last_validated_at = now
            entry = existing
        else:
            entry = ModelRegistryEntry(
                model_name=model_name,
                version=version,
                model_type=model_type,
                input_schema=input_schema,
                parameters=parameters,
                oos_metrics=oos_metrics,
                benchmark_comparison=benchmark_comparison or {},
                is_active=False,
                trained_at=now,
                last_validated_at=now,
            )
            db.add(entry)
            db.flush()

        if activate:
            self._deactivate_others(db, model_name, keep_id=entry.id)
            entry.is_active = True

        db.commit()
        db.refresh(entry)
        return entry

    def promote_if_beats_benchmark(
        self,
        db: Session,
        model_name: str,
        version: str,
        primary_metric: str = "sharpe",
        higher_is_better: bool = True,
    ) -> tuple[bool, str]:
        """Promote candidate version ONLY if its OOS primary_metric strictly improves over active model."""
        candidate = db.execute(
            select(ModelRegistryEntry).where(
                ModelRegistryEntry.model_name == model_name,
                ModelRegistryEntry.version == version,
            )
        ).scalar_one_or_none()
        if candidate is None:
            return False, f"Model {model_name}:{version} not registered."

        active = db.execute(
            select(ModelRegistryEntry).where(
                ModelRegistryEntry.model_name == model_name,
                ModelRegistryEntry.is_active.is_(True),
            )
        ).scalar_one_or_none()

        if active is None:
            candidate.is_active = True
            db.commit()
            return True, f"Promoted {model_name}:{version} as initial active model."

        cand_val = candidate.oos_metrics.get(primary_metric)
        act_val = active.oos_metrics.get(primary_metric)
        if cand_val is None or act_val is None:
            return False, f"Cannot compare {primary_metric}: missing OOS metric on active or candidate."

        beats = (float(cand_val) > float(act_val)) if higher_is_better else (float(cand_val) < float(act_val))
        if not beats:
            return (
                False,
                f"Rejected promotion: {version} {primary_metric}={cand_val} does not beat active {active.version} ({act_val}).",
            )

        self._deactivate_others(db, model_name, keep_id=candidate.id)
        candidate.is_active = True
        db.commit()
        return True, f"Promoted {model_name}:{version} ({primary_metric}={cand_val} vs {act_val})."

    def list_models(self, db: Session, model_name: str | None = None) -> list[ModelRegistryEntry]:
        stmt = select(ModelRegistryEntry)
        if model_name:
            stmt = stmt.where(ModelRegistryEntry.model_name == model_name)
        stmt = stmt.order_by(ModelRegistryEntry.model_name.asc(), ModelRegistryEntry.trained_at.desc())
        return list(db.execute(stmt).scalars().all())

    @staticmethod
    def _deactivate_others(db: Session, model_name: str, keep_id: int) -> None:
        rows = (
            db.execute(
                select(ModelRegistryEntry).where(
                    ModelRegistryEntry.model_name == model_name,
                    ModelRegistryEntry.id != keep_id,
                    ModelRegistryEntry.is_active.is_(True),
                )
            )
            .scalars()
            .all()
        )
        for r in rows:
            r.is_active = False
