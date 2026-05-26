"""Async database operations with SQLAlchemy + aiosqlite."""

from __future__ import annotations

import json
import logging
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import AsyncGenerator

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from src.config import settings
from src.storage.models import Base, Encounter, Patient, SyncQueue

logger = logging.getLogger(__name__)

_engine = None
_session_factory = None


def get_engine():
    global _engine
    if _engine is None:
        _engine = create_async_engine(settings.db_url, echo=False)
    return _engine


def get_session_factory():
    global _session_factory
    if _session_factory is None:
        _session_factory = async_sessionmaker(get_engine(), expire_on_commit=False)
    return _session_factory


async def init_db() -> None:
    """Create all tables."""
    engine = get_engine()
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    logger.info("Database initialized")


@asynccontextmanager
async def get_session() -> AsyncGenerator[AsyncSession, None]:
    """Async context manager for database sessions."""
    factory = get_session_factory()
    async with factory() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise


async def create_patient(
    name: str | None = None,
    age: int | None = None,
    gender: str | None = None,
    village: str | None = None,
    phone: str | None = None,
) -> Patient:
    """Create a new patient record."""
    async with get_session() as session:
        patient = Patient(name=name, age=age, gender=gender, village=village, phone=phone)
        session.add(patient)
        await session.flush()
        return patient


async def create_encounter(
    patient_id: str,
    complaint_text: str | None = None,
    symptoms: dict | None = None,
    triage: dict | None = None,
    soap: dict | None = None,
    image_analysis: dict | None = None,
    drug_interactions: dict | None = None,
    confidence_score: float = 0.0,
) -> Encounter:
    """Create a new encounter for a patient."""
    async with get_session() as session:
        encounter = Encounter(
            patient_id=patient_id,
            complaint_text=complaint_text,
            symptoms_json=json.dumps(symptoms) if symptoms else None,
            triage_json=json.dumps(triage) if triage else None,
            soap_json=json.dumps(soap) if soap else None,
            image_analysis_json=json.dumps(image_analysis) if image_analysis else None,
            drug_interactions_json=json.dumps(drug_interactions) if drug_interactions else None,
            confidence_score=confidence_score,
        )
        session.add(encounter)
        await session.flush()
        return encounter


async def get_patient_history(patient_id: str) -> dict:
    """Get a patient and all their encounters."""
    async with get_session() as session:
        patient = await session.get(Patient, patient_id)
        if not patient:
            return {}

        result = await session.execute(
            select(Encounter)
            .where(Encounter.patient_id == patient_id)
            .order_by(Encounter.created_at.desc())
        )
        encounters = result.scalars().all()

        return {
            "patient": {
                "id": patient.id,
                "name": patient.name,
                "age": patient.age,
                "gender": patient.gender,
                "created_at": patient.created_at.isoformat() if patient.created_at else None,
            },
            "encounters": [
                {
                    "id": e.id,
                    "complaint_text": e.complaint_text,
                    "symptoms": json.loads(e.symptoms_json) if e.symptoms_json else None,
                    "triage": json.loads(e.triage_json) if e.triage_json else None,
                    "soap": json.loads(e.soap_json) if e.soap_json else None,
                    "confidence_score": e.confidence_score,
                    "created_at": e.created_at.isoformat() if e.created_at else None,
                    "synced_at": e.synced_at.isoformat() if e.synced_at else None,
                }
                for e in encounters
            ],
        }


async def get_pending_syncs() -> list[SyncQueue]:
    """Get all pending sync entries."""
    async with get_session() as session:
        result = await session.execute(
            select(SyncQueue).where(SyncQueue.status == "pending").order_by(SyncQueue.created_at)
        )
        return list(result.scalars().all())


async def mark_synced(sync_id: str) -> None:
    """Mark a sync queue entry as synced."""
    async with get_session() as session:
        entry = await session.get(SyncQueue, sync_id)
        if entry:
            entry.status = "synced"
            entry.last_attempt_at = datetime.now(timezone.utc)


async def get_encounter_stats() -> dict:
    """Get dashboard statistics."""
    async with get_session() as session:
        today_start = datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)

        # Total encounters today
        total_result = await session.execute(
            select(func.count(Encounter.id)).where(Encounter.created_at >= today_start)
        )
        total_today = total_result.scalar() or 0

        # All encounters today for triage distribution
        encounters_result = await session.execute(
            select(Encounter).where(Encounter.created_at >= today_start).order_by(Encounter.created_at.desc())
        )
        encounters = encounters_result.scalars().all()

        triage_dist = {"green": 0, "yellow": 0, "orange": 0, "red": 0}
        for e in encounters:
            if e.triage_json:
                triage = json.loads(e.triage_json)
                level = triage.get("triage_level", "yellow")
                if level in triage_dist:
                    triage_dist[level] += 1

        recent = [
            {
                "id": e.id,
                "created_at": e.created_at.isoformat() if e.created_at else "",
                "complaint_text": e.complaint_text or "",
                "triage_level": json.loads(e.triage_json).get("triage_level", "yellow") if e.triage_json else "yellow",
                "confidence_score": e.confidence_score or 0.0,
            }
            for e in encounters[:10]
        ]

        return {
            "total_encounters_today": total_today,
            "triage_distribution": triage_dist,
            "avg_processing_time": 0.0,
            "recent_encounters": recent,
        }
