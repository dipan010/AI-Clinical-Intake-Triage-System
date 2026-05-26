"""SQLAlchemy ORM models for patient data, encounters, and sync queue."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone

from sqlalchemy import Column, DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import DeclarativeBase, relationship


class Base(DeclarativeBase):
    pass


def _uuid() -> str:
    return str(uuid.uuid4())


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Patient(Base):
    __tablename__ = "patients"

    id = Column(String(36), primary_key=True, default=_uuid)
    name = Column(String(255), nullable=True)
    age = Column(Integer, nullable=True)
    gender = Column(String(10), nullable=True)
    village = Column(String(255), nullable=True)
    phone = Column(String(20), nullable=True)
    created_at = Column(DateTime, default=_utcnow, nullable=False)

    encounters = relationship("Encounter", back_populates="patient", cascade="all, delete-orphan")


class Encounter(Base):
    __tablename__ = "encounters"

    id = Column(String(36), primary_key=True, default=_uuid)
    patient_id = Column(String(36), ForeignKey("patients.id"), nullable=False)
    complaint_text = Column(Text, nullable=True)
    symptoms_json = Column(Text, nullable=True)
    triage_json = Column(Text, nullable=True)
    soap_json = Column(Text, nullable=True)
    image_analysis_json = Column(Text, nullable=True)
    drug_interactions_json = Column(Text, nullable=True)
    confidence_score = Column(Float, default=0.0)
    created_at = Column(DateTime, default=_utcnow, nullable=False)
    synced_at = Column(DateTime, nullable=True)

    patient = relationship("Patient", back_populates="encounters")
    sync_entries = relationship("SyncQueue", back_populates="encounter", cascade="all, delete-orphan")


class SyncQueue(Base):
    __tablename__ = "sync_queue"

    id = Column(String(36), primary_key=True, default=_uuid)
    encounter_id = Column(String(36), ForeignKey("encounters.id"), nullable=False)
    fhir_bundle_json = Column(Text, nullable=True)
    status = Column(String(20), default="pending")  # pending / synced / failed
    attempts = Column(Integer, default=0)
    last_attempt_at = Column(DateTime, nullable=True)
    created_at = Column(DateTime, default=_utcnow, nullable=False)

    encounter = relationship("Encounter", back_populates="sync_entries")
