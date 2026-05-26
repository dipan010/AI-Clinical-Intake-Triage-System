"""Pydantic request/response models for the SvasthyaSathi API."""

from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field


# ─── Tool output models ────────────────────────────────────────────────────────

class SymptomResult(BaseModel):
    chief_complaint: str
    duration: str
    severity: str  # mild / moderate / severe
    associated_symptoms: list[str] = Field(default_factory=list)
    vital_signs: dict[str, str] = Field(default_factory=dict)


class TriageResult(BaseModel):
    triage_level: str  # green / yellow / orange / red
    icpc2_code: str
    reasoning: str
    referral_needed: bool = False
    referral_specialty: Optional[str] = None


class DrugInteractionResult(BaseModel):
    drug1: str
    drug2: str
    severity: str  # none / low / moderate / high / contraindicated
    description: str


class DrugInteractionReport(BaseModel):
    current_medications: list[str] = Field(default_factory=list)
    proposed_medication: str = ""
    interactions: list[DrugInteractionResult] = Field(default_factory=list)
    overall_risk: str = "none"
    recommendation: str = ""


class SOAPNote(BaseModel):
    subjective: str
    objective: str
    assessment: str
    plan: str
    follow_up_days: int = 7


class ImageDescription(BaseModel):
    body_region: str
    observed_features: list[str] = Field(default_factory=list)
    suggested_differentials: list[str] = Field(default_factory=list)
    confidence_level: str = "low"  # low / medium / high
    disclaimer: str = (
        "AI image analysis is for clinical decision support only. "
        "It does NOT constitute a diagnosis. A qualified healthcare "
        "professional must examine the patient for definitive assessment."
    )


# ─── API request/response ──────────────────────────────────────────────────────

class PatientIntakeRequest(BaseModel):
    patient_id: Optional[str] = None
    patient_name: Optional[str] = None
    patient_age: Optional[int] = None
    patient_gender: Optional[str] = None
    complaint_text: Optional[str] = None
    complaint_audio_b64: Optional[str] = None
    image_b64: Optional[str] = None
    language: str = "en"
    current_medications: list[str] = Field(default_factory=list)


class IntakeResponse(BaseModel):
    patient_id: str
    symptoms: SymptomResult
    triage: TriageResult
    soap_note: SOAPNote
    image_analysis: Optional[ImageDescription] = None
    drug_interactions: Optional[DrugInteractionReport] = None
    warnings: list[str] = Field(default_factory=list)
    processing_time_seconds: float = 0.0


class EncounterSummary(BaseModel):
    id: str
    created_at: str
    complaint_text: str
    triage_level: str
    confidence_score: float = 0.0


class PatientRecord(BaseModel):
    id: str
    name: Optional[str] = None
    age: Optional[int] = None
    gender: Optional[str] = None
    created_at: str
    encounters: list[EncounterSummary] = Field(default_factory=list)
    sync_status: str = "local"


class DashboardStats(BaseModel):
    total_encounters_today: int = 0
    triage_distribution: dict[str, int] = Field(
        default_factory=lambda: {"green": 0, "yellow": 0, "orange": 0, "red": 0}
    )
    avg_processing_time: float = 0.0
    recent_encounters: list[EncounterSummary] = Field(default_factory=list)


class SyncResponse(BaseModel):
    synced: int = 0
    failed: int = 0
    pending: int = 0
    message: str = ""


class HealthResponse(BaseModel):
    status: str = "ok"
    inference_mode: str = "mock"
    model_loaded: bool = False
    db_connected: bool = False
