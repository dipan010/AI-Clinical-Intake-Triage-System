"""Tests for FastAPI application and routes."""

import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ["SVASTHYA_INFERENCE_MODE"] = "mock"

from src.app.schemas import (
    DashboardStats,
    HealthResponse,
    IntakeResponse,
    PatientIntakeRequest,
    SOAPNote,
    SymptomResult,
    TriageResult,
)


class TestPatientIntakeRequest:
    def test_valid_text_request(self):
        req = PatientIntakeRequest(
            complaint_text="Fever for 3 days",
            language="en",
        )
        assert req.complaint_text == "Fever for 3 days"
        assert req.language == "en"

    def test_request_with_all_fields(self):
        req = PatientIntakeRequest(
            complaint_text="Fever",
            complaint_audio_b64="base64audio",
            image_b64="base64image",
            language="hi",
            current_medications=["paracetamol"],
            patient_name="Ramesh",
            patient_age=35,
            patient_gender="M",
        )
        assert req.patient_name == "Ramesh"
        assert req.patient_age == 35
        assert len(req.current_medications) == 1

    def test_request_defaults(self):
        req = PatientIntakeRequest()
        assert req.complaint_text is None
        assert req.language == "en"
        assert req.current_medications == []


class TestSymptomResult:
    def test_create_symptom_result(self):
        s = SymptomResult(
            chief_complaint="Fever",
            duration="3 days",
            severity="moderate",
            associated_symptoms=["headache"],
        )
        assert s.chief_complaint == "Fever"
        assert s.severity == "moderate"


class TestTriageResult:
    def test_create_triage_result(self):
        t = TriageResult(
            triage_level="yellow",
            icpc2_code="A03",
            reasoning="Moderate fever",
            referral_needed=False,
        )
        assert t.triage_level == "yellow"
        assert t.referral_needed is False


class TestSOAPNote:
    def test_create_soap_note(self):
        s = SOAPNote(
            subjective="Patient has fever",
            objective="Temp 101F",
            assessment="Viral fever",
            plan="Paracetamol TDS",
            follow_up_days=3,
        )
        assert s.follow_up_days == 3


class TestHealthResponse:
    def test_health_response(self):
        h = HealthResponse(
            status="ok",
            mode="mock",
            model_loaded=True,
        )
        assert h.status == "ok"


class TestDashboardStats:
    def test_dashboard_stats(self):
        d = DashboardStats(
            total_encounters_today=5,
            triage_distribution={"green": 2, "yellow": 2, "orange": 1, "red": 0},
            avg_processing_time=1.2,
            recent_encounters=[],
        )
        assert d.total_encounters_today == 5
        assert d.triage_distribution["green"] == 2
