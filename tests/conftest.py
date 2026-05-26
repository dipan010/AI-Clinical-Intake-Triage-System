"""Shared test fixtures for SvasthyaSathi test suite."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

# Ensure project root is on the path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# Force mock mode for tests
os.environ["SVASTHYA_INFERENCE_MODE"] = "mock"


@pytest.fixture
def sample_complaint():
    return "Fever for 3 days with body ache and headache"


@pytest.fixture
def sample_complaint_hindi():
    return "मुझे तीन दिन से बुखार है और शरीर में दर्द हो रहा है"


@pytest.fixture
def sample_complaint_odia():
    return "ମୋର ତିନି ଦିନ ହେଲା ଜ୍ୱର ହେଉଛି ଏବଂ ଗା ବିନ୍ଧୁଛି"


@pytest.fixture
def sample_symptoms():
    return {
        "chief_complaint": "Fever with body ache",
        "duration": "3 days",
        "severity": "moderate",
        "associated_symptoms": ["body ache", "headache", "loss of appetite"],
        "vital_signs": {"temperature": "101.2F"},
    }


@pytest.fixture
def sample_triage():
    return {
        "triage_level": "yellow",
        "icpc2_code": "A03",
        "reasoning": "Fever for 3 days with moderate severity. Needs evaluation.",
        "referral_needed": False,
    }


@pytest.fixture
def sample_soap():
    return {
        "subjective": "Patient presents with fever for 3 days with body ache and headache.",
        "objective": "Temperature 101.2F, Pulse 92bpm. Mildly dehydrated.",
        "assessment": "Acute febrile illness, likely viral. Differentials: dengue, malaria.",
        "plan": "1. Paracetamol 500mg TDS\n2. ORS for hydration\n3. Follow-up in 3 days",
        "follow_up_days": 3,
    }


@pytest.fixture
def sample_intake_result(sample_symptoms, sample_triage, sample_soap):
    return {
        "symptoms": sample_symptoms,
        "triage": sample_triage,
        "soap_note": sample_soap,
    }


@pytest.fixture
def emergency_complaint():
    return "Severe chest pain radiating to left arm with sweating"


@pytest.fixture
def sample_medications():
    return ["metformin 500mg", "amlodipine 5mg"]


@pytest.fixture
def tool_registry():
    from src.inference.tool_definitions import ToolRegistry
    return ToolRegistry()


@pytest.fixture
def tool_executor(tool_registry):
    from src.inference.tool_executor import ToolExecutor
    return ToolExecutor(registry=tool_registry)


@pytest.fixture
def safety_guard():
    from src.safety.guardrails import ClinicalSafetyGuard
    return ClinicalSafetyGuard()


@pytest.fixture
def confidence_scorer():
    from src.safety.confidence import ConfidenceScorer
    return ConfidenceScorer()


@pytest.fixture
def gemma_engine():
    from src.inference.gemma_engine import GemmaEngine
    return GemmaEngine()
