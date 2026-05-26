"""Tests for clinical safety guardrails and confidence scoring."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.safety.confidence import ConfidenceScorer
from src.safety.guardrails import (
    BLOCKED_ACTIONS,
    DANGEROUS_ADVICE_PATTERNS,
    EMERGENCY_PATTERNS,
    ClinicalSafetyGuard,
)


class TestEmergencyDetection:
    def test_chest_pain_with_sweating(self, safety_guard):
        assert safety_guard.check_emergency_keywords("chest pain and sweating") is True

    def test_cardiac_arrest(self, safety_guard):
        assert safety_guard.check_emergency_keywords("heart stopped beating") is True

    def test_snake_bite(self, safety_guard):
        assert safety_guard.check_emergency_keywords("snake bite on leg") is True

    def test_hindi_unconscious(self, safety_guard):
        assert safety_guard.check_emergency_keywords("patient behosh hai") is True

    def test_hindi_seizure(self, safety_guard):
        assert safety_guard.check_emergency_keywords("mirgi ka daura") is True

    def test_normal_complaint_not_emergency(self, safety_guard):
        assert safety_guard.check_emergency_keywords("mild headache for 2 days") is False

    def test_fever_alone_not_emergency(self, safety_guard):
        assert safety_guard.check_emergency_keywords("fever for 3 days") is False

    def test_anaphylaxis(self, safety_guard):
        assert safety_guard.check_emergency_keywords("anaphylaxis reaction") is True

    def test_obstetric_hemorrhage(self, safety_guard):
        assert safety_guard.check_emergency_keywords("heavy bleeding pregnant woman") is True


class TestTriageValidation:
    def test_upgrade_green_for_emergency_keywords(self, safety_guard):
        """Emergency keywords should upgrade green triage (at minimum to yellow)."""
        triage = {"triage_level": "green"}
        symptoms = {
            "chief_complaint": "chest pain with sweating",
            "associated_symptoms": ["left arm pain"],
            "severity": "moderate",
        }
        result = safety_guard.validate_triage(triage, symptoms)
        assert result["triage_level"] == "orange"
        assert any("SAFETY OVERRIDE" in w for w in result.get("warnings", []))

    def test_severe_green_upgraded_to_yellow(self, safety_guard):
        triage = {"triage_level": "green"}
        symptoms = {
            "chief_complaint": "severe pain",
            "associated_symptoms": [],
            "severity": "severe",
        }
        result = safety_guard.validate_triage(triage, symptoms)
        assert result["triage_level"] in ("yellow", "orange")

    def test_yellow_stays_yellow_for_normal(self, safety_guard):
        triage = {"triage_level": "yellow"}
        symptoms = {
            "chief_complaint": "fever",
            "associated_symptoms": ["headache"],
            "severity": "moderate",
        }
        result = safety_guard.validate_triage(triage, symptoms)
        assert result["triage_level"] == "yellow"

    def test_does_not_modify_original_dict(self, safety_guard):
        triage = {"triage_level": "green"}
        symptoms = {"chief_complaint": "test", "associated_symptoms": [], "severity": "mild"}
        safety_guard.validate_triage(triage, symptoms)
        assert triage["triage_level"] == "green"  # original unchanged


class TestDangerousAdvice:
    def test_detects_skip_doctor(self, safety_guard):
        dangerous, reason = safety_guard.check_dangerous_advice("You can skip the doctor visit")
        assert dangerous is True

    def test_detects_definitive_diagnosis(self, safety_guard):
        dangerous, reason = safety_guard.check_dangerous_advice("You definitely have a tumor")
        assert dangerous is True

    def test_detects_stop_medication(self, safety_guard):
        dangerous, reason = safety_guard.check_dangerous_advice("stop your medication immediately")
        assert dangerous is True

    def test_safe_advice_passes(self, safety_guard):
        dangerous, reason = safety_guard.check_dangerous_advice(
            "Please consult your doctor for further evaluation"
        )
        assert dangerous is False

    def test_discouraging_emergency(self, safety_guard):
        dangerous, _ = safety_guard.check_dangerous_advice("don't worry about going to the hospital")
        assert dangerous is True


class TestDisclaimers:
    def test_always_adds_general_disclaimer(self, safety_guard):
        response = {"triage": {"triage_level": "green"}}
        result = safety_guard.add_disclaimers(response)
        assert "disclaimers" in result
        assert any("NOT a medical diagnosis" in d for d in result["disclaimers"])

    def test_red_triage_adds_emergency_disclaimer(self, safety_guard):
        response = {"triage": {"triage_level": "red"}}
        result = safety_guard.add_disclaimers(response)
        assert any("EMERGENCY" in d for d in result["disclaimers"])

    def test_image_disclaimer(self, safety_guard):
        response = {"triage": {"triage_level": "green"}, "image_analysis": {"test": True}}
        result = safety_guard.add_disclaimers(response)
        assert any("Image analysis" in d for d in result["disclaimers"])

    def test_drug_interaction_disclaimer(self, safety_guard):
        response = {
            "triage": {"triage_level": "green"},
            "drug_interactions": {"overall_risk": "high"},
        }
        result = safety_guard.add_disclaimers(response)
        assert any("DRUG INTERACTION" in d for d in result["disclaimers"])

    def test_does_not_modify_original(self, safety_guard):
        response = {"triage": {"triage_level": "green"}}
        safety_guard.add_disclaimers(response)
        assert "disclaimers" not in response


class TestConfidenceScorer:
    def test_score_extraction_complete(self, confidence_scorer, sample_symptoms):
        score = confidence_scorer.score_extraction(sample_symptoms)
        assert 0.7 <= score <= 1.0

    def test_score_extraction_empty(self, confidence_scorer):
        assert confidence_scorer.score_extraction({}) == 0.0
        assert confidence_scorer.score_extraction(None) == 0.0

    def test_score_triage_complete(self, confidence_scorer, sample_triage):
        score = confidence_scorer.score_triage(sample_triage)
        assert 0.5 <= score <= 1.0

    def test_score_triage_empty(self, confidence_scorer):
        assert confidence_scorer.score_triage({}) == 0.0

    def test_score_soap_complete(self, confidence_scorer, sample_soap):
        score = confidence_scorer.score_soap(sample_soap)
        assert score >= 0.75

    def test_score_soap_empty(self, confidence_scorer):
        assert confidence_scorer.score_soap({}) == 0.0

    def test_score_overall(self, confidence_scorer, sample_intake_result):
        score = confidence_scorer.score_overall(sample_intake_result)
        assert 0.5 <= score <= 1.0

    def test_should_flag_low_confidence(self, confidence_scorer):
        assert confidence_scorer.should_flag_for_review(0.3) is True
        assert confidence_scorer.should_flag_for_review(0.5) is True

    def test_should_not_flag_high_confidence(self, confidence_scorer):
        assert confidence_scorer.should_flag_for_review(0.8) is False
        assert confidence_scorer.should_flag_for_review(0.6) is False
