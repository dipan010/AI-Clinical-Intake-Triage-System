"""Tests for the tool executor — dispatch, validation, safety overrides."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.inference.tool_executor import (
    DANGEROUS_COMBINATIONS,
    EMERGENCY_ICPC2_CODES,
    IMAGE_DISCLAIMER,
    ToolExecutor,
    ToolResult,
)


class TestToolExecutor:
    def test_execute_symptom_extract(self, tool_executor):
        args = {
            "chief_complaint": "Fever",
            "duration": "3 days",
            "severity": "moderate",
            "associated_symptoms": ["headache"],
        }
        result = tool_executor.execute("symptom_extract", args)
        assert result.success
        assert result.tool_name == "symptom_extract"
        assert result.execution_time >= 0

    def test_execute_unknown_tool(self, tool_executor):
        result = tool_executor.execute("nonexistent_tool", {})
        assert not result.success
        assert "Unknown tool" in result.warnings[0]

    def test_symptom_extract_defaults(self, tool_executor):
        result = tool_executor.execute("symptom_extract", {})
        assert result.success
        assert result.data["chief_complaint"] == "Not specified"
        assert result.data["severity"] == "moderate"
        assert result.data["associated_symptoms"] == []

    def test_triage_classify_normal(self, tool_executor):
        args = {
            "triage_level": "yellow",
            "icpc2_code": "A03",
            "reasoning": "Moderate fever",
            "referral_needed": False,
        }
        result = tool_executor.execute("triage_classify", args)
        assert result.success
        assert result.data["triage_level"] == "yellow"

    def test_triage_safety_override_icpc2(self, tool_executor):
        args = {
            "triage_level": "yellow",
            "icpc2_code": "K74",
            "reasoning": "test",
            "referral_needed": False,
        }
        result = tool_executor.execute("triage_classify", args)
        assert result.success
        assert result.data["triage_level"] == "red"
        assert result.data["referral_needed"] is True
        assert any("SAFETY OVERRIDE" in w for w in result.warnings)

    def test_triage_no_override_when_already_high(self, tool_executor):
        args = {
            "triage_level": "red",
            "icpc2_code": "K74",
            "reasoning": "Emergency",
            "referral_needed": True,
        }
        result = tool_executor.execute("triage_classify", args)
        assert result.data["triage_level"] == "red"
        assert not any("SAFETY OVERRIDE" in w for w in result.warnings)

    def test_drug_interaction_warfarin_aspirin(self, tool_executor):
        args = {
            "current_medications": ["warfarin 5mg"],
            "proposed_medication": "aspirin 75mg",
            "interactions": [],
            "overall_risk": "none",
            "recommendation": "None found",
        }
        result = tool_executor.execute("drug_interaction_check", args)
        assert result.success
        assert result.data["overall_risk"] == "high"
        assert len(result.data["interactions"]) >= 1
        assert any("KNOWN INTERACTION" in w for w in result.warnings)

    def test_drug_interaction_no_conflict(self, tool_executor):
        args = {
            "current_medications": ["paracetamol 500mg"],
            "proposed_medication": "cetirizine 10mg",
            "interactions": [],
            "overall_risk": "none",
            "recommendation": "Safe",
        }
        result = tool_executor.execute("drug_interaction_check", args)
        assert result.success
        assert result.data["overall_risk"] == "none"

    def test_soap_note_generate(self, tool_executor, sample_soap):
        result = tool_executor.execute("soap_note_generate", sample_soap.copy())
        assert result.success
        assert "generated_at" in result.data
        assert result.data["follow_up_days"] == 3

    def test_soap_incomplete_warning(self, tool_executor):
        args = {
            "subjective": "S",
            "objective": "O",
            "assessment": "A",
            "plan": "P",
            "follow_up_days": 7,
        }
        result = tool_executor.execute("soap_note_generate", args)
        assert result.success
        assert any("incomplete" in w for w in result.warnings)

    def test_image_describe_confidence_cap(self, tool_executor):
        args = {
            "body_region": "arm",
            "observed_features": ["rash"],
            "suggested_differentials": ["dermatitis"],
            "confidence_level": "high",
            "disclaimer": "test",
        }
        result = tool_executor.execute("image_describe", args)
        assert result.success
        assert result.data["confidence_level"] == "medium"
        assert any("capped" in w for w in result.warnings)

    def test_image_describe_always_has_disclaimer(self, tool_executor):
        args = {
            "body_region": "arm",
            "observed_features": ["rash"],
            "suggested_differentials": ["dermatitis"],
            "confidence_level": "low",
            "disclaimer": "",
        }
        result = tool_executor.execute("image_describe", args)
        assert result.data["disclaimer"] == IMAGE_DISCLAIMER


class TestEmergencyICPC2Codes:
    def test_emergency_codes_exist(self):
        assert "K74" in EMERGENCY_ICPC2_CODES
        assert "K76" in EMERGENCY_ICPC2_CODES
        assert "A84" in EMERGENCY_ICPC2_CODES

    def test_all_codes_map_to_valid_levels(self):
        for code, level in EMERGENCY_ICPC2_CODES.items():
            assert level in ("red", "orange"), f"Code {code} maps to invalid level {level}"


class TestDangerousCombinations:
    def test_has_known_combinations(self):
        assert len(DANGEROUS_COMBINATIONS) >= 10

    def test_combination_structure(self):
        for combo in DANGEROUS_COMBINATIONS:
            assert "drugs" in combo
            assert "severity" in combo
            assert "description" in combo
            assert len(combo["drugs"]) == 2
