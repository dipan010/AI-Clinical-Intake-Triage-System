"""Tests for the Gemma inference engine (mock mode)."""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ["SVASTHYA_INFERENCE_MODE"] = "mock"

from src.config import InferenceMode
from src.inference.gemma_engine import (
    DEFAULT_MOCK,
    MOCK_RESPONSES,
    GemmaEngine,
    MockGemmaModel,
)
from src.inference.prompts import format_tool_call_for_gemma, parse_tool_call_from_gemma


class TestMockGemmaModel:
    def setup_method(self):
        self.mock = MockGemmaModel()

    def test_detect_fever(self):
        assert self.mock._detect_complaint_type("I have fever") == "fever"
        assert self.mock._detect_complaint_type("bukhar hai") == "fever"

    def test_detect_chest_pain(self):
        assert self.mock._detect_complaint_type("severe chest pain") == "chest_pain"

    def test_detect_default(self):
        assert self.mock._detect_complaint_type("xyzzy blorp") == "default"

    def test_generate_tool_response_fever(self):
        resp = self.mock.generate_tool_response("fever and body ache", "symptom_extract")
        assert "chief_complaint" in resp
        assert resp["severity"] in ("mild", "moderate", "severe")

    def test_generate_tool_response_image(self):
        resp = self.mock.generate_tool_response("rash on arm", "image_describe")
        assert "body_region" in resp
        assert "disclaimer" in resp

    def test_generate_tool_response_drug(self):
        resp = self.mock.generate_tool_response("anything", "drug_interaction_check")
        assert "overall_risk" in resp

    def test_generate_returns_tool_call_format(self):
        messages = [{"role": "user", "content": "I have fever for 3 days"}]
        result = self.mock.generate(messages)
        assert "<tool_call>" in result
        assert "</tool_call>" in result

    def test_tool_chain_ordering(self):
        """First call should be symptom_extract, second should be triage."""
        messages = [{"role": "user", "content": "I have fever"}]

        # First call — symptom_extract
        resp1 = self.mock.generate(messages)
        parsed1 = parse_tool_call_from_gemma(resp1)
        assert parsed1 is not None
        assert parsed1[0] == "symptom_extract"

        # Add assistant response and follow-up
        messages.append({"role": "assistant", "content": resp1})
        messages.append({"role": "user", "content": "Now classify triage"})

        # Second call — triage_classify
        resp2 = self.mock.generate(messages)
        parsed2 = parse_tool_call_from_gemma(resp2)
        assert parsed2 is not None
        assert parsed2[0] == "triage_classify"

    def test_extract_called_tools(self):
        tool_call = format_tool_call_for_gemma("symptom_extract", {"test": True})
        messages = [
            {"role": "user", "content": "fever"},
            {"role": "assistant", "content": tool_call},
        ]
        called = self.mock._extract_called_tools(messages)
        assert "symptom_extract" in called

    def test_all_complaint_types_have_responses(self):
        for complaint_type in MOCK_RESPONSES:
            for tool in ("symptom_extract", "triage_classify", "soap_note_generate"):
                resp = MOCK_RESPONSES[complaint_type].get(tool)
                assert resp is not None, f"Missing {tool} for {complaint_type}"


class TestGemmaEngine:
    def test_init_mock_mode(self, gemma_engine):
        assert gemma_engine.mode == InferenceMode.MOCK
        assert gemma_engine._loaded is True

    def test_health_check(self, gemma_engine):
        health = gemma_engine.health_check()
        assert health["status"] == "ok"
        assert health["mode"] == "mock"
        assert health["model_loaded"] is True

    def test_generate_returns_string(self, gemma_engine):
        messages = [{"role": "user", "content": "I have a cough"}]
        result = gemma_engine.generate(messages)
        assert isinstance(result, str)
        assert len(result) > 0

    def test_run_tool_chain_fever(self, gemma_engine):
        result = gemma_engine.run_tool_chain("Fever for 3 days with body ache")
        assert result["symptoms"] is not None
        assert result["triage"] is not None
        assert result["soap_note"] is not None
        assert "processing_time_seconds" in result

    def test_run_tool_chain_chest_pain_is_red(self, gemma_engine):
        result = gemma_engine.run_tool_chain("Severe chest pain radiating to left arm, sweating")
        assert result["triage"]["triage_level"] == "red"

    def test_run_tool_chain_with_medications(self, gemma_engine):
        result = gemma_engine.run_tool_chain(
            "Fever for 3 days",
            current_meds=["metformin 500mg"],
        )
        assert result["drug_interactions"] is not None

    def test_run_tool_chain_with_image(self, gemma_engine):
        result = gemma_engine.run_tool_chain(
            "Skin rash on arm",
            image_b64="fake_base64_data",
        )
        assert result["image_analysis"] is not None

    def test_run_tool_chain_processing_time(self, gemma_engine):
        result = gemma_engine.run_tool_chain("headache")
        assert result["processing_time_seconds"] >= 0
        assert result["processing_time_seconds"] < 10  # mock should be fast
