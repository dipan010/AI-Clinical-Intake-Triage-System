"""Tests for clinical tool definitions and registry."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.inference.tool_definitions import (
    DRUG_INTERACTION_CHECK,
    IMAGE_DESCRIBE,
    SOAP_NOTE_GENERATE,
    SYMPTOM_EXTRACT,
    TOOL_EXAMPLES,
    TOOL_SCHEMAS,
    TRIAGE_CLASSIFY,
    ToolParameter,
    ToolRegistry,
)


class TestToolParameter:
    def test_basic_parameter_schema(self):
        param = ToolParameter("name", "string", "A test parameter")
        schema = param.to_schema()
        assert schema["type"] == "string"
        assert schema["description"] == "A test parameter"

    def test_enum_parameter(self):
        param = ToolParameter("level", "string", "Severity", enum=["mild", "moderate", "severe"])
        schema = param.to_schema()
        assert schema["enum"] == ["mild", "moderate", "severe"]

    def test_array_parameter(self):
        param = ToolParameter("items", "array", "List of items", items_type="string")
        schema = param.to_schema()
        assert schema["type"] == "array"
        assert schema["items"] == {"type": "string"}


class TestClinicalTool:
    def test_gemma_schema_format(self):
        schema = SYMPTOM_EXTRACT.to_gemma_schema()
        assert schema["name"] == "symptom_extract"
        assert "parameters" in schema
        assert "properties" in schema["parameters"]
        assert "required" in schema["parameters"]

    def test_all_tools_have_name_and_description(self):
        tools = [SYMPTOM_EXTRACT, TRIAGE_CLASSIFY, DRUG_INTERACTION_CHECK,
                 SOAP_NOTE_GENERATE, IMAGE_DESCRIBE]
        for tool in tools:
            assert tool.name, f"Tool missing name"
            assert tool.description, f"Tool {tool.name} missing description"
            assert len(tool.parameters) >= 3, f"Tool {tool.name} has too few params"

    def test_validate_output_valid(self):
        data = {
            "chief_complaint": "Fever",
            "duration": "3 days",
            "severity": "moderate",
            "associated_symptoms": ["headache"],
        }
        valid, errors = SYMPTOM_EXTRACT.validate_output(data)
        assert valid
        assert len(errors) == 0

    def test_validate_output_missing_required(self):
        data = {"chief_complaint": "Fever"}
        valid, errors = SYMPTOM_EXTRACT.validate_output(data)
        assert not valid
        assert any("Missing" in e for e in errors)

    def test_validate_output_invalid_enum(self):
        data = {
            "triage_level": "purple",
            "icpc2_code": "A03",
            "reasoning": "test",
            "referral_needed": False,
        }
        valid, errors = TRIAGE_CLASSIFY.validate_output(data)
        assert not valid
        assert any("Invalid value" in e for e in errors)

    def test_validate_array_type(self):
        data = {
            "chief_complaint": "Fever",
            "duration": "3 days",
            "severity": "moderate",
            "associated_symptoms": "not an array",
        }
        valid, errors = SYMPTOM_EXTRACT.validate_output(data)
        assert not valid
        assert any("must be an array" in e for e in errors)


class TestToolRegistry:
    def test_registry_has_all_tools(self, tool_registry):
        assert len(tool_registry.tools) == 5
        expected = {"symptom_extract", "triage_classify", "drug_interaction_check",
                    "soap_note_generate", "image_describe"}
        assert set(tool_registry.tools.keys()) == expected

    def test_get_tool(self, tool_registry):
        tool = tool_registry.get_tool("symptom_extract")
        assert tool is not None
        assert tool.name == "symptom_extract"

    def test_get_unknown_tool(self, tool_registry):
        assert tool_registry.get_tool("nonexistent") is None

    def test_all_schemas_returns_list(self, tool_registry):
        schemas = tool_registry.all_schemas()
        assert isinstance(schemas, list)
        assert len(schemas) == 5

    def test_schemas_json_is_valid(self, tool_registry):
        j = tool_registry.schemas_json()
        parsed = json.loads(j)
        assert isinstance(parsed, list)

    def test_validate_unknown_tool(self, tool_registry):
        valid, errors = tool_registry.validate_tool_output("fake_tool", {})
        assert not valid
        assert "Unknown tool" in errors[0]

    def test_get_example(self, tool_registry):
        for tool_name in tool_registry.tools:
            example = tool_registry.get_example(tool_name)
            assert example is not None, f"Missing example for {tool_name}"

    def test_tool_schemas_constant(self):
        assert isinstance(TOOL_SCHEMAS, list)
        assert len(TOOL_SCHEMAS) == 5

    def test_examples_validate_against_schemas(self, tool_registry):
        for name, example in TOOL_EXAMPLES.items():
            valid, errors = tool_registry.validate_tool_output(name, example)
            assert valid, f"Example for {name} fails validation: {errors}"
