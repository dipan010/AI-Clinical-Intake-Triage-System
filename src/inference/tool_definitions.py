"""Clinical tool definitions with Gemma 4 function-calling JSON schemas."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any


@dataclass
class ToolParameter:
    """A single parameter in a tool schema."""
    name: str
    type: str
    description: str
    enum: list[str] | None = None
    required: bool = True
    items_type: str | None = None  # for array types

    def to_schema(self) -> dict:
        schema: dict[str, Any] = {
            "type": self.type,
            "description": self.description,
        }
        if self.enum:
            schema["enum"] = self.enum
        if self.type == "array" and self.items_type:
            schema["items"] = {"type": self.items_type}
        return schema


@dataclass
class ClinicalTool:
    """Base clinical tool with Gemma 4 schema generation and validation."""
    name: str
    description: str
    parameters: list[ToolParameter] = field(default_factory=list)

    def to_gemma_schema(self) -> dict:
        """Return the JSON schema in Gemma 4 function-calling format."""
        properties = {}
        required = []
        for p in self.parameters:
            properties[p.name] = p.to_schema()
            if p.required:
                required.append(p.name)

        return {
            "name": self.name,
            "description": self.description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required,
            },
        }

    def validate_output(self, data: dict) -> tuple[bool, list[str]]:
        """Validate that tool output conforms to schema. Returns (valid, errors)."""
        errors = []
        for p in self.parameters:
            if p.required and p.name not in data:
                errors.append(f"Missing required field: {p.name}")
            if p.name in data and p.enum and data[p.name] not in p.enum:
                errors.append(f"Invalid value for {p.name}: {data[p.name]}. Expected one of {p.enum}")
            if p.name in data and p.type == "array" and not isinstance(data[p.name], list):
                errors.append(f"Field {p.name} must be an array")
        return len(errors) == 0, errors


# ─── Tool 1: Symptom Extract ───────────────────────────────────────────────────

SYMPTOM_EXTRACT = ClinicalTool(
    name="symptom_extract",
    description="Extract structured symptom information from a patient's complaint. Always call this first.",
    parameters=[
        ToolParameter("chief_complaint", "string", "The main complaint in the patient's own words"),
        ToolParameter("duration", "string", "How long the symptoms have been present (e.g. '3 days', '1 week')"),
        ToolParameter("severity", "string", "Severity level of the primary symptom", enum=["mild", "moderate", "severe"]),
        ToolParameter("associated_symptoms", "array", "List of additional symptoms reported", items_type="string"),
        ToolParameter("vital_signs", "object", "Reported or observed vital signs (if any)", required=False),
    ],
)


# ─── Tool 2: Triage Classify ───────────────────────────────────────────────────

TRIAGE_CLASSIFY = ClinicalTool(
    name="triage_classify",
    description="Assign a triage level based on extracted symptoms. Call after symptom_extract.",
    parameters=[
        ToolParameter("triage_level", "string", "Urgency level for the patient", enum=["green", "yellow", "orange", "red"]),
        ToolParameter("icpc2_code", "string", "ICPC-2 classification code for the presentation"),
        ToolParameter("reasoning", "string", "Brief clinical reasoning for the triage level"),
        ToolParameter("referral_needed", "boolean", "Whether the patient needs referral to a higher centre"),
        ToolParameter("referral_specialty", "string", "Specialty for referral if needed", required=False),
    ],
)


# ─── Tool 3: Drug Interaction Check ────────────────────────────────────────────

DRUG_INTERACTION_CHECK = ClinicalTool(
    name="drug_interaction_check",
    description="Check for drug interactions between current medications and a proposed medication.",
    parameters=[
        ToolParameter("current_medications", "array", "List of medications the patient is currently taking", items_type="string"),
        ToolParameter("proposed_medication", "string", "Medication being considered"),
        ToolParameter("interactions", "array", "List of identified interactions", items_type="object"),
        ToolParameter("overall_risk", "string", "Overall interaction risk level", enum=["none", "low", "moderate", "high", "contraindicated"]),
        ToolParameter("recommendation", "string", "Clinical recommendation based on interactions"),
    ],
)


# ─── Tool 4: SOAP Note Generate ────────────────────────────────────────────────

SOAP_NOTE_GENERATE = ClinicalTool(
    name="soap_note_generate",
    description="Generate a structured SOAP note for the encounter.",
    parameters=[
        ToolParameter("subjective", "string", "Patient's subjective complaints and history"),
        ToolParameter("objective", "string", "Objective findings and observations"),
        ToolParameter("assessment", "string", "Clinical assessment and differential diagnosis"),
        ToolParameter("plan", "string", "Treatment plan and follow-up instructions"),
        ToolParameter("follow_up_days", "integer", "Recommended follow-up in days"),
    ],
)


# ─── Tool 5: Image Describe ────────────────────────────────────────────────────

IMAGE_DESCRIBE = ClinicalTool(
    name="image_describe",
    description="Describe clinical findings in a patient image. Always include a disclaimer.",
    parameters=[
        ToolParameter("body_region", "string", "Identified body region in the image"),
        ToolParameter("observed_features", "array", "List of observed clinical features", items_type="string"),
        ToolParameter("suggested_differentials", "array", "Possible differential diagnoses to consider", items_type="string"),
        ToolParameter("confidence_level", "string", "Confidence in the image analysis", enum=["low", "medium", "high"]),
        ToolParameter("disclaimer", "string", "Mandatory disclaimer about AI image analysis limitations"),
    ],
)


# ─── Example outputs ───────────────────────────────────────────────────────────

TOOL_EXAMPLES: dict[str, dict] = {
    "symptom_extract": {
        "chief_complaint": "Fever and body ache for 3 days",
        "duration": "3 days",
        "severity": "moderate",
        "associated_symptoms": ["headache", "loss of appetite", "fatigue"],
        "vital_signs": {"temperature": "101.2F", "pulse": "92bpm"},
    },
    "triage_classify": {
        "triage_level": "yellow",
        "icpc2_code": "A03",
        "reasoning": "Fever for 3 days with moderate severity suggests possible infection requiring evaluation but not immediately life-threatening.",
        "referral_needed": False,
    },
    "drug_interaction_check": {
        "current_medications": ["metformin 500mg", "amlodipine 5mg"],
        "proposed_medication": "ibuprofen 400mg",
        "interactions": [
            {
                "drug1": "metformin",
                "drug2": "ibuprofen",
                "severity": "moderate",
                "description": "NSAIDs may reduce renal function and increase metformin accumulation risk",
            }
        ],
        "overall_risk": "moderate",
        "recommendation": "Use paracetamol instead of ibuprofen for pain relief. If NSAID needed, monitor renal function.",
    },
    "soap_note_generate": {
        "subjective": "35-year-old male presents with fever and body ache for 3 days. Reports headache and loss of appetite. No cough or breathing difficulty.",
        "objective": "Temperature 101.2F, Pulse 92bpm. Patient appears mildly dehydrated. No rash. Throat mildly congested.",
        "assessment": "Likely viral fever (ICPC-2: A03). Differential includes dengue, malaria in endemic area. No danger signs currently.",
        "plan": "1. Paracetamol 500mg TDS for fever. 2. ORS for hydration. 3. CBC and peripheral smear if fever persists >5 days. 4. Return immediately if rash, bleeding, severe abdominal pain, or persistent vomiting.",
        "follow_up_days": 3,
    },
    "image_describe": {
        "body_region": "Left forearm, anterior surface",
        "observed_features": [
            "Erythematous papular rash",
            "Approximately 3cm diameter cluster",
            "Mild surrounding edema",
            "No vesicles or pustules visible",
        ],
        "suggested_differentials": ["Contact dermatitis", "Insect bite reaction", "Early fungal infection"],
        "confidence_level": "medium",
        "disclaimer": "AI image analysis is for clinical decision support only. It does NOT constitute a diagnosis. A qualified healthcare professional must examine the patient for definitive assessment.",
    },
}


# ─── Tool Registry ─────────────────────────────────────────────────────────────

class ToolRegistry:
    """Registry holding all clinical tools with serialization for Gemma 4."""

    def __init__(self) -> None:
        self.tools: dict[str, ClinicalTool] = {
            "symptom_extract": SYMPTOM_EXTRACT,
            "triage_classify": TRIAGE_CLASSIFY,
            "drug_interaction_check": DRUG_INTERACTION_CHECK,
            "soap_note_generate": SOAP_NOTE_GENERATE,
            "image_describe": IMAGE_DESCRIBE,
        }

    def get_tool(self, name: str) -> ClinicalTool | None:
        return self.tools.get(name)

    def all_schemas(self) -> list[dict]:
        """Return all tool schemas for injection into the system prompt."""
        return [tool.to_gemma_schema() for tool in self.tools.values()]

    def schemas_json(self) -> str:
        """Return all schemas as a formatted JSON string."""
        return json.dumps(self.all_schemas(), indent=2)

    def validate_tool_output(self, tool_name: str, data: dict) -> tuple[bool, list[str]]:
        """Validate output from a tool call."""
        tool = self.get_tool(tool_name)
        if tool is None:
            return False, [f"Unknown tool: {tool_name}"]
        return tool.validate_output(data)

    def get_example(self, tool_name: str) -> dict | None:
        """Return an example output for the given tool."""
        return TOOL_EXAMPLES.get(tool_name)


# Pre-built constant for prompt injection
TOOL_SCHEMAS = ToolRegistry().all_schemas()
