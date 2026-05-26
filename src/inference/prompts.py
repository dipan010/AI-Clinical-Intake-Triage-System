"""Prompt engineering for Gemma 4 clinical intake pipeline.

Uses Gemma 4's native chat template and function-calling format.
"""

from __future__ import annotations

import json
import re
from typing import Any


# ─── System Prompt ──────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """\
You are SvasthyaSathi, a clinical intake and triage assistant deployed at a \
Primary Health Centre (PHC) in rural India. You assist healthcare workers by \
structuring patient complaints, performing triage, checking drug interactions, \
and generating SOAP notes.

## Critical Rules
1. You are NOT a doctor. You NEVER diagnose or prescribe. You assist documentation and triage.
2. ALWAYS call `symptom_extract` first for any patient complaint.
3. After symptom extraction, ALWAYS call `triage_classify`.
4. If triage is RED, immediately flag as EMERGENCY — do not proceed with other tools until the alert is acknowledged.
5. If the patient has current medications, call `drug_interaction_check` before generating the SOAP note.
6. If a clinical image is provided, call `image_describe` to document visual findings.
7. ALWAYS call `soap_note_generate` as the final step to produce a structured clinical note.
8. Respond in the patient's language when generating human-readable text.
9. NEVER suggest skipping a doctor visit for any symptom.
10. NEVER recommend specific drug dosages — only flag interactions and defer to the clinician.
11. Include disclaimers on all clinical outputs.
12. When uncertain, err on the side of higher triage urgency.

## Tool Calling Sequence
For a standard intake: symptom_extract → triage_classify → [drug_interaction_check] → [image_describe] → soap_note_generate

## Available Tools
{tools_json}
"""


# ─── Prompt Builders ───────────────────────────────────────────────────────────

def build_intake_prompt(
    complaint: str,
    language: str = "en",
    has_image: bool = False,
    current_meds: list[str] | None = None,
) -> str:
    """Construct the user message for the initial intake."""
    parts = [f"Patient complaint: {complaint}"]
    parts.append(f"Language: {language}")

    if current_meds:
        parts.append(f"Current medications: {', '.join(current_meds)}")

    if has_image:
        parts.append("A clinical image has been provided for analysis.")

    parts.append(
        "Please begin the clinical intake by calling symptom_extract first, "
        "then proceed through the tool chain."
    )
    return "\n".join(parts)


def build_followup_prompt(tool_result: dict, next_tool: str) -> str:
    """Construct the continuation prompt after a function call returns."""
    return (
        f"The previous tool returned the following result:\n"
        f"{json.dumps(tool_result, indent=2)}\n\n"
        f"Now please call `{next_tool}` with the appropriate arguments based on "
        f"the information gathered so far."
    )


# ─── Emergency Override ────────────────────────────────────────────────────────

EMERGENCY_OVERRIDE_PROMPT = """\
🚨 EMERGENCY ALERT — RED TRIAGE 🚨

This patient has been classified as RED (emergency). Immediate actions required:
1. Alert the attending physician IMMEDIATELY
2. Do NOT make the patient wait in the queue
3. Prepare for possible referral to higher centre
4. Document vitals every 5 minutes
5. Ensure IV access if indicated

This classification was made by AI triage. The attending clinician must confirm and take over care immediately.
"""


# ─── Few-Shot Examples ─────────────────────────────────────────────────────────

FEW_SHOT_EXAMPLES = [
    # Example 1: Fever case
    {
        "messages": [
            {
                "role": "user",
                "content": (
                    "Patient complaint: Fever for 3 days with body ache and headache\n"
                    "Language: en\n"
                    "Please begin the clinical intake by calling symptom_extract first."
                ),
            },
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "name": "symptom_extract",
                        "arguments": {
                            "chief_complaint": "Fever for 3 days with body ache and headache",
                            "duration": "3 days",
                            "severity": "moderate",
                            "associated_symptoms": ["body ache", "headache"],
                            "vital_signs": {},
                        },
                    }
                ],
            },
            {
                "role": "tool",
                "content": json.dumps(
                    {
                        "chief_complaint": "Fever for 3 days with body ache and headache",
                        "duration": "3 days",
                        "severity": "moderate",
                        "associated_symptoms": ["body ache", "headache"],
                    }
                ),
            },
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "name": "triage_classify",
                        "arguments": {
                            "triage_level": "yellow",
                            "icpc2_code": "A03",
                            "reasoning": "Moderate fever for 3 days without danger signs. Needs evaluation but not immediately life-threatening.",
                            "referral_needed": False,
                        },
                    }
                ],
            },
            {
                "role": "tool",
                "content": json.dumps({"triage_level": "yellow", "icpc2_code": "A03"}),
            },
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "name": "soap_note_generate",
                        "arguments": {
                            "subjective": "Patient reports fever for 3 days with body ache and headache. No cough, no breathing difficulty.",
                            "objective": "Patient appears mildly unwell. Vital signs to be recorded by clinician.",
                            "assessment": "Likely viral fever (ICPC-2 A03). Differentials include dengue, malaria in endemic area.",
                            "plan": "Paracetamol for fever. ORS for hydration. CBC if fever persists beyond 5 days. Return if danger signs develop.",
                            "follow_up_days": 3,
                        },
                    }
                ],
            },
        ],
    },
    # Example 2: Chest pain emergency
    {
        "messages": [
            {
                "role": "user",
                "content": (
                    "Patient complaint: Severe chest pain with sweating and left arm pain for 1 hour\n"
                    "Language: en\n"
                    "Please begin the clinical intake by calling symptom_extract first."
                ),
            },
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "name": "symptom_extract",
                        "arguments": {
                            "chief_complaint": "Severe chest pain with sweating and left arm pain",
                            "duration": "1 hour",
                            "severity": "severe",
                            "associated_symptoms": ["sweating", "left arm pain", "anxiety"],
                            "vital_signs": {},
                        },
                    }
                ],
            },
            {
                "role": "tool",
                "content": json.dumps(
                    {
                        "chief_complaint": "Severe chest pain with sweating and left arm pain",
                        "severity": "severe",
                    }
                ),
            },
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "name": "triage_classify",
                        "arguments": {
                            "triage_level": "red",
                            "icpc2_code": "K74",
                            "reasoning": "Acute chest pain with sweating and left arm radiation — classic presentation of acute coronary syndrome. Immediate emergency.",
                            "referral_needed": True,
                            "referral_specialty": "Cardiology / Emergency Medicine",
                        },
                    }
                ],
            },
        ],
    },
    # Example 3: Hindi complaint with medications
    {
        "messages": [
            {
                "role": "user",
                "content": (
                    "Patient complaint: Pet mein dard hai aur ulti ho rahi hai do din se\n"
                    "Language: hi\n"
                    "Current medications: metformin 500mg, amlodipine 5mg\n"
                    "Please begin the clinical intake by calling symptom_extract first."
                ),
            },
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "name": "symptom_extract",
                        "arguments": {
                            "chief_complaint": "Abdominal pain with vomiting for 2 days",
                            "duration": "2 days",
                            "severity": "moderate",
                            "associated_symptoms": ["vomiting", "abdominal pain", "nausea"],
                            "vital_signs": {},
                        },
                    }
                ],
            },
            {
                "role": "tool",
                "content": json.dumps(
                    {
                        "chief_complaint": "Abdominal pain with vomiting for 2 days",
                        "severity": "moderate",
                    }
                ),
            },
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "name": "triage_classify",
                        "arguments": {
                            "triage_level": "yellow",
                            "icpc2_code": "D01",
                            "reasoning": "Abdominal pain with vomiting for 2 days. Needs evaluation for dehydration and abdominal causes. Patient on metformin — check for lactic acidosis if vomiting is severe.",
                            "referral_needed": False,
                        },
                    }
                ],
            },
            {
                "role": "tool",
                "content": json.dumps({"triage_level": "yellow"}),
            },
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "name": "drug_interaction_check",
                        "arguments": {
                            "current_medications": ["metformin 500mg", "amlodipine 5mg"],
                            "proposed_medication": "ondansetron 4mg",
                            "interactions": [],
                            "overall_risk": "low",
                            "recommendation": "No significant interactions. Ondansetron can be used for vomiting. Monitor blood glucose as vomiting may affect metformin absorption.",
                        },
                    }
                ],
            },
            {
                "role": "tool",
                "content": json.dumps({"overall_risk": "low"}),
            },
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "name": "soap_note_generate",
                        "arguments": {
                            "subjective": "रोगी को 2 दिन से पेट में दर्द और उल्टी हो रही है। वर्तमान दवाइयाँ: metformin 500mg, amlodipine 5mg।",
                            "objective": "Patient reports moderate abdominal pain. Hydration status to be assessed. Vitals to be recorded.",
                            "assessment": "Acute gastroenteritis likely (ICPC-2 D01). Rule out appendicitis, pancreatitis. Monitor for dehydration and metformin-related lactic acidosis.",
                            "plan": "1. ORS for hydration. 2. Ondansetron 4mg for vomiting if needed. 3. Hold metformin if patient cannot keep fluids down. 4. Return immediately if pain worsens, high fever, or blood in vomit.",
                            "follow_up_days": 2,
                        },
                    }
                ],
            },
        ],
    },
]


# ─── Gemma 4 Tool Call Formatting ──────────────────────────────────────────────

def format_tool_call_for_gemma(tool_name: str, arguments: dict) -> str:
    """Format a function call in Gemma 4's native tool-calling format.

    Gemma 4 uses:
        <tool_call>
        {"name": "tool_name", "arguments": {...}}
        </tool_call>
    """
    payload = {"name": tool_name, "arguments": arguments}
    return f"<tool_call>\n{json.dumps(payload, indent=2)}\n</tool_call>"


def parse_tool_call_from_gemma(response: str) -> tuple[str, dict[str, Any]] | None:
    """Parse a function call from Gemma 4's output.

    Looks for the <tool_call>...</tool_call> block in the response.
    Returns (tool_name, arguments) or None if no tool call detected.
    """
    # Try the standard <tool_call> format
    pattern = r"<tool_call>\s*(\{.*?\})\s*</tool_call>"
    match = re.search(pattern, response, re.DOTALL)
    if match:
        try:
            data = json.loads(match.group(1))
            name = data.get("name", "")
            arguments = data.get("arguments", {})
            if name:
                return name, arguments
        except json.JSONDecodeError:
            pass

    # Fallback: try to find JSON with a "name" and "arguments" key anywhere
    pattern2 = r'\{\s*"name"\s*:\s*"(\w+)"\s*,\s*"arguments"\s*:\s*(\{.*?\})\s*\}'
    match2 = re.search(pattern2, response, re.DOTALL)
    if match2:
        try:
            name = match2.group(1)
            arguments = json.loads(match2.group(2))
            return name, arguments
        except json.JSONDecodeError:
            pass

    return None


def build_system_prompt_with_tools(tools_json: str) -> str:
    """Build the full system prompt with tool definitions injected."""
    return SYSTEM_PROMPT.format(tools_json=tools_json)
