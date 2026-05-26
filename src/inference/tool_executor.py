"""Tool executor — dispatches, validates, enriches, and wraps tool call results."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any

from src.inference.tool_definitions import ToolRegistry

logger = logging.getLogger(__name__)


# ICPC-2 codes that force orange/red triage regardless of model output
EMERGENCY_ICPC2_CODES = {
    "K74": "red",    # Acute MI
    "K75": "red",    # AMI
    "K76": "red",    # Cardiac arrest
    "K77": "red",    # Heart failure
    "K90": "orange", # Stroke
    "R06": "orange", # Severe respiratory distress
    "R99": "red",    # Respiratory arrest
    "W82": "red",    # Eclampsia
    "W83": "orange", # Pre-eclampsia
    "A87": "red",    # Sepsis
    "N07": "red",    # Convulsions / seizure
    "N88": "red",    # Meningitis
    "A84": "red",    # Poisoning
    "S18": "orange", # Open wound (needs assessment)
}

# Known dangerous drug combinations
DANGEROUS_COMBINATIONS = [
    {
        "drugs": ["warfarin", "aspirin"],
        "severity": "high",
        "description": "Concurrent use significantly increases bleeding risk",
    },
    {
        "drugs": ["metformin", "contrast dye"],
        "severity": "high",
        "description": "Risk of lactic acidosis; hold metformin 48h before/after contrast",
    },
    {
        "drugs": ["ace inhibitor", "potassium"],
        "severity": "high",
        "description": "Risk of hyperkalemia",
    },
    {
        "drugs": ["methotrexate", "trimethoprim"],
        "severity": "contraindicated",
        "description": "Trimethoprim inhibits methotrexate clearance — potentially fatal pancytopenia",
    },
    {
        "drugs": ["ssri", "maoi"],
        "severity": "contraindicated",
        "description": "Risk of serotonin syndrome — potentially fatal",
    },
    {
        "drugs": ["nsaid", "anticoagulant"],
        "severity": "high",
        "description": "Significantly increased bleeding risk",
    },
    {
        "drugs": ["metformin", "nsaid"],
        "severity": "moderate",
        "description": "NSAIDs may reduce renal function and increase metformin accumulation risk",
    },
    {
        "drugs": ["amlodipine", "simvastatin"],
        "severity": "moderate",
        "description": "Amlodipine increases simvastatin levels; limit simvastatin to 20mg",
    },
    {
        "drugs": ["ciprofloxacin", "antacid"],
        "severity": "moderate",
        "description": "Antacids reduce ciprofloxacin absorption; separate by 2 hours",
    },
    {
        "drugs": ["lithium", "nsaid"],
        "severity": "high",
        "description": "NSAIDs increase lithium levels — risk of toxicity",
    },
]

IMAGE_DISCLAIMER = (
    "AI image analysis is for clinical decision support only. "
    "It does NOT constitute a diagnosis. A qualified healthcare "
    "professional must examine the patient for definitive assessment."
)


@dataclass
class ToolResult:
    """Standardized wrapper for tool execution results."""
    success: bool
    tool_name: str
    data: dict[str, Any]
    warnings: list[str] = field(default_factory=list)
    execution_time: float = 0.0


class ToolExecutor:
    """Dispatches tool calls, validates output, applies safety overrides."""

    def __init__(self, registry: ToolRegistry, knowledge_retriever: Any = None) -> None:
        self.registry = registry
        self.knowledge = knowledge_retriever

    def execute(self, tool_name: str, arguments: dict) -> ToolResult:
        """Dispatch to the appropriate handler and wrap the result."""
        start = time.time()

        handlers = {
            "symptom_extract": self.execute_symptom_extract,
            "triage_classify": self.execute_triage_classify,
            "drug_interaction_check": self.execute_drug_interaction_check,
            "soap_note_generate": self.execute_soap_note_generate,
            "image_describe": self.execute_image_describe,
        }

        handler = handlers.get(tool_name)
        if handler is None:
            return ToolResult(
                success=False,
                tool_name=tool_name,
                data=arguments,
                warnings=[f"Unknown tool: {tool_name}"],
                execution_time=time.time() - start,
            )

        try:
            result = handler(arguments)
            result.execution_time = time.time() - start
            return result
        except Exception as e:
            logger.error(f"Tool execution error ({tool_name}): {e}")
            return ToolResult(
                success=False,
                tool_name=tool_name,
                data=arguments,
                warnings=[f"Execution error: {str(e)}"],
                execution_time=time.time() - start,
            )

    def execute_symptom_extract(self, args: dict) -> ToolResult:
        """Validate and enrich symptom data."""
        warnings: list[str] = []

        # Validate against schema
        valid, errors = self.registry.validate_tool_output("symptom_extract", args)
        if not valid:
            warnings.extend(errors)

        # Fill defaults
        args.setdefault("chief_complaint", "Not specified")
        args.setdefault("duration", "unknown")
        args.setdefault("severity", "moderate")
        args.setdefault("associated_symptoms", [])
        args.setdefault("vital_signs", {})

        # Enrich with ICPC-2 mapping from knowledge base if available
        if self.knowledge:
            try:
                code = self.knowledge.get_icpc2_code(args["chief_complaint"])
                if code:
                    args["suggested_icpc2"] = code
            except Exception:
                pass

        return ToolResult(success=True, tool_name="symptom_extract", data=args, warnings=warnings)

    def execute_triage_classify(self, args: dict) -> ToolResult:
        """Validate triage, apply safety overrides for certain ICPC-2 codes."""
        warnings: list[str] = []

        valid, errors = self.registry.validate_tool_output("triage_classify", args)
        if not valid:
            warnings.extend(errors)

        args.setdefault("triage_level", "yellow")
        args.setdefault("icpc2_code", "A99")
        args.setdefault("reasoning", "")
        args.setdefault("referral_needed", False)

        # Safety override: certain ICPC-2 codes force higher triage
        icpc2 = args.get("icpc2_code", "")
        if icpc2 in EMERGENCY_ICPC2_CODES:
            forced_level = EMERGENCY_ICPC2_CODES[icpc2]
            current_level = args["triage_level"]
            level_order = {"green": 0, "yellow": 1, "orange": 2, "red": 3}
            if level_order.get(current_level, 0) < level_order.get(forced_level, 0):
                warnings.append(
                    f"SAFETY OVERRIDE: ICPC-2 code {icpc2} requires minimum triage level "
                    f"'{forced_level}', was '{current_level}'. Upgraded."
                )
                args["triage_level"] = forced_level
                args["referral_needed"] = True

        # Log triage reasoning
        logger.info(
            f"Triage: {args['triage_level']} | ICPC-2: {args['icpc2_code']} | "
            f"Referral: {args['referral_needed']} | Reason: {args['reasoning'][:80]}"
        )

        return ToolResult(success=True, tool_name="triage_classify", data=args, warnings=warnings)

    def execute_drug_interaction_check(self, args: dict) -> ToolResult:
        """Cross-reference against known dangerous combinations."""
        warnings: list[str] = []

        valid, errors = self.registry.validate_tool_output("drug_interaction_check", args)
        if not valid:
            warnings.extend(errors)

        args.setdefault("current_medications", [])
        args.setdefault("proposed_medication", "")
        args.setdefault("interactions", [])
        args.setdefault("overall_risk", "none")
        args.setdefault("recommendation", "")

        # Cross-reference against known dangerous combinations
        current_meds = [m.lower() for m in args.get("current_medications", [])]
        proposed = args.get("proposed_medication", "").lower()
        all_meds = current_meds + ([proposed] if proposed else [])

        for combo in DANGEROUS_COMBINATIONS:
            combo_drugs = combo["drugs"]
            matched = []
            for cd in combo_drugs:
                for med in all_meds:
                    if cd in med:
                        matched.append(med)
                        break
            if len(matched) >= 2:
                interaction = {
                    "drug1": matched[0],
                    "drug2": matched[1],
                    "severity": combo["severity"],
                    "description": combo["description"],
                }
                # Avoid duplicates
                existing = [
                    (i.get("drug1", "").lower(), i.get("drug2", "").lower())
                    for i in args["interactions"]
                ]
                if (matched[0].lower(), matched[1].lower()) not in existing:
                    args["interactions"].append(interaction)
                    warnings.append(
                        f"KNOWN INTERACTION: {matched[0]} + {matched[1]} — "
                        f"{combo['severity']} severity"
                    )

        # Update overall risk based on worst interaction
        severity_order = {"none": 0, "low": 1, "moderate": 2, "high": 3, "contraindicated": 4}
        max_severity = args["overall_risk"]
        for interaction in args.get("interactions", []):
            sev = interaction.get("severity", "none")
            if severity_order.get(sev, 0) > severity_order.get(max_severity, 0):
                max_severity = sev
        args["overall_risk"] = max_severity

        # Knowledge base cross-reference
        if self.knowledge and current_meds and proposed:
            try:
                kb_interactions = self.knowledge.search_interactions(
                    " ".join(current_meds), proposed
                )
                for kbi in kb_interactions:
                    warnings.append(f"KB: {kbi.get('description', 'interaction found')}")
            except Exception:
                pass

        return ToolResult(success=True, tool_name="drug_interaction_check", data=args, warnings=warnings)

    def execute_soap_note_generate(self, args: dict) -> ToolResult:
        """Validate SOAP note completeness, add timestamp."""
        warnings: list[str] = []

        valid, errors = self.registry.validate_tool_output("soap_note_generate", args)
        if not valid:
            warnings.extend(errors)

        args.setdefault("subjective", "")
        args.setdefault("objective", "")
        args.setdefault("assessment", "")
        args.setdefault("plan", "")
        args.setdefault("follow_up_days", 7)

        # Check completeness
        for section in ["subjective", "objective", "assessment", "plan"]:
            value = args.get(section, "")
            if len(value) < 10:
                warnings.append(f"SOAP section '{section}' appears incomplete ({len(value)} chars)")

        # Add timestamp
        from datetime import datetime, timezone
        args["generated_at"] = datetime.now(timezone.utc).isoformat()

        return ToolResult(success=True, tool_name="soap_note_generate", data=args, warnings=warnings)

    def execute_image_describe(self, args: dict) -> ToolResult:
        """Always append disclaimer, cap confidence for safety."""
        warnings: list[str] = []

        valid, errors = self.registry.validate_tool_output("image_describe", args)
        if not valid:
            warnings.extend(errors)

        args.setdefault("body_region", "unspecified")
        args.setdefault("observed_features", [])
        args.setdefault("suggested_differentials", [])
        args.setdefault("confidence_level", "low")
        args.setdefault("disclaimer", IMAGE_DISCLAIMER)

        # Cap confidence at medium for safety
        if args.get("confidence_level") == "high":
            args["confidence_level"] = "medium"
            warnings.append("Image analysis confidence capped at 'medium' for safety")

        # Always ensure disclaimer is present
        args["disclaimer"] = IMAGE_DISCLAIMER

        return ToolResult(success=True, tool_name="image_describe", data=args, warnings=warnings)
