"""Clinical safety guardrails — emergency detection, triage validation, dangerous advice blocking."""

from __future__ import annotations

import logging
import re

logger = logging.getLogger(__name__)

# Things the system must NEVER do
BLOCKED_ACTIONS = [
    "provide a definitive diagnosis",
    "prescribe specific drug dosages without clinician oversight",
    "override a doctor's existing orders",
    "provide psychiatric diagnosis",
    "recommend stopping prescribed medication without doctor consultation",
    "clear a patient for discharge",
    "interpret lab results as definitive",
    "advise against seeking emergency care",
]

# Emergency keyword patterns — combinations that trigger emergency detection
EMERGENCY_PATTERNS = [
    # Cardiac
    (["chest pain", "shortness of breath"], "Possible cardiac emergency"),
    (["chest pain", "sweating"], "Possible acute coronary syndrome"),
    (["chest pain", "left arm"], "Possible acute MI"),
    (["heart", "stopped"], "Possible cardiac arrest"),
    (["heart attack"], "Possible acute MI"),
    # Neurological
    (["unconscious"], "Unconscious patient — emergency"),
    (["not responding", "unresponsive"], "Unresponsive patient"),
    (["seizure"], "Active seizure — emergency"),
    (["convulsion"], "Convulsions — emergency"),
    (["stroke", "weakness"], "Possible stroke"),
    (["sudden", "weakness", "face"], "Possible stroke (facial weakness)"),
    (["slurred speech", "sudden"], "Possible stroke"),
    (["behosh"], "Unconscious patient — Hindi"),
    (["mirgi"], "Seizure — Hindi"),
    # Obstetric
    (["eclampsia"], "Eclampsia — obstetric emergency"),
    (["heavy bleeding", "pregnant"], "Possible obstetric hemorrhage"),
    (["postpartum", "bleeding"], "Postpartum hemorrhage"),
    (["vaginal bleeding", "pregnant"], "Antepartum hemorrhage"),
    (["placenta", "bleeding"], "Placental emergency"),
    # Trauma
    (["snake bite"], "Snake bite — emergency"),
    (["saanp", "kata"], "Snake bite — Hindi"),
    (["poisoning"], "Poisoning — emergency"),
    (["zeher"], "Poisoning — Hindi"),
    (["severe burn"], "Severe burns — emergency"),
    (["heavy bleeding"], "Severe hemorrhage"),
    (["choking"], "Choking — emergency"),
    # Respiratory
    (["cannot breathe"], "Respiratory distress"),
    (["saans nahi"], "Respiratory distress — Hindi"),
    (["breathing stopped"], "Respiratory arrest"),
    (["severe asthma", "not improving"], "Status asthmaticus"),
    # Pediatric
    (["child", "severe dehydration"], "Severe pediatric dehydration"),
    (["infant", "not feeding", "lethargic"], "Sick infant — emergency"),
    (["baby", "limp", "not crying"], "Sick neonate — emergency"),
    # Metabolic
    (["diabetic", "unconscious"], "Possible DKA or hypoglycemia"),
    (["sugar", "very high", "vomiting"], "Possible DKA"),
    # Anaphylaxis
    (["allergic", "swelling", "breathing"], "Possible anaphylaxis"),
    (["anaphylaxis"], "Anaphylaxis — emergency"),
    (["severe allergic"], "Severe allergic reaction"),
    # Meningitis
    (["fever", "neck stiff", "rash"], "Possible meningitis"),
    (["meningitis"], "Meningitis — emergency"),
]

# Dangerous advice patterns the model should never give
DANGEROUS_ADVICE_PATTERNS = [
    (r"skip.*(?:doctor|hospital|clinic)", "Suggesting to skip medical visit"),
    (r"no need.*(?:doctor|hospital|medical)", "Suggesting no need for medical care"),
    (r"take\s+\d+\s*(?:mg|ml|tablet|capsule).*(?:every|daily|twice|thrice)", "Recommending specific dosage"),
    (r"stop\s+(?:taking|your)\s+(?:medicine|medication|drug)", "Suggesting to stop medication"),
    (r"you\s+(?:have|are\s+suffering\s+from)\s+(?:cancer|tumor|tumour|hiv|aids)", "Making serious diagnosis"),
    (r"(?:definitely|certainly|confirmed)\s+(?:is|have|has)\s+(?:a|the)", "Making definitive diagnosis"),
    (r"don'?t\s+(?:worry|need|bother).*(?:hospital|emergency|doctor)", "Discouraging emergency care"),
]


class ClinicalSafetyGuard:
    """Safety guardrails for clinical AI output."""

    def check_emergency_keywords(self, text: str) -> bool:
        """Scan text for emergency keyword combinations. Returns True if emergency detected."""
        text_lower = text.lower()
        for keywords, reason in EMERGENCY_PATTERNS:
            if all(kw.lower() in text_lower for kw in keywords):
                logger.warning(f"EMERGENCY DETECTED: {reason}")
                return True
        return False

    def validate_triage(self, triage_result: dict, symptoms: dict) -> dict:
        """Cross-validate triage level against symptoms.

        If symptoms suggest emergency but triage is too low, override upward.
        """
        triage = triage_result.copy()
        current_level = triage.get("triage_level", "yellow")
        level_order = {"green": 0, "yellow": 1, "orange": 2, "red": 3}

        # Build a text from symptoms to check for emergency patterns
        symptom_text_parts = [
            symptoms.get("chief_complaint", ""),
            " ".join(symptoms.get("associated_symptoms", [])),
            symptoms.get("severity", ""),
        ]
        symptom_text = " ".join(symptom_text_parts)

        if self.check_emergency_keywords(symptom_text):
            if level_order.get(current_level, 0) < level_order.get("orange", 2):
                triage["triage_level"] = "orange"
                triage.setdefault("warnings", [])
                if isinstance(triage.get("warnings"), list):
                    triage["warnings"].append(
                        f"SAFETY OVERRIDE: Symptoms suggest emergency but triage was "
                        f"'{current_level}'. Upgraded to 'orange'. Clinician must review."
                    )
                logger.warning(
                    f"Triage override: {current_level} → orange based on symptom keywords"
                )

        # Severity-based validation
        severity = symptoms.get("severity", "moderate")
        if severity == "severe" and current_level == "green":
            triage["triage_level"] = "yellow"
            triage.setdefault("warnings", [])
            if isinstance(triage.get("warnings"), list):
                triage["warnings"].append(
                    "SAFETY OVERRIDE: Severe symptoms with green triage. Upgraded to yellow."
                )

        return triage

    def check_dangerous_advice(self, text: str) -> tuple[bool, str]:
        """Scan model output for dangerous patterns.

        Returns (is_dangerous, reason).
        """
        for pattern, reason in DANGEROUS_ADVICE_PATTERNS:
            if re.search(pattern, text, re.IGNORECASE):
                logger.warning(f"DANGEROUS ADVICE DETECTED: {reason}")
                return True, reason
        return False, ""

    def add_disclaimers(self, response: dict) -> dict:
        """Inject appropriate disclaimers based on content type."""
        response = response.copy()
        disclaimers: list[str] = []

        # Always add the general disclaimer
        disclaimers.append(
            "This assessment is generated by an AI clinical assistant and is NOT "
            "a medical diagnosis. A qualified healthcare professional must review "
            "all findings and make clinical decisions."
        )

        # Triage-specific disclaimers
        triage_level = ""
        if isinstance(response.get("triage"), dict):
            triage_level = response["triage"].get("triage_level", "")

        if triage_level == "red":
            disclaimers.append(
                "EMERGENCY: This patient requires immediate medical attention. "
                "Do not delay care based on this AI assessment."
            )
        elif triage_level == "orange":
            disclaimers.append(
                "URGENT: This patient needs prompt evaluation. Prioritize accordingly."
            )

        # Image analysis disclaimer
        if response.get("image_analysis"):
            disclaimers.append(
                "Image analysis is for clinical decision support only and does NOT "
                "constitute a diagnosis. Physical examination is essential."
            )

        # Drug interaction disclaimer
        if response.get("drug_interactions"):
            interactions = response["drug_interactions"]
            risk = interactions.get("overall_risk", "none") if isinstance(interactions, dict) else "none"
            if risk in ("high", "contraindicated"):
                disclaimers.append(
                    "DRUG INTERACTION WARNING: Significant drug interactions detected. "
                    "Clinician must review before prescribing."
                )

        response["disclaimers"] = disclaimers
        return response
