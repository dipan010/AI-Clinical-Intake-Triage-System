"""Confidence scoring for clinical intake results."""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)


class ConfidenceScorer:
    """Scores confidence of AI-generated clinical data so clinicians know when to double-check."""

    def score_extraction(self, symptoms: dict) -> float:
        """Score symptom extraction completeness (0.0–1.0)."""
        if not symptoms:
            return 0.0

        score = 0.0
        max_points = 5.0

        # Chief complaint present and substantive
        cc = symptoms.get("chief_complaint", "")
        if cc and len(cc) > 5:
            score += 1.0
        elif cc:
            score += 0.5

        # Duration specified
        duration = symptoms.get("duration", "")
        if duration and duration != "unknown":
            score += 1.0
        elif duration:
            score += 0.3

        # Severity specified
        severity = symptoms.get("severity", "")
        if severity in ("mild", "moderate", "severe"):
            score += 1.0

        # Associated symptoms (more = more complete)
        associated = symptoms.get("associated_symptoms", [])
        if len(associated) >= 3:
            score += 1.0
        elif len(associated) >= 1:
            score += 0.5

        # Vital signs present
        vitals = symptoms.get("vital_signs", {})
        if vitals and len(vitals) > 0:
            score += 1.0
        else:
            score += 0.2  # vitals often not available from complaint alone

        return round(min(score / max_points, 1.0), 2)

    def score_triage(self, triage: dict) -> float:
        """Score triage classification quality (0.0–1.0)."""
        if not triage:
            return 0.0

        score = 0.0
        max_points = 4.0

        # Triage level is valid
        level = triage.get("triage_level", "")
        if level in ("green", "yellow", "orange", "red"):
            score += 1.0

        # ICPC-2 code present and looks valid
        icpc2 = triage.get("icpc2_code", "")
        if icpc2 and len(icpc2) >= 2:
            score += 1.0

        # Reasoning is detailed (>30 chars)
        reasoning = triage.get("reasoning", "")
        if len(reasoning) > 50:
            score += 1.0
        elif len(reasoning) > 20:
            score += 0.5

        # Referral decision made
        if "referral_needed" in triage:
            score += 1.0

        return round(min(score / max_points, 1.0), 2)

    def score_soap(self, soap: dict) -> float:
        """Score SOAP note completeness (0.0–1.0)."""
        if not soap:
            return 0.0

        score = 0.0
        sections = ["subjective", "objective", "assessment", "plan"]

        for section in sections:
            value = soap.get(section, "")
            if len(value) > 30:
                score += 1.0
            elif len(value) > 10:
                score += 0.5

        return round(score / len(sections), 2)

    def score_overall(self, intake_result: dict) -> float:
        """Weighted average confidence score for the full intake result."""
        if not intake_result:
            return 0.0

        weights = {
            "extraction": 0.25,
            "triage": 0.35,  # triage is the most critical
            "soap": 0.25,
            "completeness": 0.15,
        }

        extraction_score = self.score_extraction(intake_result.get("symptoms", {}))
        triage_score = self.score_triage(intake_result.get("triage", {}))
        soap_score = self.score_soap(intake_result.get("soap_note", {}))

        # Completeness: are all expected sections present?
        completeness = 0.0
        if intake_result.get("symptoms"):
            completeness += 0.5
        if intake_result.get("triage"):
            completeness += 0.3
        if intake_result.get("soap_note"):
            completeness += 0.2

        overall = (
            extraction_score * weights["extraction"]
            + triage_score * weights["triage"]
            + soap_score * weights["soap"]
            + completeness * weights["completeness"]
        )
        return round(min(overall, 1.0), 2)

    def should_flag_for_review(self, score: float) -> bool:
        """Returns True if confidence is below threshold, indicating clinician should double-check."""
        return score < 0.6
