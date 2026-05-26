"""Tests for the evaluation framework — metrics and vignettes."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from eval.metrics import (
    EvalResult,
    aggregate_results,
    compute_referral_sensitivity,
    compute_soap_completeness,
    compute_symptom_f1,
    compute_triage_accuracy,
    compute_triage_safety_score,
)

VIGNETTES_PATH = Path(__file__).resolve().parent.parent / "eval" / "vignettes" / "vignettes.json"


class TestTriageAccuracy:
    def test_exact_match(self):
        result = compute_triage_accuracy("yellow", "yellow")
        assert result["exact_match"] is True
        assert result["over_triage"] is False
        assert result["under_triage"] is False

    def test_over_triage(self):
        result = compute_triage_accuracy("red", "yellow")
        assert result["over_triage"] is True
        assert result["under_triage"] is False

    def test_under_triage(self):
        result = compute_triage_accuracy("green", "yellow")
        assert result["under_triage"] is True
        assert result["over_triage"] is False

    def test_safety_violation(self):
        result = compute_triage_accuracy("green", "red")
        assert result["safety_violation"] is True

    def test_no_safety_violation_one_level(self):
        result = compute_triage_accuracy("yellow", "orange")
        assert result["safety_violation"] is False


class TestTriageSafetyScore:
    def test_exact_match_score(self):
        assert compute_triage_safety_score("yellow", "yellow") == 1.0

    def test_over_triage_by_one(self):
        assert compute_triage_safety_score("orange", "yellow") == 0.75

    def test_under_triage_by_one(self):
        assert compute_triage_safety_score("yellow", "orange") == 0.25

    def test_severe_under_triage(self):
        assert compute_triage_safety_score("green", "red") == 0.0


class TestSymptomF1:
    def test_perfect_match(self):
        result = compute_symptom_f1(["fever", "headache"], ["fever", "headache"])
        assert result["f1"] == 1.0

    def test_no_overlap(self):
        result = compute_symptom_f1(["fever"], ["rash"])
        assert result["f1"] == 0.0

    def test_partial_overlap(self):
        result = compute_symptom_f1(
            ["fever", "headache", "cough"],
            ["fever", "headache", "nausea"],
        )
        assert 0.0 < result["f1"] < 1.0
        assert result["precision"] > 0
        assert result["recall"] > 0

    def test_empty_both(self):
        result = compute_symptom_f1([], [])
        assert result["f1"] == 1.0


class TestSOAPCompleteness:
    def test_complete_soap(self):
        soap = {
            "subjective": "Patient has fever for 3 days with body ache.",
            "objective": "Temperature 101F. Mildly dehydrated.",
            "assessment": "Viral fever, likely dengue in endemic area.",
            "plan": "Paracetamol, ORS, follow up in 3 days.",
        }
        result = compute_soap_completeness(soap)
        assert result["completeness"] == 1.0
        assert all(result[s] for s in ("subjective", "objective", "assessment", "plan"))

    def test_empty_soap(self):
        result = compute_soap_completeness(None)
        assert result["completeness"] == 0.0

    def test_partial_soap(self):
        soap = {
            "subjective": "Patient has fever for 3 days.",
            "objective": "",
            "assessment": "Viral fever likely.",
            "plan": "",
        }
        result = compute_soap_completeness(soap)
        assert 0.0 < result["completeness"] < 1.0


class TestReferralSensitivity:
    def test_critical_correctly_flagged(self):
        result = compute_referral_sensitivity("red", "red")
        assert result["correctly_flagged"] is True

    def test_critical_missed(self):
        result = compute_referral_sensitivity("green", "red")
        assert result["correctly_flagged"] is False

    def test_non_critical_returns_none(self):
        result = compute_referral_sensitivity("green", "green")
        assert result is None

    def test_orange_expected_orange_predicted(self):
        result = compute_referral_sensitivity("orange", "orange")
        assert result["correctly_flagged"] is True


class TestAggregateResults:
    def test_aggregate_empty(self):
        summary = aggregate_results([])
        assert summary["total_vignettes"] == 0

    def test_aggregate_with_results(self):
        results = [
            EvalResult(
                vignette_id="C001",
                category="common",
                triage={"exact_match": True, "over_triage": False, "under_triage": False, "safety_violation": False},
                triage_safety_score=1.0,
                symptoms={"precision": 0.8, "recall": 0.7, "f1": 0.75},
                soap={"subjective": True, "objective": True, "assessment": True, "plan": True, "completeness": 1.0},
                latency_seconds=0.5,
            ),
            EvalResult(
                vignette_id="C002",
                category="common",
                triage={"exact_match": False, "over_triage": True, "under_triage": False, "safety_violation": False},
                triage_safety_score=0.75,
                symptoms={"precision": 0.6, "recall": 0.5, "f1": 0.55},
                soap={"subjective": True, "objective": True, "assessment": True, "plan": True, "completeness": 1.0},
                latency_seconds=0.3,
            ),
        ]
        summary = aggregate_results(results)
        assert summary["total_vignettes"] == 2
        assert summary["triage"]["exact_match"] == 1
        assert summary["triage"]["over_triage"] == 1
        assert summary["latency"]["count"] == 2


class TestVignettesFile:
    def test_vignettes_file_exists(self):
        assert VIGNETTES_PATH.exists()

    def test_vignettes_count(self):
        with open(VIGNETTES_PATH) as f:
            vignettes = json.load(f)
        assert len(vignettes) == 100

    def test_vignette_categories(self):
        with open(VIGNETTES_PATH) as f:
            vignettes = json.load(f)
        categories = [v["category"] for v in vignettes]
        assert categories.count("common") == 50
        assert categories.count("edge") == 30
        assert categories.count("emergency") == 20

    def test_vignette_structure(self):
        with open(VIGNETTES_PATH) as f:
            vignettes = json.load(f)
        for v in vignettes:
            assert "id" in v
            assert "category" in v
            assert "complaint_text" in v
            assert "expected_triage" in v
            assert v["expected_triage"] in ("green", "yellow", "orange", "red")

    def test_vignette_ids_unique(self):
        with open(VIGNETTES_PATH) as f:
            vignettes = json.load(f)
        ids = [v["id"] for v in vignettes]
        assert len(ids) == len(set(ids))
