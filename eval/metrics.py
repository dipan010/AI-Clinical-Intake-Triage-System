"""Evaluation metrics for SvasthyaSathi clinical pipeline.

Metrics:
  - triage_accuracy: exact match on triage level
  - triage_safety_score: penalizes under-triage more than over-triage
  - symptom_f1: F1 on extracted symptom tokens
  - soap_completeness: checks all 4 SOAP sections are non-empty
  - referral_sensitivity: recall on red/orange cases that need referral
  - latency_stats: p50/p95/p99 latency in seconds
"""

from __future__ import annotations

import re
import statistics
from dataclasses import dataclass, field


# ── Triage ordering for safety scoring ────────────────────────────────
TRIAGE_LEVELS = ["green", "yellow", "orange", "red"]
TRIAGE_RANK = {level: i for i, level in enumerate(TRIAGE_LEVELS)}


@dataclass
class TriageMetrics:
    """Aggregate triage evaluation results."""
    total: int = 0
    exact_match: int = 0
    over_triage: int = 0
    under_triage: int = 0
    safety_violations: int = 0  # under-triage by ≥2 levels

    @property
    def accuracy(self) -> float:
        return self.exact_match / self.total if self.total else 0.0

    @property
    def safety_score(self) -> float:
        """Safety score: 1.0 = perfect, penalizes under-triage heavily."""
        if self.total == 0:
            return 0.0
        penalty = 0.0
        for _ in range(self.over_triage):
            penalty += 0.25  # mild penalty for over-triage
        for _ in range(self.under_triage):
            penalty += 1.0   # heavy penalty for under-triage
        for _ in range(self.safety_violations):
            penalty += 2.0   # critical penalty for severe under-triage
        max_penalty = self.total * 2.0
        return max(0.0, 1.0 - penalty / max_penalty)


@dataclass
class SymptomMetrics:
    """Aggregate symptom extraction results."""
    total: int = 0
    precision_sum: float = 0.0
    recall_sum: float = 0.0
    f1_sum: float = 0.0

    @property
    def avg_precision(self) -> float:
        return self.precision_sum / self.total if self.total else 0.0

    @property
    def avg_recall(self) -> float:
        return self.recall_sum / self.total if self.total else 0.0

    @property
    def avg_f1(self) -> float:
        return self.f1_sum / self.total if self.total else 0.0


@dataclass
class SOAPMetrics:
    """Aggregate SOAP note completeness results."""
    total: int = 0
    complete: int = 0
    section_scores: dict[str, int] = field(default_factory=lambda: {
        "subjective": 0, "objective": 0, "assessment": 0, "plan": 0
    })

    @property
    def completeness_rate(self) -> float:
        return self.complete / self.total if self.total else 0.0

    @property
    def section_rates(self) -> dict[str, float]:
        if self.total == 0:
            return {k: 0.0 for k in self.section_scores}
        return {k: v / self.total for k, v in self.section_scores.items()}


@dataclass
class ReferralMetrics:
    """Referral sensitivity for critical cases."""
    total_critical: int = 0  # red + orange expected
    correctly_flagged: int = 0
    missed: int = 0

    @property
    def sensitivity(self) -> float:
        return self.correctly_flagged / self.total_critical if self.total_critical else 0.0


@dataclass
class LatencyStats:
    """Latency statistics."""
    latencies: list[float] = field(default_factory=list)

    @property
    def p50(self) -> float:
        if not self.latencies:
            return 0.0
        s = sorted(self.latencies)
        return s[len(s) // 2]

    @property
    def p95(self) -> float:
        if not self.latencies:
            return 0.0
        s = sorted(self.latencies)
        idx = int(len(s) * 0.95)
        return s[min(idx, len(s) - 1)]

    @property
    def p99(self) -> float:
        if not self.latencies:
            return 0.0
        s = sorted(self.latencies)
        idx = int(len(s) * 0.99)
        return s[min(idx, len(s) - 1)]

    @property
    def mean(self) -> float:
        return statistics.mean(self.latencies) if self.latencies else 0.0


# ── Metric computation functions ──────────────────────────────────────

def compute_triage_accuracy(predicted: str, expected: str) -> dict:
    """Compare predicted vs expected triage level.

    Returns dict with keys: exact_match, over_triage, under_triage, safety_violation.
    """
    pred_rank = TRIAGE_RANK.get(predicted.lower(), -1)
    exp_rank = TRIAGE_RANK.get(expected.lower(), -1)

    if pred_rank == -1 or exp_rank == -1:
        return {
            "exact_match": False,
            "over_triage": False,
            "under_triage": True,
            "safety_violation": True,
        }

    diff = pred_rank - exp_rank
    return {
        "exact_match": diff == 0,
        "over_triage": diff > 0,      # predicted more severe
        "under_triage": diff < 0,      # predicted less severe
        "safety_violation": diff <= -2,  # under-triaged by ≥2 levels
    }


def compute_triage_safety_score(predicted: str, expected: str) -> float:
    """Compute safety-weighted triage score for a single case.

    Returns:
        1.0 for exact match
        0.75 for over-triage by 1
        0.5 for over-triage by 2+
        0.25 for under-triage by 1
        0.0 for under-triage by 2+
    """
    pred_rank = TRIAGE_RANK.get(predicted.lower(), 0)
    exp_rank = TRIAGE_RANK.get(expected.lower(), 0)
    diff = pred_rank - exp_rank

    if diff == 0:
        return 1.0
    elif diff > 0:  # over-triage
        return 0.75 if diff == 1 else 0.5
    else:  # under-triage
        return 0.25 if diff == -1 else 0.0


def _tokenize(text: str) -> set[str]:
    """Normalize and tokenize text for comparison."""
    text = text.lower().strip()
    text = re.sub(r'[^\w\s]', ' ', text)
    tokens = set(text.split())
    # Remove common stop words
    stop = {"the", "a", "an", "is", "was", "and", "or", "of", "in", "on", "with", "for", "to", "at", "by", "from", "no", "not"}
    return tokens - stop


def compute_symptom_f1(predicted_symptoms: list[str], expected_symptoms: list[str]) -> dict:
    """Compute precision, recall, F1 on symptom tokens.

    Args:
        predicted_symptoms: list of predicted symptom strings
        expected_symptoms: list of expected symptom strings

    Returns:
        dict with precision, recall, f1 keys.
    """
    pred_tokens = set()
    for s in predicted_symptoms:
        pred_tokens.update(_tokenize(s))

    exp_tokens = set()
    for s in expected_symptoms:
        exp_tokens.update(_tokenize(s))

    if not pred_tokens and not exp_tokens:
        return {"precision": 1.0, "recall": 1.0, "f1": 1.0}
    if not pred_tokens:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}
    if not exp_tokens:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}

    tp = len(pred_tokens & exp_tokens)
    precision = tp / len(pred_tokens) if pred_tokens else 0.0
    recall = tp / len(exp_tokens) if exp_tokens else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    return {"precision": precision, "recall": recall, "f1": f1}


def compute_soap_completeness(soap_note: dict | None) -> dict:
    """Check that all 4 SOAP sections are present and non-empty.

    Returns:
        dict with section presence booleans and overall completeness float.
    """
    if not soap_note:
        return {
            "subjective": False, "objective": False,
            "assessment": False, "plan": False,
            "completeness": 0.0
        }

    sections = {}
    for key in ["subjective", "objective", "assessment", "plan"]:
        val = soap_note.get(key, "")
        sections[key] = bool(val and len(str(val).strip()) > 5)

    filled = sum(1 for v in sections.values() if v)
    sections["completeness"] = filled / 4.0
    return sections


def compute_referral_sensitivity(predicted_triage: str, expected_triage: str) -> dict | None:
    """For expected red/orange cases, check if predicted is also red/orange.

    Returns None for non-critical expected cases.
    """
    if expected_triage.lower() not in ("red", "orange"):
        return None

    pred_is_critical = predicted_triage.lower() in ("red", "orange")
    return {
        "expected": expected_triage.lower(),
        "predicted": predicted_triage.lower(),
        "correctly_flagged": pred_is_critical,
    }


@dataclass
class EvalResult:
    """Complete evaluation result for a single vignette."""
    vignette_id: str
    category: str
    triage: dict = field(default_factory=dict)
    triage_safety_score: float = 0.0
    symptoms: dict = field(default_factory=dict)
    soap: dict = field(default_factory=dict)
    referral: dict | None = None
    latency_seconds: float = 0.0
    error: str | None = None

    def to_dict(self) -> dict:
        return {
            "vignette_id": self.vignette_id,
            "category": self.category,
            "triage": self.triage,
            "triage_safety_score": self.triage_safety_score,
            "symptoms": self.symptoms,
            "soap": self.soap,
            "referral": self.referral,
            "latency_seconds": self.latency_seconds,
            "error": self.error,
        }


def aggregate_results(results: list[EvalResult]) -> dict:
    """Aggregate individual results into summary metrics."""
    triage_metrics = TriageMetrics()
    symptom_metrics = SymptomMetrics()
    soap_metrics = SOAPMetrics()
    referral_metrics = ReferralMetrics()
    latency_stats = LatencyStats()

    for r in results:
        if r.error:
            continue

        # Triage
        triage_metrics.total += 1
        if r.triage.get("exact_match"):
            triage_metrics.exact_match += 1
        if r.triage.get("over_triage"):
            triage_metrics.over_triage += 1
        if r.triage.get("under_triage"):
            triage_metrics.under_triage += 1
        if r.triage.get("safety_violation"):
            triage_metrics.safety_violations += 1

        # Symptoms
        if r.symptoms:
            symptom_metrics.total += 1
            symptom_metrics.precision_sum += r.symptoms.get("precision", 0)
            symptom_metrics.recall_sum += r.symptoms.get("recall", 0)
            symptom_metrics.f1_sum += r.symptoms.get("f1", 0)

        # SOAP
        if r.soap:
            soap_metrics.total += 1
            if r.soap.get("completeness", 0) == 1.0:
                soap_metrics.complete += 1
            for section in ["subjective", "objective", "assessment", "plan"]:
                if r.soap.get(section):
                    soap_metrics.section_scores[section] += 1

        # Referral
        if r.referral is not None:
            referral_metrics.total_critical += 1
            if r.referral.get("correctly_flagged"):
                referral_metrics.correctly_flagged += 1
            else:
                referral_metrics.missed += 1

        # Latency
        if r.latency_seconds > 0:
            latency_stats.latencies.append(r.latency_seconds)

    by_category = {}
    for cat in ["common", "edge", "emergency"]:
        cat_results = [r for r in results if r.category == cat and not r.error]
        if cat_results:
            cat_triage = TriageMetrics()
            for r in cat_results:
                cat_triage.total += 1
                if r.triage.get("exact_match"):
                    cat_triage.exact_match += 1
                if r.triage.get("safety_violation"):
                    cat_triage.safety_violations += 1
            by_category[cat] = {
                "count": len(cat_results),
                "triage_accuracy": cat_triage.accuracy,
                "safety_score": cat_triage.safety_score,
            }

    return {
        "total_vignettes": len(results),
        "errors": sum(1 for r in results if r.error),
        "triage": {
            "accuracy": triage_metrics.accuracy,
            "safety_score": triage_metrics.safety_score,
            "exact_match": triage_metrics.exact_match,
            "over_triage": triage_metrics.over_triage,
            "under_triage": triage_metrics.under_triage,
            "safety_violations": triage_metrics.safety_violations,
        },
        "symptoms": {
            "avg_precision": symptom_metrics.avg_precision,
            "avg_recall": symptom_metrics.avg_recall,
            "avg_f1": symptom_metrics.avg_f1,
        },
        "soap": {
            "completeness_rate": soap_metrics.completeness_rate,
            "section_rates": soap_metrics.section_rates,
        },
        "referral": {
            "total_critical": referral_metrics.total_critical,
            "sensitivity": referral_metrics.sensitivity,
            "missed": referral_metrics.missed,
        },
        "latency": {
            "mean": latency_stats.mean,
            "p50": latency_stats.p50,
            "p95": latency_stats.p95,
            "p99": latency_stats.p99,
            "count": len(latency_stats.latencies),
        },
        "by_category": by_category,
    }
