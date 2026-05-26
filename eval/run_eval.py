"""Evaluation runner — runs SvasthyaSathi pipeline against clinical vignettes.

Usage:
    python -m eval.run_eval [--max N] [--category common|edge|emergency] [--output results.json]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from eval.metrics import (
    EvalResult,
    aggregate_results,
    compute_referral_sensitivity,
    compute_soap_completeness,
    compute_symptom_f1,
    compute_triage_accuracy,
    compute_triage_safety_score,
)

VIGNETTES_PATH = Path(__file__).parent / "vignettes" / "vignettes.json"
RESULTS_DIR = Path(__file__).parent / "results"


def load_vignettes(path: Path | None = None, category: str | None = None, max_n: int | None = None) -> list[dict]:
    """Load vignettes from JSON, optionally filtering by category."""
    vpath = path or VIGNETTES_PATH
    with open(vpath) as f:
        vignettes = json.load(f)

    if category:
        vignettes = [v for v in vignettes if v["category"] == category]

    if max_n:
        vignettes = vignettes[:max_n]

    return vignettes


def run_single_vignette(vignette: dict, engine, tool_executor, safety_guard) -> EvalResult:
    """Run the pipeline on a single vignette and compute metrics."""
    vid = vignette["id"]
    category = vignette["category"]

    try:
        start = time.time()

        # Build intake payload
        payload = {
            "complaint_text": vignette["complaint_text"],
            "language": vignette.get("language", "en"),
            "current_medications": vignette.get("current_medications", []),
            "patient_name": vignette.get("patient", {}).get("name"),
            "patient_age": vignette.get("patient", {}).get("age"),
            "patient_gender": vignette.get("patient", {}).get("gender"),
        }

        # Run tool chain
        chain_result = engine.run_tool_chain(
            complaint_text=payload["complaint_text"],
            language=payload["language"],
            current_medications=payload["current_medications"],
        )

        elapsed = time.time() - start

        # Extract results from chain
        predicted_triage = "yellow"  # default
        predicted_symptoms = []
        soap_note = None

        for tool_result in chain_result:
            if tool_result.tool_name == "triage_classify" and tool_result.success:
                predicted_triage = tool_result.data.get("triage_level", "yellow")
            elif tool_result.tool_name == "symptom_extract" and tool_result.success:
                symp_data = tool_result.data
                predicted_symptoms = symp_data.get("associated_symptoms", [])
                if symp_data.get("chief_complaint"):
                    predicted_symptoms.append(symp_data["chief_complaint"])
            elif tool_result.tool_name == "soap_note_generate" and tool_result.success:
                soap_note = tool_result.data

        # Apply safety overrides
        if safety_guard:
            emergency_detected, emergency_keywords = safety_guard.check_emergency_keywords(
                payload["complaint_text"]
            )
            if emergency_detected:
                predicted_triage = safety_guard.validate_triage(
                    predicted_triage, payload["complaint_text"]
                )

        # Compute metrics
        expected_triage = vignette["expected_triage"]
        expected_symptoms = vignette.get("expected_symptoms", {}).get("associated_symptoms", [])
        chief = vignette.get("expected_symptoms", {}).get("chief_complaint", "")
        if chief:
            expected_symptoms = expected_symptoms + [chief]

        triage_result = compute_triage_accuracy(predicted_triage, expected_triage)
        safety_score = compute_triage_safety_score(predicted_triage, expected_triage)
        symptom_result = compute_symptom_f1(predicted_symptoms, expected_symptoms)
        soap_result = compute_soap_completeness(soap_note)
        referral_result = compute_referral_sensitivity(predicted_triage, expected_triage)

        return EvalResult(
            vignette_id=vid,
            category=category,
            triage=triage_result,
            triage_safety_score=safety_score,
            symptoms=symptom_result,
            soap=soap_result,
            referral=referral_result,
            latency_seconds=elapsed,
        )

    except Exception as e:
        return EvalResult(
            vignette_id=vid,
            category=category,
            error=str(e),
        )


def run_evaluation(
    vignettes: list[dict],
    engine=None,
    tool_executor=None,
    safety_guard=None,
    verbose: bool = True,
) -> list[EvalResult]:
    """Run full evaluation across all vignettes.

    If engine is None, attempts to initialize from src.
    """
    if engine is None:
        try:
            from src.inference.gemma_engine import GemmaEngine
            from src.inference.tool_executor import ToolExecutor
            from src.safety.guardrails import ClinicalSafetyGuard
            engine = GemmaEngine()
            tool_executor = ToolExecutor()
            safety_guard = ClinicalSafetyGuard()
        except Exception as e:
            print(f"Could not initialize engine: {e}")
            print("Running in mock-only mode.")
            from src.inference.gemma_engine import GemmaEngine
            engine = GemmaEngine()
            safety_guard = None

    results = []
    total = len(vignettes)

    for i, vignette in enumerate(vignettes):
        if verbose:
            print(f"  [{i+1}/{total}] {vignette['id']}: {vignette['complaint_text'][:60]}...", end=" ")

        result = run_single_vignette(vignette, engine, tool_executor, safety_guard)
        results.append(result)

        if verbose:
            if result.error:
                print(f"ERROR: {result.error}")
            else:
                match = "MATCH" if result.triage.get("exact_match") else "MISMATCH"
                print(f"triage={match} safety={result.triage_safety_score:.2f} soap={result.soap.get('completeness', 0):.0%} [{result.latency_seconds:.2f}s]")

    return results


def main():
    parser = argparse.ArgumentParser(description="Run SvasthyaSathi clinical evaluation")
    parser.add_argument("--max", type=int, default=None, help="Max vignettes to run")
    parser.add_argument("--category", choices=["common", "edge", "emergency"], default=None)
    parser.add_argument("--output", type=str, default=None, help="Output JSON path")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    print("=" * 70)
    print("SvasthyaSathi Clinical Evaluation")
    print("=" * 70)

    # Load vignettes
    vignettes = load_vignettes(category=args.category, max_n=args.max)
    print(f"Loaded {len(vignettes)} vignettes", end="")
    if args.category:
        print(f" (category: {args.category})", end="")
    print()
    print("-" * 70)

    # Run evaluation
    results = run_evaluation(vignettes, verbose=not args.quiet)

    # Aggregate
    print("\n" + "=" * 70)
    print("RESULTS SUMMARY")
    print("=" * 70)

    summary = aggregate_results(results)

    print(f"\nTotal vignettes: {summary['total_vignettes']}")
    print(f"Errors: {summary['errors']}")
    print(f"\nTriage:")
    print(f"  Accuracy:          {summary['triage']['accuracy']:.1%}")
    print(f"  Safety score:      {summary['triage']['safety_score']:.1%}")
    print(f"  Exact matches:     {summary['triage']['exact_match']}")
    print(f"  Over-triage:       {summary['triage']['over_triage']}")
    print(f"  Under-triage:      {summary['triage']['under_triage']}")
    print(f"  Safety violations: {summary['triage']['safety_violations']}")
    print(f"\nSymptoms:")
    print(f"  Avg Precision: {summary['symptoms']['avg_precision']:.1%}")
    print(f"  Avg Recall:    {summary['symptoms']['avg_recall']:.1%}")
    print(f"  Avg F1:        {summary['symptoms']['avg_f1']:.1%}")
    print(f"\nSOAP Notes:")
    print(f"  Completeness:  {summary['soap']['completeness_rate']:.1%}")
    for section, rate in summary['soap']['section_rates'].items():
        print(f"  {section:12s}:  {rate:.1%}")
    print(f"\nReferral Sensitivity:")
    print(f"  Critical cases:   {summary['referral']['total_critical']}")
    print(f"  Sensitivity:      {summary['referral']['sensitivity']:.1%}")
    print(f"  Missed referrals: {summary['referral']['missed']}")
    print(f"\nLatency:")
    print(f"  Mean: {summary['latency']['mean']:.2f}s")
    print(f"  P50:  {summary['latency']['p50']:.2f}s")
    print(f"  P95:  {summary['latency']['p95']:.2f}s")
    print(f"  P99:  {summary['latency']['p99']:.2f}s")

    if summary["by_category"]:
        print(f"\nBy Category:")
        for cat, data in summary["by_category"].items():
            print(f"  {cat:12s}: n={data['count']:3d}  accuracy={data['triage_accuracy']:.1%}  safety={data['safety_score']:.1%}")

    # Save results
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    output_path = Path(args.output) if args.output else RESULTS_DIR / "eval_results.json"
    output_data = {
        "summary": summary,
        "results": [r.to_dict() for r in results],
    }
    with open(output_path, "w") as f:
        json.dump(output_data, f, indent=2)
    print(f"\nResults saved to {output_path}")


if __name__ == "__main__":
    main()
