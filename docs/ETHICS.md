# Ethics Statement

## Purpose

SvasthyaSathi is a **clinical intake assistant** — not a diagnostic tool, not a prescribing system, and not a replacement for medical professionals. It exists to help the single overworked doctor or nurse at a rural PHC prioritize patients and maintain clinical documentation.

## Core Principles

### 1. Human-in-the-Loop Always

Every output of SvasthyaSathi is designed to be reviewed by a qualified healthcare worker before any clinical action is taken. The system:

- Never communicates directly with patients without a healthcare worker mediating
- Includes mandatory disclaimers on all clinical outputs
- Flags low-confidence results for explicit human review
- Treats its triage classifications as **suggestions**, not directives

### 2. Safety Over Accuracy

The system is biased toward **over-triage** rather than under-triage. If there is any doubt:

- Emergency keywords override model triage upward (never downward)
- Referral recommendations err on the side of caution
- Drug interaction checks flag potential issues even at low severity
- Confidence scoring flags borderline cases for human review

A false alarm is inconvenient. A missed emergency is catastrophic. The system is calibrated accordingly.

### 3. Privacy and Data Sovereignty

Patient data never leaves the device without explicit action:

- All PII is encrypted at rest with AES-256-GCM
- Patient identifiers are SHA-256 hashed (non-reversible)
- No telemetry, analytics, or data collection to external services
- FHIR sync is manual and opt-in, triggered by the healthcare worker
- The system runs entirely offline — no cloud dependency for inference or storage

Data belongs to the patient and the healthcare facility, not to the software.

### 4. Transparency

The system makes its reasoning visible:

- Triage classifications include reasoning text explaining why a level was assigned
- SOAP notes show the structured clinical reasoning chain
- Confidence scores quantify the system's certainty
- Tool call chains are logged and auditable
- The mock mode allows full pipeline testing without a GPU

### 5. Equity of Access

SvasthyaSathi is designed for the most resource-constrained healthcare settings:

- Runs on consumer hardware (12 GB VRAM minimum, CPU fallback available)
- Supports Hindi, Odia, and English — languages spoken at the target PHCs
- Works fully offline, addressing the 60% of PHCs without reliable internet
- Uses quantization to minimize hardware requirements without sacrificing clinical quality
- Open-source under Apache 2.0

## What This System Does NOT Do

| Capability | Status | Reason |
|-----------|--------|--------|
| Diagnose conditions | **No** | Diagnosis requires physical examination, history, and clinical judgment |
| Prescribe medications | **No** | Prescription authority rests with licensed practitioners |
| Replace doctors/nurses | **No** | The system augments, never replaces, clinical professionals |
| Make autonomous decisions | **No** | Every output requires human review and approval |
| Collect personal data externally | **No** | All data stays on-device unless explicitly synced |
| Provide second opinions | **No** | The system provides structured intake, not clinical consultation |

## Bias and Fairness Considerations

### Known Limitations

- **Language bias**: The 53-term medical glossary may not capture regional dialects or colloquial symptom descriptions. Patients who describe symptoms in non-standard ways may receive less accurate extraction.
- **Training data bias**: Gemma 4's training data is predominantly English. While the model handles Hindi and Odia, clinical reasoning quality may vary across languages.
- **Triage calibration**: The triage system is calibrated for primary care presentations. Rare or specialist conditions may be under-triaged.
- **Gender and age**: The system does not apply differential triage rules by gender or age beyond what the clinical complaint warrants. Conditions with age/gender-specific presentations (e.g., MI in women) may require additional clinical judgment.

### Mitigation Strategies

- Confidence scoring flags uncertain outputs for human review
- Emergency keyword detection provides a safety net independent of model reasoning
- The evaluation framework includes edge cases and atypical presentations
- The medical glossary is extensible for regional terms
- Triage validation overrides prevent dangerous under-triage

## Deployment Recommendations

1. **Train healthcare workers** on the system's capabilities and limitations before deployment
2. **Never use the system unsupervised** — a healthcare worker must review all outputs
3. **Establish escalation protocols** for red/orange triage cases independent of the system
4. **Regularly update** the medical knowledge base (WHO EML, NLEM India) as formularies change
5. **Monitor system performance** using the built-in evaluation framework on local clinical data
6. **Report failures** — unexpected triage errors or safety issues should be documented and addressed

## Regulatory Context

SvasthyaSathi is a **clinical decision support tool** under development. It is:

- Not a registered medical device
- Not certified by CDSCO (India's drug regulatory authority)
- Not intended for standalone clinical use
- Designed for research and demonstration within the Gemma 4 Good Hackathon context

Any clinical deployment would require appropriate regulatory review, clinical validation, and institutional approval.

## Contact

For questions about the ethics of this system, please open an issue on the project repository.
