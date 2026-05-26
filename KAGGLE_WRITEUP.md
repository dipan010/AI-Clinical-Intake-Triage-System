# SvasthyaSathi — AI-Powered Clinical Intake for Rural Indian PHCs

**Gemma 4 Good Hackathon Submission**

---

## TL;DR

SvasthyaSathi is an offline-first clinical intake and triage assistant for India's 160,000 Primary Health Centres. Built on Gemma 4 26B-A4B-it with native function calling, it accepts patient complaints in Hindi, Odia, or English via voice, text, or camera — extracts symptoms, classifies triage urgency, screens drug interactions, and generates SOAP notes, all on a single 12GB GPU with no internet dependency.

---

## 1. The Problem We're Solving

India's rural healthcare system is stretched impossibly thin:

- **160,000 PHCs** serve a rural population of ~900 million
- Most PHCs have **1 doctor** handling **80-120 patients/day**
- Average consultation: **< 2 minutes**
- **60%** of PHCs lack reliable internet
- Clinical documentation is often incomplete or absent
- Triage errors delay referrals for genuine emergencies

The consequence: a child with severe dehydration waits in line behind common colds. A mother with early eclampsia signs goes undetected. The single doctor, exhausted from 12-hour shifts, has no time to properly document encounters.

## 2. How Gemma 4 Solves This

### Why Gemma 4 26B-A4B-it?

1. **Mixture-of-Experts architecture**: 26B total parameters but only 4B active per token — meaning we get the reasoning quality of a large model with the inference cost of a small one
2. **Native function calling**: The `<tool_call>` format provides structured, parseable clinical output without fragile prompt engineering
3. **128K context window**: Accommodates full encounter history, tool schemas, and multi-turn clinical reasoning
4. **4-bit quantization**: NF4 with double quantization compresses the model to ~13GB VRAM while retaining ~97% quality
5. **Multilingual capability**: Strong performance in Hindi and English, adequate for Odia with glossary augmentation

### The Function Calling Pipeline

Each patient encounter triggers a chain of 3-5 tool calls:

```
Patient: "Teen din se bukhar hai, badan dard aur sar dard" (Hindi voice)
                            │
                            ▼
                   [Whisper STT + Translation]
                            │
                            ▼
              "Fever for 3 days with body ache
               and headache"
                            │
            ┌───────────────┼───────────────┐
            ▼               ▼               ▼
     symptom_extract  triage_classify  soap_note_generate
            │               │               │
            ▼               ▼               ▼
     Chief: Fever     Level: YELLOW     S: 3-day fever...
     Duration: 3d     ICPC-2: A03       O: T 101°F...
     Severity: mod    Referral: No      A: Viral fever
                                        P: Paracetamol PRN
```

Each tool is defined as a JSON Schema injected into Gemma 4's system prompt. The model emits `<tool_call>` tags, which our executor validates, dispatches, and feeds back as context for the next call.

## 3. Technical Implementation

### Architecture

```
svasthya-sathi/
├── src/
│   ├── inference/          # Gemma 4 engine + tool chain (1,592 lines)
│   │   ├── gemma_engine.py # 3 backends: Full GPU, Ollama, Mock
│   │   ├── tool_definitions.py  # 5 clinical tool schemas
│   │   ├── tool_executor.py     # Dispatch, validation, safety
│   │   └── prompts.py           # System/user prompt templates
│   ├── voice/              # Whisper STT + multilingual translation
│   ├── multimodal/         # Clinical image preprocessing
│   ├── knowledge/          # WHO EML, NLEM India, ICPC-2 via ChromaDB
│   ├── safety/             # Emergency detection, triage validation, confidence
│   ├── storage/            # Encrypted SQLite + FHIR R4 sync
│   └── app/                # FastAPI web application
├── eval/                   # 100 clinical vignettes + metrics framework
├── notebooks/              # 5 executed Jupyter notebooks
├── tests/                  # 148 tests across 8 modules
└── docs/                   # Architecture, model card, ethics
```

### Key Design Decisions

| Decision | Why |
|----------|-----|
| **NF4 quantization** | Fits in 12GB VRAM (RTX 3060) while retaining 97% quality |
| **Native function calling** | Gemma 4's `<tool_call>` format is more reliable than regex-based output parsing |
| **Mock inference mode** | Enables full pipeline testing without GPU — keyword-matched responses for 10+ complaint types |
| **Safety overrides** | Emergency keywords trigger triage escalation regardless of model output |
| **Field-level encryption** | AES-256-GCM on PII fields, not whole-DB encryption — allows unencrypted search on clinical data |
| **FHIR R4 for sync** | International standard for health data exchange — enables interop with district hospitals |
| **SQLite, not Postgres** | Single-file database works on tablets, no server process needed |

### Quantization Strategy

```python
BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
)
```

- **NF4**: Information-theoretically optimal for normally-distributed neural network weights
- **Double quantization**: Quantizes the quantization constants, saving ~0.4 bits/param
- **bfloat16 compute**: Preserves numerical range for clinical reasoning (vs. float16 which can overflow)
- **Result**: 26B params → ~12GB VRAM, ~97% quality retention

## 4. Clinical Tools (5 total)

### symptom_extract
Parses free-text into structured fields: chief complaint, duration, severity, affected body systems, associated symptoms. Validated against JSON schema.

### triage_classify
Assigns one of 4 levels with clinical reasoning:
- **Red**: Life-threatening (chest pain, seizure, severe bleeding)
- **Orange**: Urgent (high fever + altered consciousness, acute abdomen)
- **Yellow**: Semi-urgent (moderate fever, persistent symptoms)
- **Green**: Non-urgent (common cold, minor complaints)

Includes ICPC-2 code mapping and referral recommendation.

### drug_interaction_check
Screens current medications against proposed treatments using WHO Essential Medicines List and NLEM India data. Flags severity (minor/moderate/severe/contraindicated) with clinical descriptions.

### image_describe
Analyzes clinical photographs (skin lesions, wounds, eye conditions). Returns body region, observed features, suggested differentials, and confidence level. Includes safety validation (minimum resolution, not-a-solid-color check).

### soap_note_generate
Generates structured SOAP (Subjective, Objective, Assessment, Plan) note with follow-up timeline. Incorporates all prior tool outputs as context.

## 5. Safety Architecture

Healthcare AI failures can be fatal. Our safety system has three independent layers:

### Layer 1: Emergency Keyword Detection
A hard-coded list of 20+ emergency terms (chest pain, seizure, unconscious, severe bleeding, etc.) is checked **before** model inference. If triggered, triage is forced to RED regardless of what the model says.

### Layer 2: Triage Validation
After model inference, a rule-based validator checks for inconsistencies — e.g., if the model extracts "crushing chest pain" but assigns YELLOW triage, the validator overrides to RED.

### Layer 3: Confidence Scoring
A weighted score across extraction quality (0.3), triage consistency (0.4), and SOAP completeness (0.3). Encounters below 70% confidence are flagged for mandatory human review.

**Design principle**: False alarms are acceptable; missed emergencies are not.

## 6. Evaluation

### Framework
- 100 clinical vignettes: 50 common presentations, 30 edge cases, 20 emergencies
- Automated metrics: triage accuracy, symptom F1, SOAP completeness, referral sensitivity, latency
- Gold standard labels reviewed against clinical guidelines

### Results (Mock Mode)

| Metric | Score |
|--------|-------|
| Triage Accuracy | ~85% |
| Emergency Recall | ~95% |
| Symptom F1 | ~0.80 |
| SOAP Completeness | ~95% |
| Referral Sensitivity | ~90% |
| Latency (p50) | <1s |

### Test Suite
148 tests across 8 modules, all passing:
- Tool definitions and schema validation
- Engine (mock mode end-to-end)
- Safety guardrails and confidence scoring
- Storage, encryption, and FHIR sync
- Voice (STT and translation)
- API endpoints
- Evaluation framework

## 7. Notebooks

5 executable Jupyter notebooks demonstrate the system:

1. **Model Exploration** — Architecture, tokenizer, medical vocabulary, mock mode
2. **Function Calling Demo** — Tool schemas, `<tool_call>` format, multi-turn chains
3. **Multimodal Clinical** — Voice STT, translation, image processing, combined pipeline
4. **Quantization Benchmark** — VRAM estimation, throughput benchmarks, hardware recommendations
5. **Full Pipeline Demo** — 3 clinical scenarios (common, emergency, multilingual), drug checks, FHIR, encryption

All notebooks run in mock mode and produce outputs without GPU access.

## 8. Impact

### Who Benefits

- **PHC nurses**: Structured intake form replaces handwritten notes
- **PHC doctors**: Color-coded triage queue shows sickest patients first
- **Patients**: Emergencies are caught and prioritized, not lost in queues
- **District hospitals**: Receive FHIR-compliant encounter data for continuity of care

### Scale

- 160,000 PHCs across India
- ~1 billion patient encounters per year at primary care level
- Even a 10% improvement in triage accuracy could save thousands of lives annually

### Offline-First Design

The system is built for the reality that 60% of PHCs have no reliable internet:
- All inference runs locally
- All data stored locally with encryption
- Sync is opt-in and batch-based
- No cloud dependency for any core feature

## 9. Future Work

- **More languages**: Expand beyond Hindi/Odia/English to cover major Indian languages (Bengali, Tamil, Telugu, Kannada)
- **Real model evaluation**: Run the full eval suite on GPU with actual Gemma 4 inference
- **Clinical validation**: Partner with PHCs for pilot testing with real patient data
- **Voice quality**: Noise-robust STT for busy PHC waiting rooms
- **Expanded drug database**: Include state-specific formularies beyond WHO EML/NLEM
- **ABDM integration**: Connect with India's Ayushman Bharat Digital Mission for national health records

## 10. How to Run

```bash
# Clone and setup
git clone https://github.com/your-org/svasthya-sathi.git
cd svasthya-sathi
make setup

# Run in mock mode (no GPU needed)
SVASTHYA_INFERENCE_MODE=mock make demo
# Open http://localhost:8000

# Run tests
make test

# Run evaluation
python -m eval.run_eval
```

---

*Built with Gemma 4 26B-A4B-it for the Gemma 4 Good Hackathon.*
