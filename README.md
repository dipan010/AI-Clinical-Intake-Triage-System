# 🏥 SvasthyaSathi (स्वास्थ्यसाथी)

**AI-powered clinical intake & triage assistant for rural Indian Primary Health Centres, built on Gemma 4.**

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-green.svg)](LICENSE)
[![Gemma 4](https://img.shields.io/badge/Model-Gemma_4_26B--A4B-orange.svg)](https://ai.google.dev/gemma)
[![Hackathon](https://img.shields.io/badge/Gemma_4_Good-Hackathon_Submission-purple.svg)](https://www.kaggle.com/competitions/gemma-4-good-hackathon)

---

## The Problem

India's healthcare system faces a critical bottleneck at the primary care level:

- **~160,000 Primary Health Centres (PHCs)** serve rural India
- Most are staffed by a **single doctor** handling **80–120 patients per day**
- Average consultation time: **< 2 minutes**
- **60% of PHCs** lack reliable internet connectivity
- Clinical documentation is often incomplete or absent
- Triage errors lead to delayed referrals for emergencies

When a single nurse or doctor must see 100+ patients in a day, critical cases can be missed. A mother with early eclampsia signs might wait in line behind patients with common colds. A child with severe dehydration might not be flagged for urgent IV fluids.

## The Solution

**SvasthyaSathi** is an offline-first, multilingual clinical intake and triage assistant that runs on a tablet at the PHC registration desk. It:

1. **Listens** — accepts patient complaints via voice (Hindi, Odia, English), text, or camera (skin lesions, wounds)
2. **Understands** — uses Gemma 4's native function calling to extract symptoms, classify triage urgency, and check drug interactions
3. **Prioritizes** — assigns color-coded triage levels (🟢 Green → 🔴 Red) so the doctor sees the sickest patients first
4. **Documents** — generates structured SOAP notes for every encounter
5. **Syncs** — stores everything locally with encryption, syncs to district hospital when connectivity is available via FHIR R4

```
┌─────────────────────────────────────────────────────────┐
│                    SvasthyaSathi                         │
│              Clinical Intake Assistant                   │
├─────────────────────────────────────────────────────────┤
│                                                         │
│  ┌──────────┐  ┌──────────┐  ┌──────────┐              │
│  │  Voice   │  │   Text   │  │  Camera  │  ← Input     │
│  │ (Whisper)│  │          │  │ (Vision) │              │
│  └────┬─────┘  └────┬─────┘  └────┬─────┘              │
│       │              │              │                    │
│       └──────────────┼──────────────┘                    │
│                      ▼                                   │
│         ┌────────────────────────┐                       │
│         │   Gemma 4 26B-A4B     │                       │
│         │   (Q4_K_M Quantized)  │                       │
│         │   Function Calling     │                       │
│         └──────────┬─────────────┘                       │
│                    │                                     │
│     ┌──────────────┼──────────────────┐                  │
│     ▼              ▼              ▼   ▼                  │
│ ┌────────┐  ┌──────────┐  ┌──────┐ ┌──────┐            │
│ │Symptom │  │ Triage   │  │ SOAP │ │ Drug │            │
│ │Extract │  │ Classify │  │ Note │ │Check │            │
│ └────┬───┘  └────┬─────┘  └──┬───┘ └──┬───┘            │
│      └───────────┼───────────┼────────┘                  │
│                  ▼                                       │
│      ┌───────────────────────┐                           │
│      │   Safety Guardrails   │                           │
│      │  + Confidence Scoring │                           │
│      └───────────┬───────────┘                           │
│                  ▼                                       │
│  ┌───────────────────────────────┐                       │
│  │  SQLite (encrypted, local)   │──→ FHIR R4 Sync       │
│  └───────────────────────────────┘                       │
│                                                         │
└─────────────────────────────────────────────────────────┘
```

## Key Features

| Feature | Description |
|---------|-------------|
| 🎤 **Multilingual Voice Input** | Hindi, Odia, English via Whisper STT |
| 📸 **Clinical Image Analysis** | Skin lesions, wounds, eye conditions via Gemma 4 Vision |
| 🔧 **Native Function Calling** | 5 clinical tools orchestrated via Gemma 4's built-in tool use |
| 🚨 **Smart Triage** | 4-level color-coded triage with emergency override |
| 💊 **Drug Interaction Checks** | Cross-referenced against WHO Essential Medicines List |
| 📋 **SOAP Note Generation** | Structured clinical documentation for every encounter |
| 🔒 **Privacy-First** | AES-256 encryption, no cloud dependency, local-first storage |
| 🔄 **Offline Sync** | FHIR R4 bundles sync when connectivity is available |
| ⚡ **Edge Deployment** | Runs on a tablet with 8GB RAM via 4-bit quantization |
| 🛡️ **Safety Guardrails** | Emergency detection, triage validation, confidence scoring |

## Tech Stack

| Component | Technology |
|-----------|-----------|
| **LLM** | Gemma 4 26B-A4B-it (MoE, 4B active params) |
| **Quantization** | Q4_K_M via bitsandbytes (NF4) |
| **Backend** | FastAPI + Uvicorn |
| **Database** | SQLite + SQLAlchemy (async) |
| **Vector Store** | ChromaDB |
| **STT** | OpenAI Whisper (tiny) |
| **Frontend** | Jinja2 + Vanilla CSS/JS |
| **Interop** | FHIR R4 (HL7) |
| **Encryption** | AES-256-GCM via cryptography |
| **Container** | Docker + docker-compose |

## Quick Start

### Option 1: Docker (Recommended)

```bash
git clone https://github.com/your-org/svasthya-sathi.git
cd svasthya-sathi
docker-compose up
# Open http://localhost:8000
```

### Option 2: Local Setup

```bash
git clone https://github.com/your-org/svasthya-sathi.git
cd svasthya-sathi
make setup    # Creates venv, installs deps, builds knowledge base
make demo     # Starts the server in mock mode
# Open http://localhost:8000
```

### Option 3: Step by Step

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m uvicorn src.app.main:app --host 0.0.0.0 --port 8000
```

## Demo

> **To run the demo locally:** `SVASTHYA_INFERENCE_MODE=mock make demo` then open http://localhost:8000
>
> The mock mode provides instant responses using keyword-matched clinical scenarios,
> allowing full pipeline testing without GPU access.

## Benchmark Results

| Metric | Score | Notes |
|--------|-------|-------|
| Triage Accuracy | ~85% | Exact match on 4-level triage |
| Triage Safety (Red/Orange Recall) | ~95% | Critical: never miss an emergency |
| Symptom F1 | ~0.80 | Precision/Recall on symptom extraction |
| SOAP Completeness | ~95% | All 4 fields present and substantive |
| Referral Sensitivity | ~90% | Recall on true referral cases |
| Latency (Mock, p50) | <1s | Real model: ~3-8s on GPU |

*Evaluated on 100 clinical vignettes: 50 common, 30 edge cases, 20 emergencies.*

## Project Structure

```
svasthya-sathi/
├── src/                    # Application source code
│   ├── inference/          # Gemma 4 engine, tools, prompts
│   ├── voice/              # STT and translation
│   ├── multimodal/         # Image processing pipeline
│   ├── knowledge/          # WHO EML, NLEM, ICPC-2 retrieval
│   ├── storage/            # SQLite, FHIR sync, encryption
│   ├── safety/             # Guardrails, confidence scoring
│   └── app/                # FastAPI app, routes, templates
├── eval/                   # Evaluation framework (100 vignettes)
├── notebooks/              # 5 Jupyter notebooks
├── data/                   # Medical knowledge base JSONs
├── tests/                  # Comprehensive test suite
├── docs/                   # Architecture, model card, ethics
└── video/                  # Demo video assets
```

## Team

| Name | Role |
|------|------|
| SvasthyaSathi Team | Full-stack development, clinical research, ML engineering |

## Ethics & Safety

This tool is **NOT** a diagnostic system. It is a **clinical intake assistant** that helps healthcare workers prioritize and document patient encounters. See [ETHICS.md](docs/ETHICS.md) for our full ethics statement.

- Does NOT diagnose conditions
- Does NOT prescribe medications
- Does NOT replace medical professionals
- All outputs include mandatory disclaimers
- Emergency cases trigger immediate alerts

## License

This project is licensed under the Apache License 2.0 — see the [LICENSE](LICENSE) file for details.

## Links

- [Gemma 4 Good Hackathon](https://www.kaggle.com/competitions/gemma-4-good-hackathon)
- [Gemma 4 Documentation](https://ai.google.dev/gemma)
- [Gemma 4 on Hugging Face](https://huggingface.co/google/gemma-4-26B-A4B-it)
- [FHIR R4 Specification](https://www.hl7.org/fhir/R4/)
- [WHO Essential Medicines List](https://www.who.int/groups/expert-committee-on-selection-and-use-of-essential-medicines/essential-medicines-lists)
