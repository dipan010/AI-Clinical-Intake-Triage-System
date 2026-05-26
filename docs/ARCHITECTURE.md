# SvasthyaSathi Architecture

## Overview

SvasthyaSathi is a modular, offline-first clinical intake pipeline built around Gemma 4 26B-A4B-it's native function calling. The system is designed to run on a single GPU (or CPU via Ollama) at a Primary Health Centre, with no internet dependency for core operations.

```
Patient Input (voice / text / image)
        │
        ▼
┌───────────────────┐
│   Input Layer     │  STT (Whisper), Translation, Image Preprocessing
└────────┬──────────┘
         │
         ▼
┌───────────────────┐
│  Gemma 4 Engine   │  Tool chain orchestration via native function calling
│  (GemmaEngine)    │  <tool_call> / </tool_call> XML format
└────────┬──────────┘
         │
    ┌────┼────┬────────┬──────────┐
    ▼    ▼    ▼        ▼          ▼
 Symptom  Triage  Drug Check  SOAP Note  Image Describe
 Extract  Classify            Generate
    │    │    │        │          │
    └────┼────┴────────┴──────────┘
         ▼
┌───────────────────┐
│ Safety Guardrails │  Emergency detection, triage validation, confidence scoring
└────────┬──────────┘
         │
         ▼
┌───────────────────┐
│  Storage Layer    │  Encrypted SQLite (AES-256) + FHIR R4 sync
└───────────────────┘
```

## Module Breakdown

### 1. `src/config.py` — Configuration

Central settings via Pydantic `BaseSettings`. Key configuration:

- **Inference mode**: `FULL` (real GPU), `OLLAMA` (local Ollama), `MOCK` (testing)
- **Model**: `google/gemma-4-26b-a4b-it`
- **Quantization**: 4-bit NF4 with double quantization via bitsandbytes
- **Supported languages**: English, Hindi, Odia

The inference mode is controlled by the `SVASTHYA_INFERENCE_MODE` environment variable, allowing seamless switching between GPU, Ollama, and mock modes.

### 2. `src/inference/` — Gemma 4 Engine

The inference layer is the core of the system.

**`gemma_engine.py`** (659 lines) — The main engine with three backends:
- `FullGemmaModel`: Loads the real model via HuggingFace `transformers` with 4-bit BitsAndBytesConfig
- `OllamaGemmaModel`: Connects to a local Ollama instance running Gemma 4
- `MockGemmaModel`: Keyword-matched clinical responses for testing (10+ complaint types)

The engine's `run_tool_chain()` method orchestrates 3-5 tool calls per encounter:
1. `symptom_extract` — Parses free-text complaint into structured symptoms
2. `triage_classify` — Assigns 4-level triage (green/yellow/orange/red) with ICPC-2 codes
3. `drug_interaction_check` — Screens current medications against proposed treatments
4. `image_describe` — (optional) Analyzes clinical images for region, features, differentials
5. `soap_note_generate` — Produces structured SOAP note with follow-up timeline

**`tool_definitions.py`** (236 lines) — JSON Schema definitions for all 5 clinical tools. Each tool has:
- Name, description, parameter schema with types and required fields
- `to_gemma_schema()` method for injection into Gemma 4's system prompt
- Validation against the schema for output verification

**`prompts.py`** (372 lines) — System and user prompt templates:
- `build_system_prompt_with_tools()` — Injects tool schemas into the system prompt
- `build_intake_prompt()` — Formats patient complaint for first tool call
- `build_followup_prompt()` — Chains tool results for subsequent calls
- `parse_tool_call_from_gemma()` — Extracts `<tool_call>` XML from model output

**`tool_executor.py`** (325 lines) — Dispatches tool calls, validates outputs, applies safety overrides, and cross-references with the knowledge base.

### 3. `src/voice/` — Voice & Translation

**`stt.py`** (108 lines) — Whisper-based speech-to-text with automatic mock fallback. Supports English, Hindi, and Odia. Returns transcription with confidence score and detected language.

**`translate.py`** (175 lines) — Translation pipeline with a 53-term medical glossary ensuring consistent clinical term translation across Hindi, Odia, and English. Includes language detection based on Unicode script ranges.

### 4. `src/multimodal/` — Image Processing

**`image_pipeline.py`** (203 lines) — Clinical image preprocessing:
- Image resizing and format normalization for Gemma 4 vision input
- Safety validation (minimum resolution, solid-color rejection)
- Clinical region detection (body part classification)
- Gemma 4 vision prompt formatting

### 5. `src/knowledge/` — Medical Knowledge Base

**`build_vectordb.py`** (175 lines) — Builds a ChromaDB vector store from three data sources:
- **WHO Essential Medicines List (EML)** — ~460 essential medicines
- **NLEM India** — India's National List of Essential Medicines
- **ICPC-2** — International Classification of Primary Care codes

**`retriever.py`** (135 lines) — Semantic retrieval from the vector store for drug information, ICPC-2 code lookup, and cross-referencing tool outputs.

### 6. `src/safety/` — Safety Guardrails

**`guardrails.py`** (197 lines) — Three layers of safety:
1. **Emergency keyword detection** — Scans for critical terms (chest pain, seizure, unconscious, etc.)
2. **Triage validation** — Overrides model triage if emergency keywords are present but triage is too low
3. **Dangerous advice blocking** — Flags outputs that recommend self-treatment for serious conditions

**`confidence.py`** (139 lines) — Weighted confidence scoring across extraction quality, triage consistency, and SOAP completeness. Flags encounters below threshold for human review.

### 7. `src/storage/` — Data Layer

**`models.py`** — SQLAlchemy ORM models for patients, encounters, and clinical data.

**`database.py`** (197 lines) — Async SQLite database with connection pooling and session management.

**`encryption.py`** — AES-256-GCM field-level encryption for PII (patient names, IDs). Uses PBKDF2 key derivation and deterministic patient ID hashing.

**`sync.py`** (244 lines) — FHIR R4 bundle generation for interoperability:
- Converts encounters to FHIR Bundle (Patient, Encounter, Observation, Condition resources)
- Designed for batch sync to district hospitals when connectivity is available

### 8. `src/app/` — FastAPI Application

**`main.py`** — FastAPI application factory with startup/shutdown lifecycle.

**`routes.py`** (260 lines) — API endpoints:
- `POST /api/intake` — Full intake pipeline (text/voice/image)
- `GET /api/patients/{id}/history` — Patient encounter history
- `POST /api/sync/trigger` — Manual FHIR sync trigger
- `GET /api/stats` — Dashboard statistics
- `GET /` — Clinical dashboard UI

**`schemas.py`** (126 lines) — Pydantic request/response models for API validation.

## Deployment Modes

| Mode | VRAM | Use Case |
|------|------|----------|
| `FULL` | ~13 GB (NF4) | GPU deployment at PHC |
| `OLLAMA` | Varies | Local Ollama with GGUF quantization |
| `MOCK` | 0 | Testing, development, CI/CD |

## Data Flow for a Single Encounter

1. Patient speaks complaint in Hindi → Whisper transcribes → Translator converts to English
2. GemmaEngine receives English complaint → builds system prompt with 5 tool schemas
3. Gemma 4 emits `<tool_call>symptom_extract{...}</tool_call>`
4. ToolExecutor validates and executes → feeds result back to Gemma 4
5. Gemma 4 emits `<tool_call>triage_classify{...}</tool_call>` using symptom context
6. (Optional) Drug interaction check if medications provided
7. Gemma 4 emits `<tool_call>soap_note_generate{...}</tool_call>` with all context
8. Safety guardrails validate: emergency keywords → triage override → disclaimer injection
9. Confidence scorer evaluates output quality → flags for review if below threshold
10. Encounter stored in encrypted SQLite → FHIR bundle queued for sync

## Security Architecture

- **At rest**: AES-256-GCM encryption for all PII fields in SQLite
- **Patient IDs**: SHA-256 hash of (name + DOB) for deterministic, non-reversible identification
- **No cloud dependency**: All inference and storage runs locally
- **Key management**: Encryption keys derived via PBKDF2 from a master secret
- **FHIR sync**: Bundles generated locally, transmitted when connectivity is available

## Testing

148 tests across 8 modules:
- Tool definitions and validation
- Engine (mock mode)
- Safety guardrails and confidence scoring
- Storage, encryption, and FHIR sync
- Voice (STT and translation)
- API endpoints
- Evaluation framework
