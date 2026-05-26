# SvasthyaSathi Demo Video Script

**Duration**: 3–5 minutes
**Format**: Screen recording with voiceover narration

---

## Scene 1: The Problem (0:00–0:30)

**[Slide: Title card with statistics]**

> "India has 160,000 Primary Health Centres serving its rural population. Most are staffed by a single doctor seeing 80 to 120 patients a day — that's less than 2 minutes per consultation. In this chaos, emergencies get missed. A mother with early eclampsia waits behind common colds. A child with severe dehydration isn't flagged for IV fluids."

> "SvasthyaSathi changes that."

---

## Scene 2: What SvasthyaSathi Does (0:30–1:00)

**[Slide: Architecture diagram]**

> "SvasthyaSathi is an AI-powered clinical intake assistant built on Gemma 4. It sits at the PHC registration desk, takes patient complaints via voice, text, or camera, and uses Gemma 4's native function calling to extract symptoms, classify triage urgency, check drug interactions, and generate structured clinical notes — all offline, on a single GPU."

---

## Scene 3: Live Demo — Common Case (1:00–2:00)

**[Screen: Open browser to localhost:8000]**

> "Let's walk through a typical encounter."

**[Action: Click 'New Intake', type complaint]**

> "A 35-year-old male presents with fever for 3 days, body ache, and headache. Temperature around 101 Fahrenheit. He's currently taking paracetamol."

**[Action: Submit, show results]**

> "In under a second in mock mode — about 3 to 8 seconds on GPU — the system extracts structured symptoms, assigns a YELLOW triage level, maps it to ICPC-2 code A03, generates a complete SOAP note, and confirms no drug interactions."

> "The doctor sees this patient in the yellow queue — not urgent, but needs attention today."

---

## Scene 4: Live Demo — Emergency Case (2:00–2:45)

**[Action: New intake, type emergency complaint]**

> "Now a 55-year-old male with severe chest pain radiating to the left arm, sweating heavily, for 30 minutes."

**[Action: Submit, show RED triage]**

> "Immediately: RED triage. Emergency keywords detected. Referral flagged for cardiology. The safety guardrails override any lower triage the model might suggest. Mandatory disclaimers are attached."

> "This patient jumps to the front of the queue."

---

## Scene 5: Multilingual Voice Input (2:45–3:15)

**[Action: Switch to voice input, select Hindi]**

> "60% of PHC patients speak Hindi or a regional language. SvasthyaSathi supports voice input via Whisper."

**[Action: Simulate Hindi voice input]**

> "The patient speaks in Hindi: 'Mujhe teen din se bukhar hai' — 'I've had fever for three days.' The system transcribes, translates using a 53-term medical glossary, and runs the full pipeline."

---

## Scene 6: Technical Highlights (3:15–3:45)

**[Slide: Technical stats]**

> "Under the hood:"
> - "Gemma 4 26B-A4B with 4-bit NF4 quantization — fits in 13 GB VRAM"
> - "5 clinical tools orchestrated via native function calling"
> - "148 tests passing across 8 modules"
> - "AES-256 encryption for all patient data"
> - "FHIR R4 bundles for interoperability with hospital systems"
> - "100 clinical vignettes for evaluation"

---

## Scene 7: Safety & Ethics (3:45–4:15)

**[Slide: Safety measures]**

> "Safety is not optional in healthcare AI."
> - "The system never diagnoses or prescribes — it triages and documents."
> - "Emergency keywords trigger safety overrides that cannot be suppressed by the model."
> - "Confidence scoring flags uncertain cases for human review."
> - "All data stays on-device — no cloud, no telemetry."
> - "Every output includes disclaimers reminding the healthcare worker that this is a suggestion, not a directive."

---

## Scene 8: Closing (4:15–4:30)

**[Slide: Title card with project name]**

> "SvasthyaSathi — your health companion. Built on Gemma 4, designed for the healthcare workers who need it most."

> "Thank you."

---

## Recording Notes

- Use mock mode (`SVASTHYA_INFERENCE_MODE=mock`) for consistent demo timing
- Browser: Chrome, 1920x1080 resolution
- Terminal visible for startup commands
- Highlight triage color badges in the UI
- Show SOAP note expanding for the common case
- Show emergency alert animation for the red triage case
