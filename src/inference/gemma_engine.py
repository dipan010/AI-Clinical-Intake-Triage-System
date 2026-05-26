"""Gemma 4 inference engine with FULL / MOCK / API modes.

The MockGemmaModel provides realistic clinical responses for 10+ complaint types,
enabling full pipeline demos without a GPU.
"""

from __future__ import annotations

import logging
import time
from typing import Any

from src.config import InferenceMode, Settings, settings
from src.inference.prompts import (
    EMERGENCY_OVERRIDE_PROMPT,
    build_followup_prompt,
    build_intake_prompt,
    build_system_prompt_with_tools,
    format_tool_call_for_gemma,
    parse_tool_call_from_gemma,
)
from src.inference.tool_definitions import ToolRegistry

logger = logging.getLogger(__name__)


# ─── Mock responses for 10+ complaint types ────────────────────────────────────

MOCK_RESPONSES: dict[str, dict[str, Any]] = {
    "fever": {
        "symptom_extract": {
            "chief_complaint": "Fever with body ache",
            "duration": "3 days",
            "severity": "moderate",
            "associated_symptoms": ["body ache", "headache", "loss of appetite"],
            "vital_signs": {"temperature": "101.2F", "pulse": "92bpm"},
        },
        "triage_classify": {
            "triage_level": "yellow",
            "icpc2_code": "A03",
            "reasoning": "Moderate fever for 3 days without danger signs. Needs evaluation but not immediately life-threatening. Monitor for dengue/malaria in endemic area.",
            "referral_needed": False,
        },
        "soap_note_generate": {
            "subjective": "Patient presents with fever for 3 days accompanied by body ache, headache, and loss of appetite. No cough, breathlessness, or rash reported.",
            "objective": "Temperature 101.2F, Pulse 92bpm. Patient appears mildly dehydrated. No jaundice, no rash, no lymphadenopathy.",
            "assessment": "Acute febrile illness, likely viral (ICPC-2 A03). Differentials: dengue, malaria, typhoid in endemic setting.",
            "plan": "1. Paracetamol 500mg TDS for fever\n2. ORS for hydration\n3. CBC, peripheral smear, NS1 antigen if available\n4. Return immediately if: rash, bleeding, persistent vomiting, severe abdominal pain\n5. Follow-up in 3 days if fever persists",
            "follow_up_days": 3,
        },
    },
    "cough": {
        "symptom_extract": {
            "chief_complaint": "Persistent cough with phlegm",
            "duration": "1 week",
            "severity": "moderate",
            "associated_symptoms": ["phlegm production", "mild sore throat", "low-grade fever"],
            "vital_signs": {"temperature": "99.8F", "respiratory_rate": "18/min"},
        },
        "triage_classify": {
            "triage_level": "green",
            "icpc2_code": "R05",
            "reasoning": "Productive cough for 1 week with low-grade fever, no breathlessness or hemoptysis. Likely upper respiratory infection.",
            "referral_needed": False,
        },
        "soap_note_generate": {
            "subjective": "Patient reports cough with yellowish phlegm for 1 week. Mild sore throat, low-grade fever. No breathlessness, no hemoptysis, no chest pain.",
            "objective": "Temperature 99.8F, RR 18/min. Throat mildly congested. Bilateral air entry present, no crackles.",
            "assessment": "Acute upper respiratory tract infection (ICPC-2 R05). If cough >2 weeks, screen for TB.",
            "plan": "1. Warm saline gargles\n2. Antihistamine for symptomatic relief\n3. Paracetamol if fever\n4. Return if cough persists >2 weeks, hemoptysis, breathlessness, or weight loss\n5. TB screening if cough >2 weeks",
            "follow_up_days": 7,
        },
    },
    "chest_pain": {
        "symptom_extract": {
            "chief_complaint": "Severe chest pain radiating to left arm",
            "duration": "1 hour",
            "severity": "severe",
            "associated_symptoms": ["sweating", "left arm pain", "nausea", "anxiety"],
            "vital_signs": {"pulse": "110bpm", "bp": "160/100mmHg"},
        },
        "triage_classify": {
            "triage_level": "red",
            "icpc2_code": "K74",
            "reasoning": "Acute severe chest pain with radiation to left arm, sweating, and nausea — classic acute coronary syndrome presentation. EMERGENCY.",
            "referral_needed": True,
            "referral_specialty": "Cardiology / Emergency Medicine",
        },
        "soap_note_generate": {
            "subjective": "55-year-old patient presents with sudden-onset severe crushing chest pain for 1 hour, radiating to left arm. Associated profuse sweating, nausea. History of hypertension.",
            "objective": "Pulse 110bpm, BP 160/100mmHg. Patient diaphoretic, anxious. ECG to be done STAT.",
            "assessment": "Suspected Acute Coronary Syndrome (ICPC-2 K74). EMERGENCY — requires immediate evaluation and probable referral.",
            "plan": "1. IMMEDIATE: Aspirin 325mg chewable STAT (if no allergy)\n2. Sublingual nitroglycerine if available\n3. ECG STAT\n4. IV access\n5. URGENT REFERRAL to nearest facility with cardiac care\n6. Monitor vitals every 5 minutes\n7. Keep patient at rest, nil per oral",
            "follow_up_days": 1,
        },
    },
    "abdominal_pain": {
        "symptom_extract": {
            "chief_complaint": "Abdominal pain with vomiting",
            "duration": "2 days",
            "severity": "moderate",
            "associated_symptoms": ["vomiting", "nausea", "loose stools"],
            "vital_signs": {"temperature": "100.4F", "pulse": "88bpm"},
        },
        "triage_classify": {
            "triage_level": "yellow",
            "icpc2_code": "D01",
            "reasoning": "Abdominal pain with vomiting for 2 days. Need to rule out surgical abdomen. Assess hydration status.",
            "referral_needed": False,
        },
        "soap_note_generate": {
            "subjective": "Patient reports abdominal pain and vomiting for 2 days. 3-4 episodes of loose stools per day. No blood in stools. Decreased oral intake.",
            "objective": "Temperature 100.4F, Pulse 88bpm. Mild abdominal tenderness, no rigidity, no guarding. Bowel sounds present.",
            "assessment": "Acute gastroenteritis (ICPC-2 D01). Monitor for dehydration.",
            "plan": "1. ORS for rehydration\n2. Zinc supplementation\n3. Ondansetron for vomiting if needed\n4. Bland diet as tolerated\n5. Return if: blood in stools, severe pain, unable to keep fluids down, high fever",
            "follow_up_days": 2,
        },
    },
    "skin_rash": {
        "symptom_extract": {
            "chief_complaint": "Itchy skin rash on arms and legs",
            "duration": "5 days",
            "severity": "mild",
            "associated_symptoms": ["itching", "redness", "dry skin patches"],
            "vital_signs": {},
        },
        "triage_classify": {
            "triage_level": "green",
            "icpc2_code": "S06",
            "reasoning": "Localized skin rash for 5 days, mild severity, no systemic symptoms. Non-urgent dermatological evaluation.",
            "referral_needed": False,
        },
        "soap_note_generate": {
            "subjective": "Patient reports itchy rash on arms and legs for 5 days. No new soaps/detergents. No fever. No similar complaints in family members.",
            "objective": "Erythematous papular rash on bilateral forearms and legs. Mild excoriation marks from scratching. No vesicles, no pustules.",
            "assessment": "Contact dermatitis or eczema (ICPC-2 S06). Differential: scabies, fungal infection.",
            "plan": "1. Calamine lotion for symptomatic relief\n2. Antihistamine (cetirizine) for itching\n3. Moisturizer for dry patches\n4. Avoid scratching\n5. Return if rash spreads, blisters form, or fever develops",
            "follow_up_days": 7,
        },
    },
    "headache": {
        "symptom_extract": {
            "chief_complaint": "Severe headache with sensitivity to light",
            "duration": "1 day",
            "severity": "moderate",
            "associated_symptoms": ["photophobia", "nausea", "throbbing pain"],
            "vital_signs": {"bp": "130/85mmHg"},
        },
        "triage_classify": {
            "triage_level": "yellow",
            "icpc2_code": "N01",
            "reasoning": "Severe headache with photophobia needs evaluation to rule out meningitis and other serious causes. Likely migraine but needs assessment.",
            "referral_needed": False,
        },
        "soap_note_generate": {
            "subjective": "Patient reports severe throbbing headache for 1 day with sensitivity to light and nausea. No fever, no neck stiffness, no recent trauma.",
            "objective": "BP 130/85mmHg. No neck rigidity, no papilledema. Neurological exam grossly normal.",
            "assessment": "Migraine headache (ICPC-2 N01). Rule out meningitis, SAH if first severe episode.",
            "plan": "1. Paracetamol/Ibuprofen for pain\n2. Rest in dark, quiet room\n3. Adequate hydration\n4. Return IMMEDIATELY if: neck stiffness, fever, worst headache of life, confusion, weakness",
            "follow_up_days": 3,
        },
    },
    "pregnancy": {
        "symptom_extract": {
            "chief_complaint": "Routine antenatal checkup, 7 months pregnant",
            "duration": "ongoing pregnancy - 28 weeks",
            "severity": "mild",
            "associated_symptoms": ["mild swelling in feet", "occasional backache"],
            "vital_signs": {"bp": "120/80mmHg", "weight": "65kg"},
        },
        "triage_classify": {
            "triage_level": "green",
            "icpc2_code": "W78",
            "reasoning": "Routine ANC visit at 28 weeks. BP normal, no danger signs. Standard antenatal care.",
            "referral_needed": False,
        },
        "soap_note_generate": {
            "subjective": "28-week pregnant woman presents for routine antenatal check. Reports mild pedal edema and occasional backache. No headache, no blurred vision, no vaginal bleeding, good fetal movements.",
            "objective": "BP 120/80mmHg, Weight 65kg. Fundal height corresponds to dates. Fetal heart sounds present and regular.",
            "assessment": "Normal pregnancy at 28 weeks (ICPC-2 W78). No complications detected.",
            "plan": "1. Continue iron and folic acid supplementation\n2. TT vaccination if due\n3. Blood glucose screening for GDM\n4. Dietary advice — protein-rich diet\n5. Danger signs counseling: headache, blurred vision, severe abdominal pain, reduced fetal movements, vaginal bleeding\n6. Next visit in 2 weeks",
            "follow_up_days": 14,
        },
    },
    "diabetes": {
        "symptom_extract": {
            "chief_complaint": "Diabetes follow-up, increased thirst and frequent urination",
            "duration": "2 weeks worsening",
            "severity": "moderate",
            "associated_symptoms": ["polydipsia", "polyuria", "fatigue", "blurred vision"],
            "vital_signs": {"bp": "140/90mmHg", "blood_sugar_fasting": "220mg/dL"},
        },
        "triage_classify": {
            "triage_level": "yellow",
            "icpc2_code": "T90",
            "reasoning": "Known diabetic with uncontrolled blood sugar (fasting 220mg/dL). Needs medication review. Not an emergency but requires prompt attention.",
            "referral_needed": False,
        },
        "soap_note_generate": {
            "subjective": "Known Type 2 DM patient on metformin 500mg BD. Reports increased thirst and urination for 2 weeks. Fatigue and occasional blurred vision. Diet compliance poor.",
            "objective": "BP 140/90mmHg, Fasting blood sugar 220mg/dL. BMI to be calculated. Foot exam: no ulcers.",
            "assessment": "Uncontrolled Type 2 Diabetes Mellitus (ICPC-2 T90). Hypertension noted. Need HbA1c and renal function tests.",
            "plan": "1. Increase metformin to 1000mg BD if tolerated\n2. Consider adding glimepiride if HbA1c >8%\n3. BP management review\n4. Dietary counseling — reduce refined carbs\n5. HbA1c, serum creatinine, urine microalbumin\n6. Fundus exam referral\n7. Follow-up in 2 weeks with reports",
            "follow_up_days": 14,
        },
    },
    "injury": {
        "symptom_extract": {
            "chief_complaint": "Cut wound on right hand from farming tool",
            "duration": "3 hours ago",
            "severity": "moderate",
            "associated_symptoms": ["bleeding", "pain", "swelling around wound"],
            "vital_signs": {},
        },
        "triage_classify": {
            "triage_level": "yellow",
            "icpc2_code": "S18",
            "reasoning": "Open wound needing assessment for depth, tendon injury, and tetanus status. Active bleeding reported.",
            "referral_needed": False,
        },
        "soap_note_generate": {
            "subjective": "Patient sustained a cut wound on right hand from a farming tool 3 hours ago. Bleeding has reduced but not stopped completely. Pain at wound site.",
            "objective": "3cm laceration on right palm, moderate depth. Active oozing. No tendon exposure visible. Finger movements intact. No foreign body seen.",
            "assessment": "Laceration right hand (ICPC-2 S18). Needs wound toilet and possible suturing. Tetanus prophylaxis to be assessed.",
            "plan": "1. Wound irrigation with normal saline\n2. Assess depth — suture if >1cm deep\n3. Tetanus toxoid if last dose >5 years ago\n4. Antibiotic: Amoxicillin if contaminated wound\n5. Dressing with sterile gauze\n6. Return for dressing change in 2 days\n7. Return if: increasing redness, pus, fever, or numbness in fingers",
            "follow_up_days": 2,
        },
    },
    "eye_problem": {
        "symptom_extract": {
            "chief_complaint": "Red eyes with watery discharge",
            "duration": "2 days",
            "severity": "mild",
            "associated_symptoms": ["itching", "tearing", "gritty sensation"],
            "vital_signs": {},
        },
        "triage_classify": {
            "triage_level": "green",
            "icpc2_code": "F70",
            "reasoning": "Bilateral eye redness with watery discharge — likely viral conjunctivitis. Not vision-threatening but contagious.",
            "referral_needed": False,
        },
        "soap_note_generate": {
            "subjective": "Patient reports bilateral red eyes for 2 days with watery discharge and itching. No pain, no visual blurring, no photophobia. Family member had similar complaint last week.",
            "objective": "Bilateral conjunctival injection. Watery discharge. Pupils equal and reactive. Visual acuity grossly normal.",
            "assessment": "Acute viral conjunctivitis (ICPC-2 F70). Highly contagious.",
            "plan": "1. Cold compresses for comfort\n2. Lubricating eye drops\n3. Hand hygiene — frequent handwashing\n4. Avoid touching/rubbing eyes\n5. Avoid sharing towels/pillows\n6. Return if: pain, visual changes, purulent discharge, or no improvement in 5 days",
            "follow_up_days": 5,
        },
    },
}

# Fallback for unrecognized complaints
DEFAULT_MOCK = {
    "symptom_extract": {
        "chief_complaint": "General complaint requiring evaluation",
        "duration": "unknown",
        "severity": "moderate",
        "associated_symptoms": [],
        "vital_signs": {},
    },
    "triage_classify": {
        "triage_level": "yellow",
        "icpc2_code": "A99",
        "reasoning": "Unclassified complaint requiring clinical evaluation. Defaulting to yellow for safety.",
        "referral_needed": False,
    },
    "soap_note_generate": {
        "subjective": "Patient presents with complaint requiring further evaluation.",
        "objective": "Vitals to be recorded. Physical examination to be performed by clinician.",
        "assessment": "Requires clinical evaluation for proper assessment (ICPC-2 A99).",
        "plan": "1. Complete physical examination\n2. Relevant investigations as indicated\n3. Follow-up as clinically appropriate",
        "follow_up_days": 7,
    },
}

MOCK_IMAGE_RESPONSE = {
    "body_region": "Left forearm, anterior surface",
    "observed_features": [
        "Erythematous papular rash",
        "Approximately 3cm diameter affected area",
        "Mild surrounding edema",
        "No vesicles or pustules visible",
    ],
    "suggested_differentials": [
        "Contact dermatitis",
        "Insect bite reaction",
        "Early fungal infection",
    ],
    "confidence_level": "medium",
    "disclaimer": (
        "AI image analysis is for clinical decision support only. "
        "It does NOT constitute a diagnosis. A qualified healthcare "
        "professional must examine the patient for definitive assessment."
    ),
}

MOCK_DRUG_INTERACTION = {
    "current_medications": [],
    "proposed_medication": "",
    "interactions": [],
    "overall_risk": "none",
    "recommendation": "No significant interactions identified. Standard precautions apply.",
}


# ─── Mock Gemma Model ──────────────────────────────────────────────────────────

class MockGemmaModel:
    """Mock model that returns realistic clinical responses without GPU."""

    COMPLAINT_KEYWORDS: dict[str, str] = {
        "fever": "fever",
        "bukhar": "fever",
        "temperature": "fever",
        "cough": "cough",
        "khansi": "cough",
        "chest pain": "chest_pain",
        "seena": "chest_pain",
        "heart": "chest_pain",
        "abdominal": "abdominal_pain",
        "stomach": "abdominal_pain",
        "pet": "abdominal_pain",
        "vomit": "abdominal_pain",
        "ulti": "abdominal_pain",
        "rash": "skin_rash",
        "skin": "skin_rash",
        "itching": "skin_rash",
        "kharish": "skin_rash",
        "headache": "headache",
        "sir dard": "headache",
        "migraine": "headache",
        "pregnant": "pregnancy",
        "antenatal": "pregnancy",
        "ANC": "pregnancy",
        "garbhvati": "pregnancy",
        "diabetes": "diabetes",
        "sugar": "diabetes",
        "madhumeh": "diabetes",
        "wound": "injury",
        "cut": "injury",
        "injury": "injury",
        "chot": "injury",
        "fracture": "injury",
        "eye": "eye_problem",
        "aankh": "eye_problem",
        "vision": "eye_problem",
        "conjunctiv": "eye_problem",
    }

    def _detect_complaint_type(self, text: str) -> str:
        text_lower = text.lower()
        for keyword, complaint_type in self.COMPLAINT_KEYWORDS.items():
            if keyword in text_lower:
                return complaint_type
        return "default"

    def generate_tool_response(self, complaint: str, tool_name: str) -> dict:
        """Generate a mock tool response based on the complaint type."""
        complaint_type = self._detect_complaint_type(complaint)
        responses = MOCK_RESPONSES.get(complaint_type, DEFAULT_MOCK)
        if tool_name == "image_describe":
            return MOCK_IMAGE_RESPONSE.copy()
        if tool_name == "drug_interaction_check":
            return MOCK_DRUG_INTERACTION.copy()
        return responses.get(tool_name, DEFAULT_MOCK.get(tool_name, {})).copy()

    def _extract_called_tools(self, messages: list[dict]) -> set[str]:
        """Extract tool names that have already been called (from assistant messages)."""
        called = set()
        for msg in messages:
            if msg.get("role") == "assistant":
                content = msg.get("content", "") or ""
                parsed = parse_tool_call_from_gemma(content)
                if parsed:
                    called.add(parsed[0])
        return called

    def generate(self, messages: list[dict], tools: list[dict] | None = None,
                 max_tokens: int = 1024, temperature: float = 0.3) -> str:
        """Generate a mock response with tool call format."""
        user_text = ""
        for msg in reversed(messages):
            if msg.get("role") == "user":
                user_text = msg.get("content", "")
                break

        called_tools = self._extract_called_tools(messages)

        # Determine which tool to call based on what's already been called
        if "symptom_extract" not in called_tools:
            tool_name = "symptom_extract"
        elif "triage_classify" not in called_tools:
            tool_name = "triage_classify"
        elif "drug_interaction_check" in user_text.lower() or "drug_interaction" in user_text.lower():
            tool_name = "drug_interaction_check"
        elif "image_describe" in user_text.lower() or "image" in user_text.lower():
            tool_name = "image_describe"
        elif "soap_note_generate" not in called_tools:
            tool_name = "soap_note_generate"
        else:
            tool_name = "soap_note_generate"

        # Find the original complaint in the conversation
        complaint = ""
        for msg in messages:
            if msg.get("role") == "user":
                complaint = msg.get("content", "")
                break

        response_data = self.generate_tool_response(complaint, tool_name)
        return format_tool_call_for_gemma(tool_name, response_data)


# ─── Gemma Engine ───────────────────────────────────────────────────────────────

class GemmaEngine:
    """Main inference engine supporting FULL, MOCK, and API modes."""

    def __init__(self, config: Settings | None = None) -> None:
        self.config = config or settings
        self.mode = self.config.inference_mode
        self.model = None
        self.tokenizer = None
        self.registry = ToolRegistry()
        self._mock = MockGemmaModel()
        self._loaded = False

        if self.mode == InferenceMode.FULL:
            self._load_full_model()
        elif self.mode == InferenceMode.MOCK:
            self._loaded = True
            logger.info("GemmaEngine initialized in MOCK mode")
        elif self.mode == InferenceMode.API:
            self._loaded = True
            logger.info(f"GemmaEngine initialized in API mode ({self.config.api_endpoint})")

    def _load_full_model(self) -> None:
        """Load the real Gemma 4 model via transformers with 4-bit quantization."""
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
            )

            logger.info(f"Loading model: {self.config.model_hf_name}")
            self.tokenizer = AutoTokenizer.from_pretrained(self.config.model_hf_name)
            self.model = AutoModelForCausalLM.from_pretrained(
                self.config.model_hf_name,
                quantization_config=bnb_config,
                device_map="auto",
            )
            self._loaded = True
            logger.info("Model loaded successfully in FULL mode")
        except Exception as e:
            logger.warning(f"Failed to load model in FULL mode: {e}. Falling back to MOCK.")
            self.mode = InferenceMode.MOCK
            self._loaded = True

    def generate(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> str:
        """Run inference. Returns the raw model response string."""
        max_tokens = max_tokens or self.config.max_tokens
        temperature = temperature or self.config.temperature

        if self.mode == InferenceMode.MOCK:
            return self._mock.generate(messages, tools, max_tokens, temperature)

        if self.mode == InferenceMode.API:
            return self._generate_api(messages, tools, max_tokens, temperature)

        return self._generate_full(messages, tools, max_tokens, temperature)

    def _generate_full(
        self, messages: list[dict], tools: list[dict] | None,
        max_tokens: int, temperature: float,
    ) -> str:
        """Generate using the real model via transformers."""
        import torch

        # Build the prompt with tool definitions
        system_content = build_system_prompt_with_tools(self.registry.schemas_json())
        full_messages = [{"role": "system", "content": system_content}] + messages

        input_text = self.tokenizer.apply_chat_template(
            full_messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.tokenizer(input_text, return_tensors="pt").to(self.model.device)

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_tokens,
                temperature=temperature,
                top_p=self.config.top_p,
                top_k=self.config.top_k,
                do_sample=temperature > 0,
            )

        response = self.tokenizer.decode(
            outputs[0][inputs["input_ids"].shape[1]:],
            skip_special_tokens=True,
        )
        return response

    def _generate_api(
        self, messages: list[dict], tools: list[dict] | None,
        max_tokens: int, temperature: float,
    ) -> str:
        """Generate using a remote API endpoint (e.g., Ollama)."""
        import httpx

        system_content = build_system_prompt_with_tools(self.registry.schemas_json())
        full_messages = [{"role": "system", "content": system_content}] + messages

        payload = {
            "model": self.config.api_model_name,
            "messages": full_messages,
            "stream": False,
            "options": {
                "num_predict": max_tokens,
                "temperature": temperature,
            },
        }

        response = httpx.post(
            f"{self.config.api_endpoint}/api/chat",
            json=payload,
            timeout=120.0,
        )
        response.raise_for_status()
        data = response.json()
        return data.get("message", {}).get("content", "")

    def run_tool_chain(
        self,
        complaint: str,
        language: str = "en",
        image_b64: str | None = None,
        current_meds: list[str] | None = None,
    ) -> dict:
        """Orchestrate the full multi-turn tool-calling pipeline.

        Returns a structured dict with all results + processing time.
        """
        start_time = time.time()
        current_meds = current_meds or []
        results: dict[str, Any] = {
            "symptoms": None,
            "triage": None,
            "soap_note": None,
            "image_analysis": None,
            "drug_interactions": None,
            "warnings": [],
        }

        messages = [
            {"role": "user", "content": build_intake_prompt(complaint, language, bool(image_b64), current_meds)},
        ]

        # Step 1: Symptom Extract
        response = self.generate(messages, self.registry.all_schemas())
        parsed = parse_tool_call_from_gemma(response)
        if parsed:
            tool_name, args = parsed
            if tool_name == "symptom_extract":
                valid, errors = self.registry.validate_tool_output(tool_name, args)
                if not valid:
                    results["warnings"].extend(errors)
                results["symptoms"] = args
                messages.append({"role": "assistant", "content": response})
                messages.append({"role": "user", "content": build_followup_prompt(args, "triage_classify")})
            else:
                results["symptoms"] = args
                results["warnings"].append(f"Expected symptom_extract but got {tool_name}")

        # Step 2: Triage Classify
        response = self.generate(messages, self.registry.all_schemas())
        parsed = parse_tool_call_from_gemma(response)
        if parsed:
            tool_name, args = parsed
            results["triage"] = args
            messages.append({"role": "assistant", "content": response})

            # Emergency override
            triage_level = args.get("triage_level", "yellow")
            if triage_level == "red":
                results["warnings"].append(EMERGENCY_OVERRIDE_PROMPT)

        # Step 3: Image analysis (if image provided)
        if image_b64:
            messages.append({"role": "user", "content": build_followup_prompt(
                results.get("triage", {}), "image_describe"
            )})
            response = self.generate(messages, self.registry.all_schemas())
            parsed = parse_tool_call_from_gemma(response)
            if parsed:
                _, args = parsed
                results["image_analysis"] = args
                messages.append({"role": "assistant", "content": response})

        # Step 4: Drug interaction check (if medications provided)
        if current_meds:
            messages.append({"role": "user", "content": build_followup_prompt(
                results.get("triage", {}), "drug_interaction_check"
            )})
            response = self.generate(messages, self.registry.all_schemas())
            parsed = parse_tool_call_from_gemma(response)
            if parsed:
                _, args = parsed
                if isinstance(args.get("interactions"), list):
                    args["current_medications"] = current_meds
                results["drug_interactions"] = args
                messages.append({"role": "assistant", "content": response})

        # Step 5: SOAP Note
        messages.append({"role": "user", "content": build_followup_prompt(
            {
                "symptoms": results.get("symptoms", {}),
                "triage": results.get("triage", {}),
            },
            "soap_note_generate",
        )})
        response = self.generate(messages, self.registry.all_schemas())
        parsed = parse_tool_call_from_gemma(response)
        if parsed:
            _, args = parsed
            results["soap_note"] = args

        results["processing_time_seconds"] = round(time.time() - start_time, 3)
        return results

    def health_check(self) -> dict:
        """Return model status, mode, memory usage."""
        info = {
            "status": "ok" if self._loaded else "not_loaded",
            "mode": self.mode.value,
            "model_loaded": self._loaded,
        }
        if self.mode == InferenceMode.FULL and self.model is not None:
            try:
                import torch
                if torch.cuda.is_available():
                    info["gpu_memory_allocated_mb"] = round(
                        torch.cuda.memory_allocated() / 1024 / 1024, 1
                    )
            except ImportError:
                pass
        return info
