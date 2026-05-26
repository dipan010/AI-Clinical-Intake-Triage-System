"""Multilingual translation with medical glossary for consistent clinical term translation."""

from __future__ import annotations

import logging
import re

logger = logging.getLogger(__name__)

# Medical glossary: 50+ terms in Hindi/Odia/English
MEDICAL_GLOSSARY: dict[str, dict[str, str]] = {
    # Symptoms
    "fever": {"hi": "बुखार", "or": "ଜ୍ୱର", "en": "fever"},
    "cough": {"hi": "खांसी", "or": "କାଶ", "en": "cough"},
    "cold": {"hi": "सर्दी", "or": "ଥଣ୍ଡା", "en": "cold"},
    "headache": {"hi": "सिरदर्द", "or": "ମୁଣ୍ଡ ବିନ୍ଧା", "en": "headache"},
    "body ache": {"hi": "शरीर में दर्द", "or": "ଗା ବିନ୍ଧା", "en": "body ache"},
    "stomach ache": {"hi": "पेट दर्द", "or": "ପେଟ ବିନ୍ଧା", "en": "stomach ache"},
    "chest pain": {"hi": "सीने में दर्द", "or": "ଛାତି ବିନ୍ଧା", "en": "chest pain"},
    "vomiting": {"hi": "उल्टी", "or": "ବାନ୍ତି", "en": "vomiting"},
    "nausea": {"hi": "मतली", "or": "ବାନ୍ତି ଲାଗିବା", "en": "nausea"},
    "diarrhea": {"hi": "दस्त", "or": "ତରଳ ଝାଡ଼ା", "en": "diarrhea"},
    "constipation": {"hi": "कब्ज", "or": "କୋଷ୍ଠକାଠିନ୍ୟ", "en": "constipation"},
    "breathing difficulty": {"hi": "सांस लेने में तकलीफ", "or": "ନିଶ୍ୱାସ ନେବାରେ କଷ୍ଟ", "en": "breathing difficulty"},
    "dizziness": {"hi": "चक्कर आना", "or": "ମୁଣ୍ଡ ବୁଲାଇବା", "en": "dizziness"},
    "fatigue": {"hi": "थकान", "or": "ଥକ୍କା", "en": "fatigue"},
    "weakness": {"hi": "कमजोरी", "or": "ଦୁର୍ବଳତା", "en": "weakness"},
    "swelling": {"hi": "सूजन", "or": "ଫୁଲା", "en": "swelling"},
    "rash": {"hi": "दाने", "or": "ଦାନା", "en": "rash"},
    "itching": {"hi": "खुजली", "or": "ଚୁଲକାଣି", "en": "itching"},
    "bleeding": {"hi": "खून बहना", "or": "ରକ୍ତସ୍ରାବ", "en": "bleeding"},
    "pain": {"hi": "दर्द", "or": "ବିନ୍ଧା", "en": "pain"},
    "burning": {"hi": "जलन", "or": "ଜଳାପୋଡ଼ା", "en": "burning"},
    "weight loss": {"hi": "वजन कम होना", "or": "ଓଜନ କମିବା", "en": "weight loss"},
    "loss of appetite": {"hi": "भूख न लगना", "or": "ଖାଇବାକୁ ଇଚ୍ଛା ନ ହେବା", "en": "loss of appetite"},
    "joint pain": {"hi": "जोड़ों में दर्द", "or": "ଗଣ୍ଠି ବିନ୍ଧା", "en": "joint pain"},
    "back pain": {"hi": "कमर दर्द", "or": "ପିଠି ବିନ୍ଧା", "en": "back pain"},
    # Conditions
    "diabetes": {"hi": "मधुमेह", "or": "ମଧୁମେହ", "en": "diabetes"},
    "hypertension": {"hi": "उच्च रक्तचाप", "or": "ଉଚ୍ଚ ରକ୍ତଚାପ", "en": "hypertension"},
    "malaria": {"hi": "मलेरिया", "or": "ମ୍ୟାଲେରିଆ", "en": "malaria"},
    "dengue": {"hi": "डेंगू", "or": "ଡେଙ୍ଗୁ", "en": "dengue"},
    "typhoid": {"hi": "टाइफाइड", "or": "ଟାଇଫଏଡ୍", "en": "typhoid"},
    "tuberculosis": {"hi": "क्षय रोग", "or": "ଯକ୍ଷ୍ମା", "en": "tuberculosis"},
    "asthma": {"hi": "दमा", "or": "ଦମା", "en": "asthma"},
    "anemia": {"hi": "खून की कमी", "or": "ରକ୍ତହୀନତା", "en": "anemia"},
    "pregnancy": {"hi": "गर्भावस्था", "or": "ଗର୍ଭାବସ୍ଥା", "en": "pregnancy"},
    "infection": {"hi": "संक्रमण", "or": "ସଂକ୍ରମଣ", "en": "infection"},
    # Body parts
    "head": {"hi": "सिर", "or": "ମୁଣ୍ଡ", "en": "head"},
    "eye": {"hi": "आँख", "or": "ଆଖି", "en": "eye"},
    "ear": {"hi": "कान", "or": "କାନ", "en": "ear"},
    "throat": {"hi": "गला", "or": "ଗଳା", "en": "throat"},
    "chest": {"hi": "छाती", "or": "ଛାତି", "en": "chest"},
    "stomach": {"hi": "पेट", "or": "ପେଟ", "en": "stomach"},
    "hand": {"hi": "हाथ", "or": "ହାତ", "en": "hand"},
    "leg": {"hi": "पैर", "or": "ଗୋଡ଼", "en": "leg"},
    "skin": {"hi": "त्वचा", "or": "ଚର୍ମ", "en": "skin"},
    # Clinical terms
    "medicine": {"hi": "दवाई", "or": "ଔଷଧ", "en": "medicine"},
    "injection": {"hi": "इंजेक्शन", "or": "ଇଞ୍ଜେକ୍ସନ", "en": "injection"},
    "tablet": {"hi": "गोली", "or": "ଟାବଲେଟ୍", "en": "tablet"},
    "blood pressure": {"hi": "ब्लड प्रेशर", "or": "ବ୍ଲଡ୍ ପ୍ରେସର", "en": "blood pressure"},
    "blood test": {"hi": "खून की जांच", "or": "ରକ୍ତ ପରୀକ୍ଷା", "en": "blood test"},
    "hospital": {"hi": "अस्पताल", "or": "ଡାକ୍ତରଖାନା", "en": "hospital"},
    "doctor": {"hi": "डॉक्टर", "or": "ଡାକ୍ତର", "en": "doctor"},
    "patient": {"hi": "मरीज", "or": "ରୋଗୀ", "en": "patient"},
    "emergency": {"hi": "आपातकालीन", "or": "ଜରୁରୀକାଳୀନ", "en": "emergency"},
}

# Reverse index: non-English terms → English
_REVERSE_INDEX: dict[str, str] = {}
for eng_term, translations in MEDICAL_GLOSSARY.items():
    for lang, term in translations.items():
        if lang != "en":
            _REVERSE_INDEX[term.lower()] = eng_term

# Common Hindi medical phrase translations
PHRASE_TRANSLATIONS = {
    "hi_to_en": {
        "मुझे बुखार है": "I have fever",
        "तीन दिन से बुखार है": "I have had fever for three days",
        "शरीर में दर्द हो रहा है": "I have body ache",
        "सिर में दर्द है": "I have a headache",
        "पेट में दर्द है": "I have stomach ache",
        "उल्टी हो रही है": "I am vomiting",
        "दस्त लग रहे हैं": "I have diarrhea",
        "सांस लेने में तकलीफ है": "I have difficulty breathing",
        "खांसी आ रही है": "I am coughing",
        "चक्कर आ रहे हैं": "I am feeling dizzy",
        "खून आ रहा है": "I am bleeding",
        "सीने में दर्द है": "I have chest pain",
        "कमर में दर्द है": "I have back pain",
        "आँख लाल है": "My eye is red",
        "कान में दर्द है": "I have ear pain",
        "गर्भवती हूँ": "I am pregnant",
        "दवाई खत्म हो गई": "My medicine is finished",
        "शुगर बढ़ गई है": "My blood sugar has increased",
        "बीपी बढ़ गया है": "My blood pressure has increased",
        "बच्चे को बुखार है": "My child has fever",
    },
    "en_to_hi": {
        "I have fever": "मुझे बुखार है",
        "Take this medicine": "यह दवाई लें",
        "Come back in 3 days": "3 दिन बाद वापस आएं",
        "Go to the hospital immediately": "तुरंत अस्पताल जाएं",
        "You need a blood test": "आपको खून की जांच करानी होगी",
        "Take rest and drink fluids": "आराम करें और पानी पीते रहें",
        "This is an emergency": "यह आपातकालीन स्थिति है",
    },
}


class Translator:
    """Multilingual translator with medical glossary fallback."""

    def __init__(self) -> None:
        self._use_mock = True
        logger.info("Translator initialized in mock mode (glossary-based)")

    def translate(self, text: str, source_lang: str, target_lang: str) -> str:
        """Translate text between supported languages."""
        if source_lang == target_lang:
            return text

        # Try phrase-level match first
        key = f"{source_lang}_to_{target_lang}"
        phrases = PHRASE_TRANSLATIONS.get(key, {})
        for src_phrase, tgt_phrase in phrases.items():
            if src_phrase in text:
                text = text.replace(src_phrase, tgt_phrase)
                return text

        # Fall back to word-level glossary translation
        if target_lang == "en":
            return self._translate_to_english(text, source_lang)
        elif source_lang == "en":
            return self._translate_from_english(text, target_lang)

        # For non-English pairs, go through English
        english = self._translate_to_english(text, source_lang)
        return self._translate_from_english(english, target_lang)

    def detect_language(self, text: str) -> str:
        """Detect language from text using character analysis."""
        # Devanagari (Hindi)
        if re.search(r'[\u0900-\u097F]', text):
            return "hi"
        # Odia
        if re.search(r'[\u0B00-\u0B7F]', text):
            return "or"
        # Default to English
        return "en"

    def _translate_to_english(self, text: str, source_lang: str) -> str:
        """Translate to English using glossary."""
        result = text
        for eng_term, translations in MEDICAL_GLOSSARY.items():
            native_term = translations.get(source_lang, "")
            if native_term and native_term in result:
                result = result.replace(native_term, eng_term)
        return result

    def _translate_from_english(self, text: str, target_lang: str) -> str:
        """Translate from English using glossary."""
        result = text
        # Sort by length descending to match longer phrases first
        sorted_terms = sorted(MEDICAL_GLOSSARY.keys(), key=len, reverse=True)
        for eng_term in sorted_terms:
            native_term = MEDICAL_GLOSSARY[eng_term].get(target_lang, "")
            if native_term and eng_term.lower() in result.lower():
                # Case-insensitive replacement
                pattern = re.compile(re.escape(eng_term), re.IGNORECASE)
                result = pattern.sub(native_term, result)
        return result
