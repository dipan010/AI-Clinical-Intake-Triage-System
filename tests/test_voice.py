"""Tests for voice STT and translation."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.voice.stt import MOCK_TRANSCRIPTIONS, SpeechToText
from src.voice.translate import MEDICAL_GLOSSARY, PHRASE_TRANSLATIONS, Translator


class TestSpeechToText:
    def setup_method(self):
        self.stt = SpeechToText()

    def test_is_mock(self):
        assert self.stt.is_mock is True

    def test_mock_transcribe_english(self):
        result = self.stt.transcribe("fake_audio_base64", language="en")
        assert "text" in result
        assert "confidence" in result
        assert result["language_detected"] == "en"
        assert len(result["text"]) > 0

    def test_mock_transcribe_hindi(self):
        result = self.stt.transcribe("fake_audio_base64", language="hi")
        assert result["language_detected"] == "hi"
        assert any(ord(c) > 0x0900 for c in result["text"])  # has Devanagari

    def test_mock_transcribe_odia(self):
        result = self.stt.transcribe("fake_audio_base64", language="or")
        assert result["language_detected"] == "or"

    def test_confidence_range(self):
        for lang in ("en", "hi", "or"):
            result = self.stt.transcribe("fake", language=lang)
            assert 0.0 <= result["confidence"] <= 1.0

    def test_mock_transcriptions_complete(self):
        assert "en" in MOCK_TRANSCRIPTIONS
        assert "hi" in MOCK_TRANSCRIPTIONS
        assert "or" in MOCK_TRANSCRIPTIONS


class TestTranslator:
    def setup_method(self):
        self.translator = Translator()

    def test_same_language_passthrough(self):
        text = "I have fever"
        assert self.translator.translate(text, "en", "en") == text

    def test_detect_hindi(self):
        assert self.translator.detect_language("मुझे बुखार है") == "hi"

    def test_detect_odia(self):
        assert self.translator.detect_language("ମୋର ଜ୍ୱର ହେଉଛି") == "or"

    def test_detect_english(self):
        assert self.translator.detect_language("I have fever") == "en"

    def test_hindi_phrase_to_english(self):
        result = self.translator.translate("मुझे बुखार है", "hi", "en")
        assert "fever" in result.lower()

    def test_english_to_hindi_glossary(self):
        result = self.translator.translate("fever", "en", "hi")
        assert "बुखार" in result

    def test_medical_glossary_completeness(self):
        assert len(MEDICAL_GLOSSARY) >= 50
        for term, translations in MEDICAL_GLOSSARY.items():
            assert "hi" in translations
            assert "or" in translations
            assert "en" in translations

    def test_phrase_translations_exist(self):
        assert "hi_to_en" in PHRASE_TRANSLATIONS
        assert "en_to_hi" in PHRASE_TRANSLATIONS
        assert len(PHRASE_TRANSLATIONS["hi_to_en"]) >= 15
