"""Speech-to-text using OpenAI Whisper with mock fallback."""

from __future__ import annotations

import base64
import logging
import tempfile
from pathlib import Path

logger = logging.getLogger(__name__)


# Predefined mock transcriptions for demo
MOCK_TRANSCRIPTIONS = {
    "hi": {
        "text": "मुझे तीन दिन से बुखार है और शरीर में दर्द हो रहा है",
        "language_detected": "hi",
        "confidence": 0.92,
    },
    "or": {
        "text": "ମୋର ତିନି ଦିନ ହେଲା ଜ୍ୱର ହେଉଛି ଏବଂ ଗା ବିନ୍ଧୁଛି",
        "language_detected": "or",
        "confidence": 0.88,
    },
    "en": {
        "text": "I have been having fever for three days with body pain and headache",
        "language_detected": "en",
        "confidence": 0.95,
    },
}


class SpeechToText:
    """Whisper-based speech-to-text with automatic mock fallback."""

    def __init__(self, model_size: str = "tiny") -> None:
        self.model_size = model_size
        self._model = None
        self._use_mock = False

        try:
            import whisper
            self._model = whisper.load_model(model_size)
            logger.info(f"Whisper model '{model_size}' loaded successfully")
        except (ImportError, Exception) as e:
            logger.info(f"Whisper not available ({e}), using mock STT")
            self._use_mock = True

    @property
    def is_mock(self) -> bool:
        return self._use_mock

    def transcribe(self, audio_b64: str, language: str = "hi") -> dict:
        """Transcribe base64-encoded audio.

        Returns: {"text": str, "language_detected": str, "confidence": float}
        """
        if self._use_mock:
            return self._mock_transcribe(language)

        # Decode base64 audio to temp file
        audio_bytes = base64.b64decode(audio_b64)
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            f.write(audio_bytes)
            temp_path = f.name

        try:
            result = self._model.transcribe(
                temp_path,
                language=language if language != "or" else None,
            )
            return {
                "text": result.get("text", "").strip(),
                "language_detected": result.get("language", language),
                "confidence": self._estimate_confidence(result),
            }
        finally:
            Path(temp_path).unlink(missing_ok=True)

    def transcribe_file(self, audio_path: str, language: str = "hi") -> dict:
        """Transcribe from a file path."""
        if self._use_mock:
            return self._mock_transcribe(language)

        result = self._model.transcribe(
            audio_path,
            language=language if language != "or" else None,
        )
        return {
            "text": result.get("text", "").strip(),
            "language_detected": result.get("language", language),
            "confidence": self._estimate_confidence(result),
        }

    def _mock_transcribe(self, language: str) -> dict:
        """Return a predefined transcription for demo purposes."""
        return MOCK_TRANSCRIPTIONS.get(language, MOCK_TRANSCRIPTIONS["hi"]).copy()

    def _estimate_confidence(self, result: dict) -> float:
        """Estimate transcription confidence from Whisper output."""
        segments = result.get("segments", [])
        if not segments:
            return 0.5
        avg_logprob = sum(s.get("avg_logprob", -1.0) for s in segments) / len(segments)
        # Convert log probability to 0-1 scale (higher is better)
        import math
        confidence = math.exp(avg_logprob)
        return round(min(max(confidence, 0.0), 1.0), 2)
