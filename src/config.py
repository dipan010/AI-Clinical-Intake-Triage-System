"""SvasthyaSathi configuration — pydantic settings with .env support and auto-detection."""

from __future__ import annotations

import os
from enum import Enum
from pathlib import Path
from typing import Optional

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


PROJECT_ROOT = Path(__file__).resolve().parent.parent


class InferenceMode(str, Enum):
    """Inference mode for the Gemma engine."""
    FULL = "full"       # Real model via transformers
    MOCK = "mock"       # Mock model for testing/demo without GPU
    API = "api"         # Remote endpoint (e.g. Ollama)


def _detect_inference_mode() -> InferenceMode:
    """Auto-detect the best inference mode based on hardware."""
    env_mode = os.environ.get("SVASTHYA_INFERENCE_MODE", "").lower()
    if env_mode:
        try:
            return InferenceMode(env_mode)
        except ValueError:
            pass
    try:
        import torch
        if torch.cuda.is_available():
            return InferenceMode.FULL
    except ImportError:
        pass
    return InferenceMode.MOCK


class Settings(BaseSettings):
    """Application settings with .env file support."""

    model_config = SettingsConfigDict(
        env_prefix="SVASTHYA_",
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- Project paths ---
    project_root: Path = PROJECT_ROOT
    data_dir: Path = Field(default_factory=lambda: PROJECT_ROOT / "data")
    models_dir: Path = Field(default_factory=lambda: PROJECT_ROOT / "models")

    # --- Model configuration ---
    model_gguf_path: str = "models/gemma-4-26b-a4b-q4km.gguf"
    model_hf_name: str = "google/gemma-4-26B-A4B-it"
    quantization_bits: int = 4
    quantization_type: str = "nf4"
    compute_dtype: str = "bfloat16"

    # --- Inference ---
    inference_mode: InferenceMode = Field(default_factory=_detect_inference_mode)
    max_tokens: int = 1024
    temperature: float = 0.3
    top_p: float = 0.9
    top_k: int = 40

    # --- API mode ---
    api_endpoint: str = "http://localhost:11434"
    api_model_name: str = "gemma4"

    # --- Database ---
    db_path: str = Field(default_factory=lambda: str(PROJECT_ROOT / "svasthya.db"))
    chroma_path: str = Field(default_factory=lambda: str(PROJECT_ROOT / ".chroma"))

    # --- Supported languages ---
    supported_languages: list[str] = ["en", "hi", "or"]
    default_language: str = "en"

    # --- Triage thresholds ---
    triage_levels: list[str] = ["green", "yellow", "orange", "red"]
    confidence_threshold_flag: float = 0.6
    confidence_threshold_low: float = 0.4

    # --- Server ---
    host: str = "0.0.0.0"
    port: int = 8000

    # --- Encryption ---
    encryption_key: Optional[str] = None

    # --- Voice ---
    whisper_model_size: str = "tiny"

    # --- FHIR Sync ---
    fhir_endpoint: str = "http://localhost:8080/fhir"

    @property
    def model_gguf_full_path(self) -> Path:
        """Full path to the GGUF model file."""
        p = Path(self.model_gguf_path)
        if p.is_absolute():
            return p
        return self.project_root / p

    @property
    def db_url(self) -> str:
        """SQLAlchemy async database URL."""
        return f"sqlite+aiosqlite:///{self.db_path}"


settings = Settings()
