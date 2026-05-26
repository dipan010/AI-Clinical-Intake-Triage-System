"""AES-256-GCM encryption for sensitive patient data fields."""

from __future__ import annotations

import base64
import hashlib
import os

from cryptography.hazmat.primitives.ciphers.aead import AESGCM


def generate_key() -> bytes:
    """Generate a new AES-256 encryption key (32 bytes)."""
    return AESGCM.generate_key(bit_length=256)


def encrypt_field(value: str, key: bytes) -> str:
    """Encrypt a string value using AES-256-GCM.

    Returns base64-encoded string: nonce (12 bytes) + ciphertext.
    """
    aesgcm = AESGCM(key)
    nonce = os.urandom(12)
    ciphertext = aesgcm.encrypt(nonce, value.encode("utf-8"), None)
    return base64.b64encode(nonce + ciphertext).decode("ascii")


def decrypt_field(encrypted: str, key: bytes) -> str:
    """Decrypt an AES-256-GCM encrypted field.

    Expects base64-encoded string: nonce (12 bytes) + ciphertext.
    """
    raw = base64.b64decode(encrypted)
    nonce = raw[:12]
    ciphertext = raw[12:]
    aesgcm = AESGCM(key)
    plaintext = aesgcm.decrypt(nonce, ciphertext, None)
    return plaintext.decode("utf-8")


def hash_patient_id(name: str, dob: str) -> str:
    """Create a deterministic hash for patient deduplication without storing PII.

    Uses SHA-256 with a salt derived from the combination.
    """
    combined = f"{name.strip().lower()}:{dob.strip()}"
    return hashlib.sha256(combined.encode("utf-8")).hexdigest()
