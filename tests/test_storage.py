"""Tests for storage — encryption and database models."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.storage.encryption import decrypt_field, encrypt_field, generate_key, hash_patient_id


class TestEncryption:
    def test_generate_key_length(self):
        key = generate_key()
        assert len(key) == 32  # 256 bits

    def test_encrypt_decrypt_roundtrip(self):
        key = generate_key()
        plaintext = "Patient name: Ramesh Kumar"
        encrypted = encrypt_field(plaintext, key)
        decrypted = decrypt_field(encrypted, key)
        assert decrypted == plaintext

    def test_encrypt_produces_different_output(self):
        key = generate_key()
        plaintext = "sensitive data"
        e1 = encrypt_field(plaintext, key)
        e2 = encrypt_field(plaintext, key)
        assert e1 != e2  # different nonces

    def test_decrypt_with_wrong_key_fails(self):
        key1 = generate_key()
        key2 = generate_key()
        encrypted = encrypt_field("secret", key1)
        with pytest.raises(Exception):
            decrypt_field(encrypted, key2)

    def test_encrypt_unicode(self):
        key = generate_key()
        plaintext = "रोगी का नाम: रमेश कुमार"
        encrypted = encrypt_field(plaintext, key)
        decrypted = decrypt_field(encrypted, key)
        assert decrypted == plaintext

    def test_encrypt_empty_string(self):
        key = generate_key()
        encrypted = encrypt_field("", key)
        decrypted = decrypt_field(encrypted, key)
        assert decrypted == ""


class TestPatientHashing:
    def test_hash_deterministic(self):
        h1 = hash_patient_id("Ramesh Kumar", "1990-01-15")
        h2 = hash_patient_id("Ramesh Kumar", "1990-01-15")
        assert h1 == h2

    def test_hash_different_patients(self):
        h1 = hash_patient_id("Ramesh Kumar", "1990-01-15")
        h2 = hash_patient_id("Suresh Kumar", "1990-01-15")
        assert h1 != h2

    def test_hash_case_insensitive(self):
        h1 = hash_patient_id("Ramesh Kumar", "1990-01-15")
        h2 = hash_patient_id("ramesh kumar", "1990-01-15")
        assert h1 == h2

    def test_hash_returns_hex_string(self):
        h = hash_patient_id("Test Patient", "2000-01-01")
        assert len(h) == 64  # SHA-256 hex
        assert all(c in "0123456789abcdef" for c in h)


class TestDatabaseModels:
    def test_patient_model_import(self):
        from src.storage.models import Patient
        assert Patient.__tablename__ == "patients"

    def test_encounter_model_import(self):
        from src.storage.models import Encounter
        assert Encounter.__tablename__ == "encounters"

    def test_sync_queue_model_import(self):
        from src.storage.models import SyncQueue
        assert SyncQueue.__tablename__ == "sync_queue"

    def test_patient_has_required_columns(self):
        from src.storage.models import Patient
        columns = {c.name for c in Patient.__table__.columns}
        assert "id" in columns
        assert "name" in columns
        assert "age" in columns
        assert "gender" in columns
        assert "created_at" in columns

    def test_encounter_has_required_columns(self):
        from src.storage.models import Encounter
        columns = {c.name for c in Encounter.__table__.columns}
        assert "id" in columns
        assert "patient_id" in columns
        assert "complaint_text" in columns
        assert "triage_json" in columns
        assert "soap_json" in columns
        assert "confidence_score" in columns
