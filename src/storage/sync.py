"""FHIR R4 sync manager — converts encounters to FHIR bundles and syncs when online."""

from __future__ import annotations

import json
import logging
import uuid
from datetime import datetime, timezone



logger = logging.getLogger(__name__)


class FHIRSyncManager:
    """Manages FHIR R4 bundle creation and sync to remote endpoints."""

    def encounter_to_fhir(self, encounter_data: dict, patient_data: dict | None = None) -> dict:
        """Convert an encounter to a FHIR R4 Bundle.

        Creates: Patient, Encounter, Observation (symptoms), Condition (triage) resources.
        """
        bundle_id = str(uuid.uuid4())
        patient_id = (patient_data or {}).get("id", str(uuid.uuid4()))
        encounter_id = encounter_data.get("id", str(uuid.uuid4()))
        now = datetime.now(timezone.utc).isoformat()

        entries: list[dict] = []

        # Patient resource
        patient_resource = {
            "resourceType": "Patient",
            "id": patient_id,
            "meta": {"lastUpdated": now},
        }
        if patient_data:
            if patient_data.get("name"):
                patient_resource["name"] = [{"text": patient_data["name"]}]
            if patient_data.get("gender"):
                gender_map = {"M": "male", "F": "female", "O": "other"}
                patient_resource["gender"] = gender_map.get(
                    patient_data["gender"], "unknown"
                )
            if patient_data.get("age"):
                patient_resource["extension"] = [
                    {
                        "url": "http://hl7.org/fhir/StructureDefinition/patient-age",
                        "valueInteger": patient_data["age"],
                    }
                ]
        entries.append({
            "fullUrl": f"urn:uuid:{patient_id}",
            "resource": patient_resource,
            "request": {"method": "PUT", "url": f"Patient/{patient_id}"},
        })

        # Encounter resource
        encounter_resource = {
            "resourceType": "Encounter",
            "id": encounter_id,
            "meta": {"lastUpdated": now},
            "status": "finished",
            "class": {
                "system": "http://terminology.hl7.org/CodeSystem/v3-ActCode",
                "code": "AMB",
                "display": "ambulatory",
            },
            "subject": {"reference": f"Patient/{patient_id}"},
            "period": {"start": now, "end": now},
        }

        # Add triage priority
        triage = encounter_data.get("triage", {})
        if triage:
            priority_map = {
                "red": {"code": "1", "display": "Emergency"},
                "orange": {"code": "2", "display": "Urgent"},
                "yellow": {"code": "3", "display": "Semi-urgent"},
                "green": {"code": "4", "display": "Non-urgent"},
            }
            level = triage.get("triage_level", "yellow")
            if level in priority_map:
                encounter_resource["priority"] = {
                    "coding": [
                        {
                            "system": "http://terminology.hl7.org/CodeSystem/v3-ActPriority",
                            **priority_map[level],
                        }
                    ]
                }

        entries.append({
            "fullUrl": f"urn:uuid:{encounter_id}",
            "resource": encounter_resource,
            "request": {"method": "PUT", "url": f"Encounter/{encounter_id}"},
        })

        # Observation resource (symptoms)
        symptoms = encounter_data.get("symptoms", {})
        if symptoms:
            obs_id = str(uuid.uuid4())
            observation = {
                "resourceType": "Observation",
                "id": obs_id,
                "meta": {"lastUpdated": now},
                "status": "final",
                "code": {
                    "coding": [
                        {
                            "system": "http://loinc.org",
                            "code": "10164-2",
                            "display": "History of Present illness Narrative",
                        }
                    ]
                },
                "subject": {"reference": f"Patient/{patient_id}"},
                "encounter": {"reference": f"Encounter/{encounter_id}"},
                "valueString": symptoms.get("chief_complaint", ""),
                "component": [],
            }
            if symptoms.get("duration"):
                observation["component"].append({
                    "code": {"text": "Duration"},
                    "valueString": symptoms["duration"],
                })
            if symptoms.get("severity"):
                observation["component"].append({
                    "code": {"text": "Severity"},
                    "valueString": symptoms["severity"],
                })

            entries.append({
                "fullUrl": f"urn:uuid:{obs_id}",
                "resource": observation,
                "request": {"method": "PUT", "url": f"Observation/{obs_id}"},
            })

        # Condition resource (triage/assessment)
        if triage:
            condition_id = str(uuid.uuid4())
            condition = {
                "resourceType": "Condition",
                "id": condition_id,
                "meta": {"lastUpdated": now},
                "clinicalStatus": {
                    "coding": [
                        {
                            "system": "http://terminology.hl7.org/CodeSystem/condition-clinical",
                            "code": "active",
                        }
                    ]
                },
                "subject": {"reference": f"Patient/{patient_id}"},
                "encounter": {"reference": f"Encounter/{encounter_id}"},
                "code": {
                    "coding": [
                        {
                            "system": "http://hl7.org/fhir/sid/icpc-2",
                            "code": triage.get("icpc2_code", "A99"),
                            "display": triage.get("reasoning", ""),
                        }
                    ],
                    "text": triage.get("reasoning", ""),
                },
            }
            entries.append({
                "fullUrl": f"urn:uuid:{condition_id}",
                "resource": condition,
                "request": {"method": "PUT", "url": f"Condition/{condition_id}"},
            })

        bundle = {
            "resourceType": "Bundle",
            "id": bundle_id,
            "type": "transaction",
            "timestamp": now,
            "entry": entries,
        }
        return bundle

    async def queue_for_sync(self, encounter_id: str, fhir_bundle: dict) -> None:
        """Add encounter to the sync queue."""
        from src.storage.models import SyncQueue
        from src.storage.database import get_session

        async with get_session() as session:
            entry = SyncQueue(
                encounter_id=encounter_id,
                fhir_bundle_json=json.dumps(fhir_bundle),
                status="pending",
            )
            session.add(entry)

    async def sync_pending(self, endpoint_url: str) -> dict:
        """Attempt to POST all pending bundles. Returns success/fail counts."""
        from src.storage.database import get_pending_syncs, mark_synced

        pending = await get_pending_syncs()
        results = {"synced": 0, "failed": 0, "total": len(pending)}

        for entry in pending:
            try:
                import httpx
                async with httpx.AsyncClient(timeout=30.0) as client:
                    response = await client.post(
                        endpoint_url,
                        json=json.loads(entry.fhir_bundle_json) if entry.fhir_bundle_json else {},
                        headers={"Content-Type": "application/fhir+json"},
                    )
                    if response.status_code < 400:
                        await mark_synced(entry.id)
                        results["synced"] += 1
                    else:
                        results["failed"] += 1
                        logger.warning(f"Sync failed for {entry.id}: HTTP {response.status_code}")
            except Exception as e:
                results["failed"] += 1
                logger.error(f"Sync error for {entry.id}: {e}")

        return results

    def resolve_conflicts(self, local: dict, remote: dict) -> dict:
        """Last-write-wins conflict resolution with audit log."""
        local_ts = local.get("timestamp", "")
        remote_ts = remote.get("timestamp", "")

        if remote_ts > local_ts:
            winner = remote.copy()
            winner["_conflict_resolution"] = {
                "strategy": "last-write-wins",
                "winner": "remote",
                "local_timestamp": local_ts,
                "remote_timestamp": remote_ts,
            }
            return winner
        else:
            winner = local.copy()
            winner["_conflict_resolution"] = {
                "strategy": "last-write-wins",
                "winner": "local",
                "local_timestamp": local_ts,
                "remote_timestamp": remote_ts,
            }
            return winner
