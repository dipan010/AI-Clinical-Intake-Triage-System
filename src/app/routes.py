"""API routes for SvasthyaSathi."""

from __future__ import annotations

import logging
import time
import uuid

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import HTMLResponse

from src.app.main import app_state, templates
from src.app.schemas import (
    DashboardStats,
    DrugInteractionReport,
    DrugInteractionResult,
    EncounterSummary,
    HealthResponse,
    ImageDescription,
    IntakeResponse,
    PatientIntakeRequest,
    SOAPNote,
    SymptomResult,
    SyncResponse,
    TriageResult,
)
from src.storage.database import (
    create_encounter,
    create_patient,
    get_encounter_stats,
    get_patient_history,
)

logger = logging.getLogger(__name__)
router = APIRouter()


# ─── HTML Pages ─────────────────────────────────────────────────────────────────

@router.get("/", response_class=HTMLResponse)
async def dashboard(request: Request):
    """Serve the main dashboard."""
    stats = await get_encounter_stats()
    return templates.TemplateResponse("index.html", {"request": request, "stats": stats})


@router.get("/intake", response_class=HTMLResponse)
async def intake_page(request: Request):
    """Serve the intake form page."""
    return templates.TemplateResponse("intake.html", {"request": request})


@router.get("/patient/{patient_id}", response_class=HTMLResponse)
async def patient_page(request: Request, patient_id: str):
    """Serve patient record page."""
    history = await get_patient_history(patient_id)
    return templates.TemplateResponse(
        "patient_record.html",
        {"request": request, "patient": history.get("patient", {}), "encounters": history.get("encounters", [])},
    )


# ─── API Endpoints ──────────────────────────────────────────────────────────────

@router.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    engine = app_state.get("engine")
    if engine:
        info = engine.health_check()
        return HealthResponse(
            status="ok",
            inference_mode=info.get("mode", "unknown"),
            model_loaded=info.get("model_loaded", False),
            db_connected=True,
        )
    return HealthResponse(status="starting")


@router.post("/api/intake", response_model=IntakeResponse)
async def intake(request_data: PatientIntakeRequest):
    """Main intake endpoint — processes patient complaints through the full pipeline."""
    start_time = time.time()
    engine = app_state.get("engine")
    safety = app_state.get("safety")
    confidence_scorer = app_state.get("confidence")

    if not engine:
        raise HTTPException(status_code=503, detail="Engine not initialized")

    complaint_text = request_data.complaint_text or ""
    warnings: list[str] = []

    # Step 1: STT if audio provided
    if request_data.complaint_audio_b64 and not complaint_text:
        try:
            from src.voice.stt import SpeechToText
            stt = SpeechToText()
            transcription = stt.transcribe(request_data.complaint_audio_b64, request_data.language)
            complaint_text = transcription["text"]
            if request_data.language != "en":
                from src.voice.translate import Translator
                translator = Translator()
                complaint_text = translator.translate(complaint_text, request_data.language, "en")
        except Exception as e:
            logger.error(f"STT error: {e}")
            warnings.append(f"Voice transcription failed: {str(e)}")

    if not complaint_text and not request_data.image_b64:
        raise HTTPException(status_code=400, detail="No complaint text, audio, or image provided")

    if not complaint_text:
        complaint_text = "Clinical image provided for analysis"

    # Step 2: Run the tool chain
    result = engine.run_tool_chain(
        complaint=complaint_text,
        language=request_data.language,
        image_b64=request_data.image_b64,
        current_meds=request_data.current_medications,
    )

    # Step 3: Safety guardrails
    if safety:
        if safety.check_emergency_keywords(complaint_text):
            triage = result.get("triage", {})
            if triage.get("triage_level") not in ("red", "orange"):
                result["triage"] = safety.validate_triage(triage, result.get("symptoms", {}))
                warnings.append("Emergency keywords detected — triage validated")

        result_with_disclaimers = safety.add_disclaimers(result)
        warnings.extend(result_with_disclaimers.get("disclaimers", []))

    warnings.extend(result.get("warnings", []))

    # Step 4: Confidence scoring
    conf_score = 0.0
    if confidence_scorer:
        conf_score = confidence_scorer.score_overall(result)
        if confidence_scorer.should_flag_for_review(conf_score):
            warnings.append(f"LOW CONFIDENCE ({conf_score:.2f}): Clinician should carefully review this assessment.")

    # Step 5: Create patient and encounter
    patient_id = request_data.patient_id or str(uuid.uuid4())
    try:
        if not request_data.patient_id:
            patient = await create_patient(
                name=request_data.patient_name,
                age=request_data.patient_age,
                gender=request_data.patient_gender,
            )
            patient_id = patient.id

        await create_encounter(
            patient_id=patient_id,
            complaint_text=complaint_text,
            symptoms=result.get("symptoms"),
            triage=result.get("triage"),
            soap=result.get("soap_note"),
            image_analysis=result.get("image_analysis"),
            drug_interactions=result.get("drug_interactions"),
            confidence_score=conf_score,
        )
    except Exception as e:
        logger.error(f"Database error: {e}")
        warnings.append("Failed to save encounter to database")

    # Step 6: Build response
    symptoms_data = result.get("symptoms", {})
    triage_data = result.get("triage", {})
    soap_data = result.get("soap_note", {})

    processing_time = round(time.time() - start_time, 3)

    response = IntakeResponse(
        patient_id=patient_id,
        symptoms=SymptomResult(
            chief_complaint=symptoms_data.get("chief_complaint", complaint_text),
            duration=symptoms_data.get("duration", "unknown"),
            severity=symptoms_data.get("severity", "moderate"),
            associated_symptoms=symptoms_data.get("associated_symptoms", []),
            vital_signs=symptoms_data.get("vital_signs", {}),
        ),
        triage=TriageResult(
            triage_level=triage_data.get("triage_level", "yellow"),
            icpc2_code=triage_data.get("icpc2_code", "A99"),
            reasoning=triage_data.get("reasoning", ""),
            referral_needed=triage_data.get("referral_needed", False),
            referral_specialty=triage_data.get("referral_specialty"),
        ),
        soap_note=SOAPNote(
            subjective=soap_data.get("subjective", ""),
            objective=soap_data.get("objective", ""),
            assessment=soap_data.get("assessment", ""),
            plan=soap_data.get("plan", ""),
            follow_up_days=soap_data.get("follow_up_days", 7),
        ),
        image_analysis=ImageDescription(**result["image_analysis"]) if result.get("image_analysis") else None,
        drug_interactions=DrugInteractionReport(
            current_medications=result["drug_interactions"].get("current_medications", []),
            proposed_medication=result["drug_interactions"].get("proposed_medication", ""),
            interactions=[
                DrugInteractionResult(**i) for i in result["drug_interactions"].get("interactions", [])
            ],
            overall_risk=result["drug_interactions"].get("overall_risk", "none"),
            recommendation=result["drug_interactions"].get("recommendation", ""),
        ) if result.get("drug_interactions") else None,
        warnings=warnings,
        processing_time_seconds=processing_time,
    )

    return response


@router.get("/api/patients/{patient_id}/history")
async def patient_history(patient_id: str):
    """Get patient encounter history."""
    history = await get_patient_history(patient_id)
    if not history:
        raise HTTPException(status_code=404, detail="Patient not found")
    return history


@router.post("/api/sync", response_model=SyncResponse)
async def trigger_sync():
    """Trigger manual sync of pending encounters."""
    try:
        from src.storage.sync import FHIRSyncManager
        from src.config import settings
        mgr = FHIRSyncManager()
        result = await mgr.sync_pending(settings.fhir_endpoint)
        return SyncResponse(
            synced=result.get("synced", 0),
            failed=result.get("failed", 0),
            pending=result.get("total", 0) - result.get("synced", 0),
            message="Sync completed",
        )
    except Exception as e:
        return SyncResponse(message=f"Sync failed: {str(e)}")


@router.get("/api/stats", response_model=DashboardStats)
async def stats():
    """Dashboard statistics."""
    data = await get_encounter_stats()
    return DashboardStats(
        total_encounters_today=data.get("total_encounters_today", 0),
        triage_distribution=data.get("triage_distribution", {}),
        avg_processing_time=data.get("avg_processing_time", 0.0),
        recent_encounters=[
            EncounterSummary(
                id=e["id"],
                created_at=e["created_at"],
                complaint_text=e["complaint_text"],
                triage_level=e["triage_level"],
                confidence_score=e.get("confidence_score", 0.0),
            )
            for e in data.get("recent_encounters", [])
        ],
    )
