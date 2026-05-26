/* SvasthyaSathi — Vanilla JS application */
/* Voice recording, camera capture, form handling, dashboard refresh */

var medications = [];
var mediaRecorder = null;
var audioChunks = [];
var recordingTimer = null;
var recordingSeconds = 0;
var capturedImageB64 = null;
var audioB64 = null;

/* ─── Tab switching ─────────────────────────────────────────────────── */

function switchTab(tab) {
    document.querySelectorAll('.tab-panel').forEach(function(p) { p.classList.remove('active'); });
    document.querySelectorAll('.tab-btn').forEach(function(b) { b.classList.remove('active'); });
    var panel = document.getElementById('tab-' + tab);
    if (panel) panel.classList.add('active');
    var btns = document.querySelectorAll('.tab-btn');
    btns.forEach(function(b) { if (b.textContent.trim().toLowerCase() === tab) b.classList.add('active'); });
}

/* ─── Medications ───────────────────────────────────────────────────── */

function addMedication() {
    var input = document.getElementById('med-input');
    var val = input.value.trim();
    if (val && medications.indexOf(val) === -1) {
        medications.push(val);
        renderMedications();
        input.value = '';
    }
}

function removeMedication(index) {
    medications.splice(index, 1);
    renderMedications();
}

function renderMedications() {
    var container = document.getElementById('med-tags');
    if (!container) return;
    container.innerHTML = medications.map(function(m, i) {
        return '<span class="med-tag">' + m + ' <span class="med-tag-remove" onclick="removeMedication(' + i + ')">x</span></span>';
    }).join('');
}

// Enter key adds medication
document.addEventListener('DOMContentLoaded', function() {
    var medInput = document.getElementById('med-input');
    if (medInput) {
        medInput.addEventListener('keydown', function(e) {
            if (e.key === 'Enter') { e.preventDefault(); addMedication(); }
        });
    }
});

/* ─── Voice Recording ───────────────────────────────────────────────── */

function toggleRecording() {
    if (mediaRecorder && mediaRecorder.state === 'recording') {
        stopRecording();
    } else {
        startRecording();
    }
}

function startRecording() {
    navigator.mediaDevices.getUserMedia({ audio: true }).then(function(stream) {
        audioChunks = [];
        mediaRecorder = new MediaRecorder(stream);
        mediaRecorder.ondataavailable = function(e) { audioChunks.push(e.data); };
        mediaRecorder.onstop = function() {
            var blob = new Blob(audioChunks, { type: 'audio/webm' });
            var reader = new FileReader();
            reader.onloadend = function() {
                audioB64 = reader.result.split(',')[1];
            };
            reader.readAsDataURL(blob);
            stream.getTracks().forEach(function(t) { t.stop(); });
        };
        mediaRecorder.start();
        recordingSeconds = 0;
        recordingTimer = setInterval(function() {
            recordingSeconds++;
            var el = document.getElementById('record-timer');
            if (el) el.textContent = recordingSeconds + 's';
        }, 1000);
        var btn = document.getElementById('btn-record');
        if (btn) btn.classList.add('recording');
        var label = document.getElementById('record-label');
        if (label) label.textContent = 'Stop Recording';
        var indicator = document.getElementById('recording-indicator');
        if (indicator) indicator.style.display = 'block';
    }).catch(function(err) {
        alert('Microphone access denied: ' + err.message);
    });
}

function stopRecording() {
    if (mediaRecorder) mediaRecorder.stop();
    clearInterval(recordingTimer);
    var btn = document.getElementById('btn-record');
    if (btn) btn.classList.remove('recording');
    var label = document.getElementById('record-label');
    if (label) label.textContent = 'Start Recording';
    var indicator = document.getElementById('recording-indicator');
    if (indicator) indicator.style.display = 'none';
}

/* ─── Camera Capture ────────────────────────────────────────────────── */

function startCamera() {
    var video = document.getElementById('camera-preview');
    navigator.mediaDevices.getUserMedia({ video: { facingMode: 'environment' } }).then(function(stream) {
        video.srcObject = stream;
        video.style.display = 'block';
        document.getElementById('btn-start-camera').style.display = 'none';
        document.getElementById('btn-capture').style.display = 'inline-flex';
    }).catch(function(err) {
        alert('Camera access denied: ' + err.message);
    });
}

function captureImage() {
    var video = document.getElementById('camera-preview');
    var canvas = document.getElementById('camera-canvas');
    var img = document.getElementById('captured-image');
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    canvas.getContext('2d').drawImage(video, 0, 0);
    capturedImageB64 = canvas.toDataURL('image/jpeg', 0.85).split(',')[1];
    img.src = 'data:image/jpeg;base64,' + capturedImageB64;
    img.style.display = 'block';
    video.style.display = 'none';
    video.srcObject.getTracks().forEach(function(t) { t.stop(); });
    document.getElementById('btn-capture').style.display = 'none';
    document.getElementById('btn-retake').style.display = 'inline-flex';
}

function retakeImage() {
    capturedImageB64 = null;
    document.getElementById('captured-image').style.display = 'none';
    document.getElementById('btn-retake').style.display = 'none';
    startCamera();
}

/* ─── Form Submission ───────────────────────────────────────────────── */

function submitIntake(e) {
    e.preventDefault();
    var complaint = (document.getElementById('complaint-text') || {}).value || '';
    var language = 'en';
    var langRadios = document.querySelectorAll('input[name="language"]');
    langRadios.forEach(function(r) { if (r.checked) language = r.value; });
    var gender = '';
    var genderRadios = document.querySelectorAll('input[name="gender"]');
    genderRadios.forEach(function(r) { if (r.checked) gender = r.value; });

    var payload = {
        complaint_text: complaint || null,
        complaint_audio_b64: audioB64 || null,
        image_b64: capturedImageB64 || null,
        language: language,
        current_medications: medications,
        patient_name: (document.getElementById('patient-name') || {}).value || null,
        patient_age: parseInt((document.getElementById('patient-age') || {}).value) || null,
        patient_gender: gender || null
    };

    if (!payload.complaint_text && !payload.complaint_audio_b64 && !payload.image_b64) {
        alert('Please provide a complaint via text, voice, or camera.');
        return false;
    }

    document.getElementById('loading').style.display = 'block';
    document.getElementById('intake-form').style.display = 'none';
    document.getElementById('results').style.display = 'none';

    fetch('/api/intake', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload)
    })
    .then(function(r) { return r.json(); })
    .then(function(data) {
        document.getElementById('loading').style.display = 'none';
        displayResults(data);
    })
    .catch(function(err) {
        document.getElementById('loading').style.display = 'none';
        document.getElementById('intake-form').style.display = 'block';
        alert('Error: ' + err.message);
    });

    return false;
}

function displayResults(data) {
    var results = document.getElementById('results');
    results.style.display = 'block';

    // Triage badge
    var triageEl = document.getElementById('result-triage');
    var level = data.triage.triage_level;
    triageEl.className = 'triage-badge-large triage-' + level;
    var labels = { red: 'EMERGENCY', orange: 'URGENT', yellow: 'SEMI-URGENT', green: 'NON-URGENT' };
    triageEl.textContent = (labels[level] || level.toUpperCase()) + ' — ' + level.toUpperCase();

    // Warnings
    var warningsEl = document.getElementById('result-warnings');
    if (data.warnings && data.warnings.length > 0) {
        warningsEl.style.display = 'block';
        warningsEl.innerHTML = data.warnings.map(function(w) { return '<p>⚠ ' + w + '</p>'; }).join('');
    } else {
        warningsEl.style.display = 'none';
    }

    // Symptoms
    var sympEl = document.getElementById('result-symptoms');
    sympEl.innerHTML =
        '<p><strong>Chief Complaint:</strong> ' + data.symptoms.chief_complaint + '</p>' +
        '<p><strong>Duration:</strong> ' + data.symptoms.duration + '</p>' +
        '<p><strong>Severity:</strong> ' + data.symptoms.severity + '</p>' +
        '<p><strong>Associated:</strong> ' + (data.symptoms.associated_symptoms || []).join(', ') + '</p>';

    // SOAP
    var soapEl = document.getElementById('result-soap');
    soapEl.innerHTML =
        '<h3>SOAP Note</h3>' +
        '<div class="soap-note">' +
        '<div class="soap-section"><h4>S — Subjective</h4><p>' + data.soap_note.subjective + '</p></div>' +
        '<div class="soap-section"><h4>O — Objective</h4><p>' + data.soap_note.objective + '</p></div>' +
        '<div class="soap-section"><h4>A — Assessment</h4><p>' + data.soap_note.assessment + '</p></div>' +
        '<div class="soap-section"><h4>P — Plan</h4><p>' + data.soap_note.plan + '</p></div>' +
        '<div class="soap-followup">Follow-up in <strong>' + data.soap_note.follow_up_days + ' days</strong></div>' +
        '</div>';

    // Image analysis
    var imgEl = document.getElementById('result-image');
    if (data.image_analysis) {
        imgEl.style.display = 'block';
        imgEl.innerHTML = '<h3>Image Analysis</h3>' +
            '<p><strong>Region:</strong> ' + data.image_analysis.body_region + '</p>' +
            '<p><strong>Features:</strong> ' + data.image_analysis.observed_features.join(', ') + '</p>' +
            '<p><strong>Differentials:</strong> ' + data.image_analysis.suggested_differentials.join(', ') + '</p>' +
            '<p class="warnings-banner">' + data.image_analysis.disclaimer + '</p>';
    }

    // Drug interactions
    var drugEl = document.getElementById('result-drugs');
    if (data.drug_interactions) {
        drugEl.style.display = 'block';
        var risk = data.drug_interactions.overall_risk;
        drugEl.innerHTML = '<h3>Drug Interactions (Risk: ' + risk.toUpperCase() + ')</h3>' +
            '<p>' + data.drug_interactions.recommendation + '</p>';
    }
}

function resetForm() {
    medications = [];
    audioB64 = null;
    capturedImageB64 = null;
    document.getElementById('results').style.display = 'none';
    document.getElementById('intake-form').style.display = 'block';
    document.getElementById('intake-form').reset();
    renderMedications();
}

/* ─── Dashboard Refresh ─────────────────────────────────────────────── */

function refreshStats() {
    fetch('/api/stats')
    .then(function(r) { return r.json(); })
    .then(function(data) {
        var el;
        el = document.getElementById('stat-total'); if (el) el.textContent = data.total_encounters_today;
        el = document.getElementById('stat-green'); if (el) el.textContent = data.triage_distribution.green;
        el = document.getElementById('stat-yellow'); if (el) el.textContent = data.triage_distribution.yellow;
        el = document.getElementById('stat-orange'); if (el) el.textContent = data.triage_distribution.orange;
        el = document.getElementById('stat-red'); if (el) el.textContent = data.triage_distribution.red;
    })
    .catch(function() {});
}

/* ─── Print SOAP ────────────────────────────────────────────────────── */

function printSOAP() {
    window.print();
}
