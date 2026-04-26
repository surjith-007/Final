/**
 * ECG AI Cardiologist — Frontend Application
 * Canvas-based ECG renderer, file upload, streaming simulation, responsive
 */

// ─── State ─────────────────────────────────────────────────────
const AppState = {
    IDLE: 'idle',
    UPLOADING: 'uploading',
    READY: 'ready',
    STREAMING: 'streaming',
    PAUSED: 'paused',
    COMPLETE: 'complete'
};

const state = {
    current: AppState.IDLE,
    signalData: null,       // All leads: [[lead0], [lead1], ...]
    vizData: null,           // Current lead for visualization
    selectedLead: 0,
    nSamples: 0,
    nChannels: 0,
    filename: '',
    streamPos: 0,
    streamTimer: null,
    speed: 5,
    prediction: null,
    canvasCtx: null,
    canvasWidth: 0,
    canvasHeight: 0,
    buffer: [],              // Rolling buffer for canvas display
    bufferSize: 800,         // Points visible on screen
};

// ─── DOM References ────────────────────────────────────────────
const $ = (sel) => document.querySelector(sel);
const $$ = (sel) => document.querySelectorAll(sel);

const dom = {
    // Upload
    dropZone: $('#dropZone'),
    dropZoneContent: $('#dropZoneContent'),
    fileInput: $('#fileInput'),
    fileInfo: $('#fileInfo'),
    fileName: $('#fileName'),
    fileMeta: $('#fileMeta'),
    btnAnalyze: $('#btnAnalyze'),
    btnClear: $('#btnClear'),
    speedControl: $('#speedControl'),
    speedSlider: $('#speedSlider'),
    speedValue: $('#speedValue'),

    // Monitor
    canvas: $('#ecgCanvas'),
    canvasWrapper: $('#canvasWrapper'),
    monitorOverlay: $('#monitorOverlay'),
    leadSelect: $('#leadSelect'),
    infoSamples: $('#infoSamples'),
    infoChannels: $('#infoChannels'),
    infoProgress: $('#infoProgress'),
    infoTime: $('#infoTime'),

    // Diagnosis
    diagnosisWaiting: $('#diagnosisWaiting'),
    diagnosisResult: $('#diagnosisResult'),
    diagClass: $('#diagClass'),
    diagClassBadge: $('#diagClassBadge'),
    diagDesc: $('#diagDesc'),
    ringFill: $('#ringFill'),
    ringValue: $('#ringValue'),
    probBars: $('#probBars'),

    // Header
    statusBadge: $('#statusBadge'),
    statusText: $('.status-text'),
    heartIcon: $('#heartIcon'),

    // Loading
    loadingOverlay: $('#loadingOverlay'),
    loadingText: $('#loadingText'),
};


// ─── Initialization ────────────────────────────────────────────
document.addEventListener('DOMContentLoaded', () => {
    initCanvas();
    initEventListeners();
    initProbBars();
    checkDeviceStatus();

    // Responsive canvas resize
    const resizeObserver = new ResizeObserver(() => {
        requestAnimationFrame(resizeCanvas);
    });
    resizeObserver.observe(dom.canvasWrapper);
});


// ─── Canvas Setup ──────────────────────────────────────────────
function initCanvas() {
    const ctx = dom.canvas.getContext('2d');
    state.canvasCtx = ctx;
    resizeCanvas();
}

function resizeCanvas() {
    const wrapper = dom.canvasWrapper;
    const dpr = window.devicePixelRatio || 1;
    const rect = wrapper.getBoundingClientRect();

    const computedStyle = window.getComputedStyle(dom.canvas);
    const cssHeight = parseInt(computedStyle.height);

    dom.canvas.width = rect.width * dpr;
    dom.canvas.height = cssHeight * dpr;
    state.canvasWidth = rect.width;
    state.canvasHeight = cssHeight;

    const ctx = state.canvasCtx;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    // Redraw if we have data
    if (state.buffer.length > 0) {
        drawECG();
    } else {
        drawGrid();
    }
}

function drawGrid() {
    const ctx = state.canvasCtx;
    const w = state.canvasWidth;
    const h = state.canvasHeight;

    ctx.fillStyle = '#000';
    ctx.fillRect(0, 0, w, h);

    // ECG grid lines (major)
    ctx.strokeStyle = 'rgba(0, 255, 100, 0.06)';
    ctx.lineWidth = 1;

    const gridSize = 40;
    for (let x = 0; x < w; x += gridSize) {
        ctx.beginPath();
        ctx.moveTo(x, 0);
        ctx.lineTo(x, h);
        ctx.stroke();
    }
    for (let y = 0; y < h; y += gridSize) {
        ctx.beginPath();
        ctx.moveTo(0, y);
        ctx.lineTo(w, y);
        ctx.stroke();
    }

    // Minor grid
    ctx.strokeStyle = 'rgba(0, 255, 100, 0.02)';
    const minorGrid = gridSize / 5;
    for (let x = 0; x < w; x += minorGrid) {
        ctx.beginPath();
        ctx.moveTo(x, 0);
        ctx.lineTo(x, h);
        ctx.stroke();
    }
    for (let y = 0; y < h; y += minorGrid) {
        ctx.beginPath();
        ctx.moveTo(0, y);
        ctx.lineTo(w, y);
        ctx.stroke();
    }
}

function drawECG() {
    const ctx = state.canvasCtx;
    const w = state.canvasWidth;
    const h = state.canvasHeight;

    // Background + grid
    drawGrid();

    if (state.buffer.length < 2) return;

    // Calculate signal bounds for auto-scaling
    const visibleBuffer = state.buffer;
    let min = Infinity, max = -Infinity;
    for (let i = 0; i < visibleBuffer.length; i++) {
        if (visibleBuffer[i] < min) min = visibleBuffer[i];
        if (visibleBuffer[i] > max) max = visibleBuffer[i];
    }

    const range = (max - min) || 1;
    const padding = h * 0.08;
    const drawH = h - 2 * padding;

    // Draw center line
    ctx.strokeStyle = 'rgba(0, 255, 100, 0.15)';
    ctx.lineWidth = 1;
    ctx.setLineDash([4, 4]);
    ctx.beginPath();
    ctx.moveTo(0, h / 2);
    ctx.lineTo(w, h / 2);
    ctx.stroke();
    ctx.setLineDash([]);

    // Draw waveform with glow effect
    const xStep = w / state.bufferSize;

    // Glow layer
    ctx.strokeStyle = 'rgba(0, 255, 80, 0.2)';
    ctx.lineWidth = 6;
    ctx.lineJoin = 'round';
    ctx.lineCap = 'round';
    ctx.beginPath();
    for (let i = 0; i < visibleBuffer.length; i++) {
        const x = i * xStep;
        const normalized = (visibleBuffer[i] - min) / range;
        const y = padding + drawH * (1 - normalized);
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
    }
    ctx.stroke();

    // Main waveform
    ctx.strokeStyle = '#00ff55';
    ctx.lineWidth = 2;
    ctx.shadowColor = '#00ff55';
    ctx.shadowBlur = 4;
    ctx.beginPath();
    for (let i = 0; i < visibleBuffer.length; i++) {
        const x = i * xStep;
        const normalized = (visibleBuffer[i] - min) / range;
        const y = padding + drawH * (1 - normalized);
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
    }
    ctx.stroke();
    ctx.shadowBlur = 0;

    // Leading dot
    if (visibleBuffer.length > 0) {
        const lastIdx = visibleBuffer.length - 1;
        const lastX = lastIdx * xStep;
        const lastNorm = (visibleBuffer[lastIdx] - min) / range;
        const lastY = padding + drawH * (1 - lastNorm);

        ctx.beginPath();
        ctx.arc(lastX, lastY, 4, 0, Math.PI * 2);
        ctx.fillStyle = '#00ff55';
        ctx.shadowColor = '#00ff55';
        ctx.shadowBlur = 12;
        ctx.fill();
        ctx.shadowBlur = 0;
    }
}


// ─── Event Listeners ───────────────────────────────────────────
function initEventListeners() {
    // Drop zone
    dom.dropZone.addEventListener('click', () => dom.fileInput.click());

    dom.dropZone.addEventListener('dragover', (e) => {
        e.preventDefault();
        dom.dropZone.classList.add('drag-over');
    });

    dom.dropZone.addEventListener('dragleave', () => {
        dom.dropZone.classList.remove('drag-over');
    });

    dom.dropZone.addEventListener('drop', (e) => {
        e.preventDefault();
        dom.dropZone.classList.remove('drag-over');
        if (e.dataTransfer.files.length > 0) {
            handleFile(e.dataTransfer.files[0]);
        }
    });

    dom.fileInput.addEventListener('change', (e) => {
        if (e.target.files.length > 0) {
            handleFile(e.target.files[0]);
        }
    });

    // Clear button
    dom.btnClear.addEventListener('click', resetAll);

    // Analyze button
    dom.btnAnalyze.addEventListener('click', toggleStreaming);

    // Lead selector
    dom.leadSelect.addEventListener('change', (e) => {
        state.selectedLead = parseInt(e.target.value);
        if (state.signalData && state.signalData[state.selectedLead]) {
            state.vizData = state.signalData[state.selectedLead];
            // Reset buffer and restart from current position
            updateBufferFromPosition();
        }
    });

    // Speed slider
    dom.speedSlider.addEventListener('input', (e) => {
        state.speed = parseInt(e.target.value);
        dom.speedValue.textContent = state.speed + 'x';
    });
}


// ─── File Upload Handler ───────────────────────────────────────
async function handleFile(file) {
    if (!file.name.toLowerCase().endsWith('.csv')) {
        showError('Please upload a CSV file.');
        return;
    }

    setState(AppState.UPLOADING);
    showLoading('Uploading & analyzing...');

    const formData = new FormData();
    formData.append('file', file);

    try {
        const response = await fetch('/upload', {
            method: 'POST',
            body: formData
        });

        const data = await response.json();

        if (!response.ok || data.error) {
            throw new Error(data.error || 'Upload failed');
        }

        // Store data
        state.signalData = data.all_leads;
        state.vizData = data.signal_data;
        state.nSamples = data.n_samples;
        state.nChannels = data.n_channels;
        state.filename = data.filename;
        state.prediction = data.prediction;
        state.streamPos = 0;
        state.buffer = [];

        // Update UI
        dom.fileName.textContent = data.filename;
        dom.fileMeta.textContent = `${data.n_samples} samples · ${data.n_channels} channels`;
        dom.dropZone.style.display = 'none';
        dom.fileInfo.style.display = 'flex';
        dom.btnAnalyze.disabled = false;
        dom.btnAnalyze.querySelector('.btn-label').textContent = 'Start Monitoring';

        dom.infoSamples.textContent = `Samples: ${data.n_samples.toLocaleString()}`;
        dom.infoChannels.textContent = `Channels: ${data.n_channels}`;

        // Show instant diagnosis
        updateDiagnosis(data.prediction);

        // Update lead selector based on actual channels
        updateLeadSelector(data.n_channels);

        setState(AppState.READY);
        hideLoading();

    } catch (err) {
        hideLoading();
        showError(err.message);
        setState(AppState.IDLE);
    }
}


// ─── Streaming Simulation ──────────────────────────────────────
function toggleStreaming() {
    if (state.current === AppState.STREAMING) {
        pauseStreaming();
    } else if (state.current === AppState.READY || state.current === AppState.PAUSED) {
        startStreaming();
    } else if (state.current === AppState.COMPLETE) {
        // Restart
        state.streamPos = 0;
        state.buffer = [];
        startStreaming();
    }
}

function startStreaming() {
    setState(AppState.STREAMING);
    dom.monitorOverlay.classList.add('hidden');
    dom.speedControl.style.display = 'flex';
    dom.btnAnalyze.querySelector('.btn-label').textContent = 'Pause';
    dom.btnAnalyze.querySelector('.btn-icon').textContent = '⏸';

    streamFrame();
}

function pauseStreaming() {
    setState(AppState.PAUSED);
    if (state.streamTimer) {
        cancelAnimationFrame(state.streamTimer);
        state.streamTimer = null;
    }
    dom.btnAnalyze.querySelector('.btn-label').textContent = 'Resume';
    dom.btnAnalyze.querySelector('.btn-icon').textContent = '▶';
}

let lastFrameTime = 0;

function streamFrame(timestamp) {
    if (state.current !== AppState.STREAMING) return;

    if (!timestamp) timestamp = performance.now();

    // Throttle based on speed
    const frameDelay = Math.max(8, 50 - state.speed * 4);

    if (timestamp - lastFrameTime < frameDelay) {
        state.streamTimer = requestAnimationFrame(streamFrame);
        return;
    }
    lastFrameTime = timestamp;

    const data = state.vizData;
    if (!data || state.streamPos >= data.length) {
        completeStreaming();
        return;
    }

    // Add points to buffer
    const chunkSize = Math.max(1, state.speed * 2);
    const end = Math.min(state.streamPos + chunkSize, data.length);

    for (let i = state.streamPos; i < end; i++) {
        state.buffer.push(data[i]);
        if (state.buffer.length > state.bufferSize) {
            state.buffer.shift();
        }
    }
    state.streamPos = end;

    // Draw
    drawECG();

    // Update progress
    const percent = Math.round((state.streamPos / data.length) * 100);
    dom.infoProgress.textContent = `Progress: ${percent}%`;

    // Time display
    const elapsedSec = Math.round(state.streamPos / 250); // ~250 Hz assumption
    const mins = Math.floor(elapsedSec / 60);
    const secs = elapsedSec % 60;
    dom.infoTime.textContent = `${String(mins).padStart(2, '0')}:${String(secs).padStart(2, '0')}`;

    // Run inference periodically (every ~200 points)
    if (state.streamPos % 200 < chunkSize && state.signalData) {
        runChunkInference();
    }

    state.streamTimer = requestAnimationFrame(streamFrame);
}

function completeStreaming() {
    setState(AppState.COMPLETE);
    dom.btnAnalyze.querySelector('.btn-label').textContent = 'Restart';
    dom.btnAnalyze.querySelector('.btn-icon').textContent = '🔄';
    dom.infoProgress.textContent = 'Progress: 100%';
    setStatus('Complete', 'active');
}

async function runChunkInference() {
    try {
        // Build a chunk from all leads at current position
        const chunkLen = Math.min(2000, state.streamPos);
        const start = Math.max(0, state.streamPos - chunkLen);
        const signal = [];

        for (let ch = 0; ch < state.signalData.length; ch++) {
            const lead = state.signalData[ch];
            signal.push(lead.slice(start, state.streamPos));
        }

        const response = await fetch('/predict_chunk', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ signal })
        });

        if (response.ok) {
            const result = await response.json();
            if (!result.error) {
                state.prediction = result;
                updateDiagnosis(result);
            }
        }
    } catch (e) {
        // Silently ignore inference errors during streaming
    }
}


// ─── Diagnosis UI ──────────────────────────────────────────────
function updateDiagnosis(result) {
    if (!result) return;

    dom.diagnosisWaiting.style.display = 'none';
    dom.diagnosisResult.style.display = 'block';

    // Class name with severity
    dom.diagClass.textContent = result.prediction;
    dom.diagClass.className = 'diagnosis-class ' + result.severity;

    // Description
    dom.diagDesc.textContent = result.description;

    // Confidence ring
    const circumference = 2 * Math.PI * 52; // r=52
    const offset = circumference * (1 - result.confidence / 100);
    dom.ringFill.style.strokeDashoffset = offset;

    // Ring color based on severity
    dom.ringFill.className = 'ring-fill ' + result.severity;

    // Animate confidence number
    animateNumber(dom.ringValue, result.confidence);

    // Probability bars
    updateProbBars(result.probabilities, result.prediction);

    // Pop animation
    dom.diagnosisResult.classList.remove('diagnosis-pop');
    void dom.diagnosisResult.offsetWidth; // force reflow
    dom.diagnosisResult.classList.add('diagnosis-pop');
}

function updateProbBars(probabilities, topClass) {
    const classes = ['Normal', 'MI', 'Cardiomyopathy', 'BBB', 'Dysrhythmia'];
    const severityMap = {
        'Normal': 'safe',
        'MI': 'critical',
        'Cardiomyopathy': 'warning',
        'BBB': 'warning',
        'Dysrhythmia': 'critical'
    };

    classes.forEach((cls) => {
        const bar = document.getElementById(`prob-bar-${cls}`);
        const val = document.getElementById(`prob-val-${cls}`);
        if (bar && val) {
            const prob = probabilities[cls] || 0;
            bar.style.width = prob + '%';
            bar.className = 'prob-bar-fill ' + (cls === topClass ? severityMap[cls] : '');
            val.textContent = prob.toFixed(1) + '%';
        }
    });
}

function initProbBars() {
    const classes = ['Normal', 'MI', 'Cardiomyopathy', 'BBB', 'Dysrhythmia'];
    dom.probBars.innerHTML = classes.map(cls => `
        <div class="prob-item">
            <span class="prob-class">${cls}</span>
            <div class="prob-bar-track">
                <div class="prob-bar-fill" id="prob-bar-${cls}" style="width:0%"></div>
            </div>
            <span class="prob-value" id="prob-val-${cls}">0.0%</span>
        </div>
    `).join('');
}

function animateNumber(el, target) {
    const start = parseFloat(el.textContent) || 0;
    const duration = 600;
    const startTime = performance.now();

    function tick(now) {
        const elapsed = now - startTime;
        const progress = Math.min(elapsed / duration, 1);
        const eased = 1 - Math.pow(1 - progress, 3); // easeOutCubic
        const current = start + (target - start) * eased;
        el.textContent = current.toFixed(1);

        if (progress < 1) {
            requestAnimationFrame(tick);
        }
    }
    requestAnimationFrame(tick);
}


// ─── UI Helpers ────────────────────────────────────────────────
function setState(newState) {
    state.current = newState;

    const statusMap = {
        [AppState.IDLE]: ['Ready', ''],
        [AppState.UPLOADING]: ['Uploading...', 'active'],
        [AppState.READY]: ['Signal Loaded', 'active'],
        [AppState.STREAMING]: ['Monitoring', 'active'],
        [AppState.PAUSED]: ['Paused', ''],
        [AppState.COMPLETE]: ['Complete', 'active'],
    };

    const [text, cls] = statusMap[newState] || ['Ready', ''];
    setStatus(text, cls);
}

function setStatus(text, cls) {
    dom.statusText.textContent = text;
    dom.statusBadge.className = 'status-badge ' + cls;
}

function updateLeadSelector(nChannels) {
    const leadNames = ['Lead I', 'Lead II', 'Lead III', 'Lead aVR', 'Lead aVL', 'Lead aVF', 'Lead V1', 'Lead V2'];
    dom.leadSelect.innerHTML = '';
    for (let i = 0; i < Math.min(nChannels, 8); i++) {
        const opt = document.createElement('option');
        opt.value = i;
        opt.textContent = leadNames[i] || `Lead ${i + 1}`;
        dom.leadSelect.appendChild(opt);
    }
}

function updateBufferFromPosition() {
    state.buffer = [];
    if (!state.vizData) return;

    // Reload buffer from selected lead
    if (state.signalData && state.signalData[state.selectedLead]) {
        state.vizData = state.signalData[state.selectedLead];
    }

    const start = Math.max(0, state.streamPos - state.bufferSize);
    for (let i = start; i < state.streamPos && i < state.vizData.length; i++) {
        state.buffer.push(state.vizData[i]);
    }
    drawECG();
}

function showLoading(text) {
    dom.loadingText.textContent = text;
    dom.loadingOverlay.style.display = 'flex';
}

function hideLoading() {
    dom.loadingOverlay.style.display = 'none';
}

function showError(msg) {
    alert(msg); // Simple for now; could be a toast
}

function resetAll() {
    // Stop streaming
    if (state.streamTimer) {
        cancelAnimationFrame(state.streamTimer);
        state.streamTimer = null;
    }

    // Reset state
    state.signalData = null;
    state.vizData = null;
    state.buffer = [];
    state.streamPos = 0;
    state.prediction = null;

    // Reset UI
    dom.dropZone.style.display = '';
    dom.fileInfo.style.display = 'none';
    dom.btnAnalyze.disabled = true;
    dom.btnAnalyze.querySelector('.btn-label').textContent = 'Start Monitoring';
    dom.btnAnalyze.querySelector('.btn-icon').textContent = '▶';
    dom.speedControl.style.display = 'none';
    dom.monitorOverlay.classList.remove('hidden');

    dom.diagnosisWaiting.style.display = '';
    dom.diagnosisResult.style.display = 'none';

    dom.infoSamples.textContent = 'Samples: —';
    dom.infoChannels.textContent = 'Channels: —';
    dom.infoProgress.textContent = 'Progress: —';
    dom.infoTime.textContent = '00:00';

    dom.fileInput.value = '';

    // Reset prob bars
    initProbBars();

    // Redraw empty canvas
    drawGrid();

    setState(AppState.IDLE);
}

async function checkDeviceStatus() {
    try {
        const res = await fetch('/health');
        const data = await res.json();
        const deviceText = document.querySelector('.device-text');
        if (deviceText) {
            deviceText.textContent = data.device.includes('cuda') ? 'GPU' : 'CPU';
        }
    } catch (e) {
        // Server not ready yet
    }
}
