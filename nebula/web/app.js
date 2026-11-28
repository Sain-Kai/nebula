/**
 * Nebula Interactive Frontend Controller
 */

// Application State
const state = {
    frames: [],
    currentStepIndex: 0,
    isPlaying: false,
    playInterval: null,
    generatedText: '',
    tokenIds: [],
    modelInfo: null,
};

// DOM Elements
const el = {
    promptInput: document.getElementById('prompt-input'),
    paramTemp: document.getElementById('param-temp'),
    paramTopP: document.getElementById('param-topp'),
    paramTopK: document.getElementById('param-topk'),
    paramMaxTok: document.getElementById('param-maxtok'),
    valTemp: document.getElementById('val-temp'),
    valTopP: document.getElementById('val-topp'),
    valTopK: document.getElementById('val-topk'),
    valMaxTok: document.getElementById('val-maxtok'),
    btnRun: document.getElementById('btn-run'),
    btnStream: document.getElementById('btn-stream'),
    stepSlider: document.getElementById('step-slider'),
    currentStepDisplay: document.getElementById('current-step-display'),
    btnPrevStep: document.getElementById('btn-prev-step'),
    btnNextStep: document.getElementById('btn-next-step'),
    btnPlayPause: document.getElementById('btn-play-pause'),
    tokensFlow: document.getElementById('output-tokens-flow'),
    pipelineGraph: document.getElementById('pipeline-graph'),
    tokensTable: document.getElementById('tokens-breakdown-container'),
    kvMetrics: document.getElementById('kv-metrics'),
    kvMatrixView: document.getElementById('kv-matrix-view'),
    moeViewContainer: document.getElementById('moe-view-container'),
    attentionHeadsContainer: document.getElementById('attention-heads-container'),
    lensTimelineContainer: document.getElementById('lens-timeline-container'),
    neuronExplorerContainer: document.getElementById('neuron-explorer-container'),
    btnApplyPatch: document.getElementById('btn-apply-patch'),
    patchDiffContainer: document.getElementById('patch-diff-container'),
    btnComparePrompts: document.getElementById('btn-compare-prompts'),
    promptDiffContainer: document.getElementById('prompt-diff-container'),
    diffPromptA: document.getElementById('diff-prompt-a'),
    diffPromptB: document.getElementById('diff-prompt-b'),
    navTabs: document.querySelectorAll('.nav-tab'),
    tabPanes: document.querySelectorAll('.tab-pane'),
};

// Initialize listeners
function init() {
    setupTabSwitching();
    setupParamBindings();
    setupInferenceActions();
    setupScrubberControls();
    setupPatchingStudio();
    setupPromptDiffStudio();
    setupBackwardStudio();
    setupDLAStudio();
    setupSteeringStudio();
    setupDeliberationStudio();
    setupSAEStudio();
    setupSpecCircuitStudio();
    setupPathSpectralStudio();
    fetchModelInfo();
}

// Tab Switching
function setupTabSwitching() {
    el.navTabs.forEach(tab => {
        tab.addEventListener('click', () => {
            el.navTabs.forEach(t => t.classList.remove('active'));
            el.tabPanes.forEach(p => p.classList.remove('active'));

            tab.classList.add('active');
            const targetPane = document.getElementById(tab.getAttribute('data-tab'));
            if (targetPane) targetPane.classList.add('active');
        });
    });
}

// Slider parameter displays
function setupParamBindings() {
    const bind = (slider, display) => {
        slider.addEventListener('input', () => {
            display.textContent = slider.value;
        });
    };
    bind(el.paramTemp, el.valTemp);
    bind(el.paramTopP, el.valTopP);
    bind(el.paramTopK, el.valTopK);
    bind(el.paramMaxTok, el.valMaxTok);
}

// Fetch Model metadata
async function fetchModelInfo() {
    try {
        const res = await fetch('/api/model/info');
        if (res.ok) {
            state.modelInfo = await res.json();
            const badge = document.getElementById('model-name-text');
            if (badge && state.modelInfo) {
                badge.textContent = `${state.modelInfo.model_name} (${state.modelInfo.n_layers}L / ${state.modelInfo.n_heads}H / ${state.modelInfo.num_experts}E)`;
            }
        }
    } catch (e) {
        console.warn('Backend not responding yet:', e);
    }
}

// Inference Execution
function setupInferenceActions() {
    el.btnRun.addEventListener('click', runBatchInference);
    el.btnStream.addEventListener('click', runStreamInference);
}

async function runBatchInference() {
    el.btnRun.disabled = true;
    el.btnRun.innerHTML = '<span>⏳</span> Processing...';

    const payload = {
        prompt: el.promptInput.value,
        max_new_tokens: parseInt(el.paramMaxTok.value),
        temperature: parseFloat(el.paramTemp.value),
        top_k: parseInt(el.paramTopK.value),
        top_p: parseFloat(el.paramTopP.value),
    };

    try {
        const res = await fetch('/api/inference', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(payload),
        });

        if (!res.ok) throw new Error('Inference request failed');
        const data = await res.json();

        state.frames = data.frames || [];
        state.generatedText = data.generated_text;
        state.tokenIds = data.token_ids;

        // Also fetch token breakdown table
        fetchTokenTeardown(payload.prompt);

        setupTimelineFrames();
        renderStep(state.frames.length - 1);
    } catch (err) {
        alert('Error executing inference: ' + err.message);
    } finally {
        el.btnRun.disabled = false;
        el.btnRun.innerHTML = '<span class="btn-icon">▶</span> Run Inference';
    }
}

function runStreamInference() {
    el.btnStream.disabled = true;
    el.btnStream.innerHTML = '<span>⚡</span> Streaming...';

    state.frames = [];
    el.tokensFlow.innerHTML = '';

    const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
    const wsUrl = `${protocol}//${window.location.host}/ws/stream`;
    const ws = new WebSocket(wsUrl);

    ws.onopen = () => {
        const msg = {
            prompt: el.promptInput.value,
            max_new_tokens: parseInt(el.paramMaxTok.value),
            temperature: parseFloat(el.paramTemp.value),
            top_k: parseInt(el.paramTopK.value),
            top_p: parseFloat(el.paramTopP.value),
            stream_delay_ms: 60,
        };
        ws.send(JSON.stringify(msg));
    };

    ws.onmessage = (event) => {
        const frame = JSON.parse(event.data);
        if (frame.event === 'step') {
            state.frames.push(frame);
            setupTimelineFrames();
            renderStep(state.frames.length - 1);
        } else if (frame.event === 'complete') {
            el.btnStream.disabled = false;
            el.btnStream.innerHTML = '<span class="btn-icon">⚡</span> Stream Step-by-Step';
            ws.close();
        }
    };

    ws.onerror = () => {
        el.btnStream.disabled = false;
        el.btnStream.innerHTML = '<span class="btn-icon">⚡</span> Stream Step-by-Step';
    };
}

async function fetchTokenTeardown(text) {
    try {
        const res = await fetch('/api/tokenize', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ text }),
        });
        if (res.ok) {
            const data = await res.json();
            renderTokensTable(data.tokens);
        }
    } catch (e) {
        console.error(e);
    }
}

// Scrubber setup
function setupTimelineFrames() {
    const total = state.frames.length;
    if (total === 0) return;

    el.stepSlider.disabled = false;
    el.stepSlider.min = 0;
    el.stepSlider.max = total - 1;
    el.stepSlider.value = total - 1;

    el.btnPrevStep.disabled = false;
    el.btnNextStep.disabled = false;
    el.btnPlayPause.disabled = false;

    renderTokensBanner();
}

function setupScrubberControls() {
    el.stepSlider.addEventListener('input', (e) => {
        renderStep(parseInt(e.target.value));
    });

    el.btnPrevStep.addEventListener('click', () => {
        if (state.currentStepIndex > 0) {
            renderStep(state.currentStepIndex - 1);
        }
    });

    el.btnNextStep.addEventListener('click', () => {
        if (state.currentStepIndex < state.frames.length - 1) {
            renderStep(state.currentStepIndex + 1);
        }
    });

    el.btnPlayPause.addEventListener('click', togglePlayPause);
}

function togglePlayPause() {
    if (state.isPlaying) {
        clearInterval(state.playInterval);
        state.isPlaying = false;
        el.btnPlayPause.textContent = 'Play';
    } else {
        state.isPlaying = true;
        el.btnPlayPause.textContent = 'Pause';
        state.playInterval = setInterval(() => {
            if (state.currentStepIndex < state.frames.length - 1) {
                renderStep(state.currentStepIndex + 1);
            } else {
                renderStep(0);
            }
        }, 400);
    }
}

// Render Step Details
function renderStep(stepIdx) {
    if (!state.frames[stepIdx]) return;
    state.currentStepIndex = stepIdx;
    el.stepSlider.value = stepIdx;
    const frame = state.frames[stepIdx];

    el.currentStepDisplay.textContent = `Step ${stepIdx} / ${state.frames.length - 1} (${frame.is_prefill ? 'Prefill' : 'Decode'})`;

    // Highlight token in banner
    updateBannerHighlight(stepIdx);

    // Render components
    renderPipelineOverview(frame);
    renderKVCache(frame.kv_cache);
    renderMoE(frame.moe_routing);
    renderAttention(frame.attention_summary);
    renderLogitLens(frame.logit_lens);
    renderNeurons(frame.neuron_highlights);
}

// Render Output Banner
function renderTokensBanner() {
    el.tokensFlow.innerHTML = '';
    state.frames.forEach((f, idx) => {
        const span = document.createElement('span');
        span.className = `token-pill ${f.is_prefill ? 'prompt-token' : 'generated-token'}`;
        span.textContent = f.token_str || `T_${f.token_id}`;
        span.title = `Token ID: ${f.token_id} | Step: ${idx}`;
        span.addEventListener('click', () => renderStep(idx));
        el.tokensFlow.appendChild(span);
    });
}

function updateBannerHighlight(stepIdx) {
    const pills = el.tokensFlow.querySelectorAll('.token-pill');
    pills.forEach((p, idx) => {
        if (idx === stepIdx) {
            p.classList.add('active');
        } else {
            p.classList.remove('active');
        }
    });
}

// Render Pipeline Overview
function renderPipelineOverview(frame) {
    el.pipelineGraph.innerHTML = `
        <div class="pipeline-flow-cards" style="display: flex; gap: 12px; align-items: center; overflow-x: auto; padding: 12px 0;">
            <div class="metric-card" style="min-width: 140px;">
                <span class="metric-label">INPUT TOKEN</span>
                <span class="metric-value" style="font-size: 1rem; color: #a855f7;">${frame.token_str}</span>
                <span style="font-size: 0.75rem; color: #64748b;">ID: ${frame.token_id}</span>
            </div>
            <span style="color: #64748b;">➔</span>
            <div class="metric-card" style="min-width: 140px;">
                <span class="metric-label">KV CACHE STATE</span>
                <span class="metric-value" style="font-size: 1rem;">${frame.kv_cache.total_cached_tokens} Tokens</span>
                <span style="font-size: 0.75rem; color: #06b6d4;">${frame.kv_cache.memory_kb} KB</span>
            </div>
            <span style="color: #64748b;">➔</span>
            <div class="metric-card" style="min-width: 140px;">
                <span class="metric-label">MOE EXPERTS</span>
                <span class="metric-value" style="font-size: 1rem; color: #10b981;">${frame.moe_routing ? frame.moe_routing.length : 0} MoE Layers</span>
                <span style="font-size: 0.75rem; color: #64748b;">Gated Top-2</span>
            </div>
            <span style="color: #64748b;">➔</span>
            <div class="metric-card" style="min-width: 140px;">
                <span class="metric-label">SAMPLING PREDICTION</span>
                <span class="metric-value" style="font-size: 1rem; color: #f59e0b;">${frame.next_token_str}</span>
                <span style="font-size: 0.75rem; color: #64748b;">Next Emitted</span>
            </div>
        </div>
    `;
}

// Render Tokenizer Table
function renderTokensTable(tokens) {
    if (!tokens || tokens.length === 0) return;
    let html = `
        <table class="nebula-table">
            <thead>
                <tr>
                    <th>Index</th>
                    <th>Token Text</th>
                    <th>Token ID</th>
                    <th>Hex Bytes</th>
                    <th>Char Range</th>
                    <th>Type</th>
                </tr>
            </thead>
            <tbody>
    `;
    tokens.forEach(t => {
        html += `
            <tr>
                <td>${t.index}</td>
                <td style="color: #06b6d4; font-weight: 700;">${t.text}</td>
                <td>${t.token_id}</td>
                <td style="color: #94a3b8;">${t.hex}</td>
                <td>[${t.start_char}..${t.end_char}]</td>
                <td><span style="font-size: 0.75rem; padding: 2px 6px; border-radius: 4px; background: ${t.is_special ? 'rgba(244, 63, 94, 0.2)' : 'rgba(99, 102, 241, 0.2)'}; color: ${t.is_special ? '#f43f5e' : '#6366f1'};">${t.is_special ? 'Special' : 'Byte/Subword'}</span></td>
            </tr>
        `;
    });
    html += '</tbody></table>';
    el.tokensTable.innerHTML = html;
}

// Render KV Cache
function renderKVCache(kv) {
    if (!kv) return;
    el.kvMetrics.innerHTML = `
        <div class="metric-card">
            <span class="metric-label">CACHED TOKENS</span>
            <span class="metric-value">${kv.total_cached_tokens}</span>
        </div>
        <div class="metric-card">
            <span class="metric-label">CACHE MEMORY</span>
            <span class="metric-value">${kv.memory_kb} KB</span>
        </div>
        <div class="metric-card">
            <span class="metric-label">CURRENT TOKEN STEP</span>
            <span class="metric-value">${kv.step}</span>
        </div>
        <div class="metric-card">
            <span class="metric-label">ACTIVE LAYERS</span>
            <span class="metric-value">${kv.layer_summaries ? kv.layer_summaries.length : 0}</span>
        </div>
    `;

    if (kv.layer_summaries) {
        let rows = '';
        kv.layer_summaries.forEach(l => {
            rows += `
                <div class="kv-layer-row">
                    <span class="kv-layer-label">Layer ${l.layer_idx}</span>
                    <div class="kv-bar-track">
                        <div class="kv-bar-fill" style="width: ${Math.min(100, l.cache_fill_percentage * 2)}%;"></div>
                    </div>
                    <span style="font-family: var(--font-mono); font-size: 0.8rem; color: #94a3b8;">${l.k_norm} K-norm</span>
                </div>
            `;
        });
        el.kvMatrixView.innerHTML = rows;
    }
}

// Render MoE Routing
function renderMoE(moeList) {
    if (!moeList || moeList.length === 0) {
        el.moeViewContainer.innerHTML = '<div class="empty-hint">No Mixture of Experts layers on this forward pass.</div>';
        return;
    }
    let html = '';
    moeList.forEach(m => {
        html += `
            <div class="moe-layer-card">
                <div class="moe-header">
                    <span class="moe-title">MoE Layer ${m.layer_idx}</span>
                    <span style="font-size: 0.75rem; color: #10b981;">Top-2 Experts Selected</span>
                </div>
                <div class="expert-chips-row">
        `;
        [0, 1, 2, 3].forEach(expIdx => {
            const isChosen = m.top_k_indices.includes(expIdx);
            const chosenIdx = m.top_k_indices.indexOf(expIdx);
            const weight = chosenIdx !== -1 ? m.top_k_weights[chosenIdx] : 0.0;
            html += `
                <div class="expert-chip ${isChosen ? 'chosen' : ''}">
                    <span class="expert-chip-name">Expert ${expIdx}</span>
                    <span class="expert-chip-weight">${isChosen ? (weight * 100).toFixed(1) + '%' : 'Inactive'}</span>
                </div>
            `;
        });
        html += `
                </div>
            </div>
        `;
    });
    el.moeViewContainer.innerHTML = html;
}

// Render Attention Heads
function renderAttention(attnList) {
    if (!attnList || attnList.length === 0) return;
    let html = '';
    attnList.forEach(layer => {
        layer.heads.forEach(h => {
            html += `
                <div class="head-card">
                    <div class="head-title">L${layer.layer_idx} Head ${h.head_idx}</div>
                    <div class="head-classification">${h.classification}</div>
                    <div class="head-entropy">Entropy: ${h.mean_entropy}</div>
                    <div style="font-size: 0.75rem; color: #64748b;">Anchor: ${(h.bos_attention * 100).toFixed(0)}%</div>
                </div>
            `;
        });
    });
    el.attentionHeadsContainer.innerHTML = html;
}

// Render Logit Lens
function renderLogitLens(lensList) {
    if (!lensList || lensList.length === 0) return;
    let html = '';
    lensList.forEach(l => {
        const top = l.top_prediction || {};
        html += `
            <div class="lens-layer-card">
                <span class="lens-layer-name">${l.layer_name}</span>
                <div class="lens-top-pred">
                    <span class="pred-token">${top.token_str || 'N/A'}</span>
                    <span class="pred-prob">${(top.probability * 100).toFixed(1)}% prob</span>
                </div>
                <span style="font-family: var(--font-mono); font-size: 0.8rem; color: #64748b;">Entropy: ${l.entropy}</span>
            </div>
        `;
    });
    el.lensTimelineContainer.innerHTML = html;
}

// Render Neurons
function renderNeurons(neuronList) {
    if (!neuronList || neuronList.length === 0) return;
    let html = '';
    neuronList.forEach(n => {
        html += `
            <div class="moe-layer-card" style="margin-bottom: 12px;">
                <div class="moe-header">
                    <span class="moe-title">Layer ${n.layer_idx} Neurons (${n.active_neurons} Active / ${n.total_neurons})</span>
                    <span style="font-size: 0.75rem; color: #06b6d4;">Sparsity: ${n.sparsity_pct}%</span>
                </div>
                <div style="display: flex; gap: 8px; flex-wrap: wrap;">
        `;
        n.top_neurons.slice(0, 8).forEach(nr => {
            html += `
                <span style="background: #151d2e; border: 1px solid #222e44; padding: 4px 8px; border-radius: 4px; font-family: var(--font-mono); font-size: 0.75rem;">
                    N${nr.neuron_idx}: ${nr.max_activation}
                </span>
            `;
        });
        html += `
                </div>
            </div>
        `;
    });
    el.neuronExplorerContainer.innerHTML = html;
}

// Setup Activation Patching Studio
function setupPatchingStudio() {
    el.btnApplyPatch.addEventListener('click', async () => {
        el.btnApplyPatch.disabled = true;
        el.btnApplyPatch.textContent = 'Evaluating Intervention...';

        const payload = {
            prompt: el.promptInput.value,
            patches: [
                {
                    layer_idx: parseInt(document.getElementById('patch-layer').value),
                    target: document.getElementById('patch-target').value,
                    action: document.getElementById('patch-action').value,
                    scalar_multiplier: parseFloat(document.getElementById('patch-multiplier').value),
                }
            ]
        };

        try {
            const res = await fetch('/api/patch-compare', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(payload),
            });
            const data = await res.json();
            renderPatchDiffResults(data);
        } catch (e) {
            alert('Patch error: ' + e.message);
        } finally {
            el.btnApplyPatch.disabled = false;
            el.btnApplyPatch.textContent = 'Run Counterfactual Comparison';
        }
    });
}

function renderPatchDiffResults(data) {
    let html = `
        <div style="margin-bottom: 12px; font-weight: 700; color: ${data.primary_prediction_changed ? '#f43f5e' : '#10b981'};">
            ${data.primary_prediction_changed ? '⚠ PREDICTION SHIFT DETECTED: Counterfactual intervention altered top token choice!' : '✓ Decision Stable: Top token remained unchanged.'}
        </div>
        <div class="diff-grid">
            <div class="diff-col">
                <h4>BASELINE CANDIDATES</h4>
    `;
    data.baseline_top_candidates.forEach(c => {
        html += `<div style="font-family: var(--font-mono); font-size: 0.85rem; margin-bottom: 4px;">${c.token_str} (${(c.prob * 100).toFixed(1)}%)</div>`;
    });
    html += `
            </div>
            <div class="diff-col">
                <h4>COUNTERFACTUAL CANDIDATES</h4>
    `;
    data.patched_top_candidates.forEach(c => {
        html += `<div style="font-family: var(--font-mono); font-size: 0.85rem; margin-bottom: 4px; color: #06b6d4;">${c.token_str} (${(c.prob * 100).toFixed(1)}%)</div>`;
    });
    html += `
            </div>
        </div>
    `;
    el.patchDiffContainer.innerHTML = html;
}

// Setup Prompt Diff Studio
function setupPromptDiffStudio() {
    el.btnComparePrompts.addEventListener('click', async () => {
        el.btnComparePrompts.disabled = true;
        el.btnComparePrompts.textContent = 'Analyzing Prompts...';

        const payload = {
            prompt_a: el.diffPromptA.value,
            prompt_b: el.diffPromptB.value,
        };

        try {
            const res = await fetch('/api/prompt-impact', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(payload),
            });
            const data = await res.json();
            renderPromptDiffResults(data);
        } catch (e) {
            alert('Prompt compare error: ' + e.message);
        } finally {
            el.btnComparePrompts.disabled = false;
            el.btnComparePrompts.textContent = 'Compare Internal Pathways';
        }
    });
}

function renderPromptDiffResults(data) {
    let html = `
        <div class="diff-grid" style="margin-bottom: 16px;">
            <div class="diff-col">
                <h4>${data.prompt_a.label} (${data.prompt_a.tokens} tokens)</h4>
                <div style="font-family: var(--font-mono); font-size: 0.85rem;">Top Next: ${data.prompt_a.top_predictions[0]?.token_str} (${(data.prompt_a.top_predictions[0]?.probability * 100).toFixed(1)}%)</div>
            </div>
            <div class="diff-col">
                <h4>${data.prompt_b.label} (${data.prompt_b.tokens} tokens)</h4>
                <div style="font-family: var(--font-mono); font-size: 0.85rem; color: #06b6d4;">Top Next: ${data.prompt_b.top_predictions[0]?.token_str} (${(data.prompt_b.top_predictions[0]?.probability * 100).toFixed(1)}%)</div>
            </div>
        </div>
        <h4 style="font-size: 0.85rem; margin-bottom: 8px;">RESIDUAL STREAM SIMILARITY ACROSS DEPTH</h4>
    `;
    data.layer_divergence.forEach(l => {
        html += `
            <div style="display: flex; justify-content: space-between; font-size: 0.8rem; margin-bottom: 4px; font-family: var(--font-mono);">
                <span>${l.layer_name}</span>
                <span>Cosine Sim: ${l.cosine_similarity} | L2 Distance: ${l.l2_distance}</span>
            </div>
        `;
    });
    el.promptDiffContainer.innerHTML = html;
}

// Backward Studio
function setupBackwardStudio() {
    const btn = document.getElementById('btn-run-backward');
    const container = document.getElementById('backward-results-container');
    if (!btn || !container) return;

    btn.addEventListener('click', async () => {
        btn.disabled = true;
        btn.textContent = 'Computing Gradients...';
        try {
            const res = await fetch('/api/backward', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ prompt: el.promptInput.value }),
            });
            const data = await res.json();
            let html = `
                <div style="display: flex; justify-content: space-between; margin-bottom: 12px; font-weight: 700;">
                    <span>Target Token: <span style="color: #06b6d4;">${data.target_token_str}</span> (ID: ${data.target_token_id})</span>
                    <span>Loss: <span style="color: #f59e0b;">${data.loss}</span></span>
                    <span>Status: <span style="color: #10b981;">${data.gradient_health}</span></span>
                </div>
                <div style="display: flex; flex-direction: column; gap: 8px;">
            `;
            data.layer_gradients.forEach(lg => {
                html += `
                    <div class="grad-layer-card">
                        <span>Layer ${lg.layer_idx} ${lg.is_moe ? '(MoE)' : '(Dense)'}</span>
                        <div style="display: flex; gap: 16px; font-family: var(--font-mono); font-size: 0.8rem;">
                            <span>Residual Norm: ${lg.residual_grad_norm}</span>
                            <span>Attn Norm: ${lg.attn_grad_norm}</span>
                            <span>FFN Norm: ${lg.ffn_or_moe_grad_norm}</span>
                        </div>
                    </div>
                `;
            });
            html += '</div>';
            container.innerHTML = html;
        } catch (e) {
            alert('Backward error: ' + e.message);
        } finally {
            btn.disabled = false;
            btn.textContent = 'Compute Analytical Backward Pass';
        }
    });
}

// DLA Studio
function setupDLAStudio() {
    const btn = document.getElementById('btn-run-dla');
    const container = document.getElementById('dla-results-container');
    if (!btn || !container) return;

    btn.addEventListener('click', async () => {
        btn.disabled = true;
        btn.textContent = 'Decomposing Logits...';
        try {
            const res = await fetch('/api/dla', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ prompt: el.promptInput.value }),
            });
            const data = await res.json();
            let html = `
                <div style="margin-bottom: 12px; font-weight: 700;">
                    Target Token: <span style="color: #06b6d4;">${data.target_token_str}</span> | Baseline Logit: ${data.baseline_logit} | Embedding: ${data.embedding_contribution}
                </div>
                <h4 style="font-size: 0.85rem; margin-bottom: 8px; color: #10b981;">TOP PROMOTING HEADS</h4>
                <div style="margin-bottom: 16px;">
            `;
            data.top_promoting_heads.forEach(h => {
                html += `<span class="dla-head-pill promoter">L${h.layer_idx} H${h.head_idx}: +${h.direct_logit_contribution}</span>`;
            });
            html += `
                </div>
                <h4 style="font-size: 0.85rem; margin-bottom: 8px; color: #f43f5e;">TOP SUPPRESSING HEADS</h4>
                <div style="margin-bottom: 16px;">
            `;
            data.top_suppressing_heads.forEach(h => {
                html += `<span class="dla-head-pill suppressor">L${h.layer_idx} H${h.head_idx}: ${h.direct_logit_contribution}</span>`;
            });
            html += '</div>';
            container.innerHTML = html;
        } catch (e) {
            alert('DLA error: ' + e.message);
        } finally {
            btn.disabled = false;
            btn.textContent = 'Compute Direct Logit Attribution';
        }
    });
}

// Steering Studio
function setupSteeringStudio() {
    const btn = document.getElementById('btn-apply-steering');
    const slider = document.getElementById('steer-intensity');
    const sliderVal = document.getElementById('val-steer-intensity');
    const conceptSel = document.getElementById('concept-select');
    const container = document.getElementById('steering-results-container');
    if (!btn || !container) return;

    if (slider && sliderVal) {
        slider.addEventListener('input', () => { sliderVal.textContent = slider.value; });
    }

    btn.addEventListener('click', async () => {
        btn.disabled = true;
        btn.textContent = 'Steering Representation...';
        try {
            const res = await fetch('/api/steering/apply', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    prompt: el.promptInput.value,
                    concept_name: conceptSel.value,
                    intensity: parseFloat(slider.value),
                }),
            });
            const data = await res.json();
            let html = `
                <div style="margin-bottom: 12px; font-weight: 700; color: ${data.prediction_flipped ? '#f59e0b' : '#10b981'};">
                    ${data.prediction_flipped ? '✦ PREDICTION SHIFTED by concept vector injection!' : 'Concept aligned: output remains stable.'}
                </div>
                <div class="diff-grid" style="margin-bottom: 16px;">
                    <div class="diff-col">
                        <h4>BASELINE PREDICTION</h4>
                        <div style="font-family: var(--font-mono); font-size: 0.85rem;">${data.baseline_prediction.token_str} (${(data.baseline_prediction.prob * 100).toFixed(1)}%)</div>
                        <div style="font-size: 0.75rem; color: #64748b; margin-top: 4px;">Alignment: ${data.concept_alignment_before}</div>
                    </div>
                    <div class="diff-col">
                        <h4>STEERED PREDICTION</h4>
                        <div style="font-family: var(--font-mono); font-size: 0.85rem; color: #06b6d4;">${data.steered_prediction.token_str} (${(data.steered_prediction.prob * 100).toFixed(1)}%)</div>
                        <div style="font-size: 0.75rem; color: #06b6d4; margin-top: 4px;">Alignment: ${data.concept_alignment_after}</div>
                    </div>
                </div>
            `;
            container.innerHTML = html;
        } catch (e) {
            alert('Steering error: ' + e.message);
        } finally {
            btn.disabled = false;
            btn.textContent = 'Apply Steering Vector';
        }
    });
}

// Deliberation Studio
function setupDeliberationStudio() {
    const btn = document.getElementById('btn-eval-deliberation');
    if (!btn) return;

    btn.addEventListener('click', async () => {
        btn.disabled = true;
        btn.textContent = 'Evaluating Cognition...';
        try {
            const res = await fetch('/api/deliberation', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    prompt: el.promptInput.value,
                    max_tokens: parseInt(el.paramMaxTok.value) || 16,
                    temperature: parseFloat(el.paramTemp.value) || 0.7,
                }),
            });
            const data = await res.json();

            document.getElementById('delib-certainty').textContent = data.cognitive_certainty;
            document.getElementById('delib-density').textContent = (data.deliberation_ratio * 100).toFixed(1) + '%';
            document.getElementById('delib-entropy').textContent = data.mean_entropy.toFixed(3);
            document.getElementById('delib-hesitations').textContent = data.hesitation_count;

            const tbody = document.getElementById('deliberation-tbody');
            if (!tbody) return;
            if (!data.steps || data.steps.length === 0) {
                tbody.innerHTML = '<tr><td colspan="7" class="empty-hint">No deliberation tokens generated.</td></tr>';
                return;
            }

            let html = '';
            data.steps.forEach(s => {
                const badge = s.is_hesitation_point
                    ? '<span class="status-badge" style="background: rgba(244, 63, 94, 0.2); color: #f43f5e;">Hesitation</span>'
                    : '<span class="status-badge" style="background: rgba(16, 185, 129, 0.2); color: #10b981;">Fluent</span>';
                const typeBadge = s.is_deliberation_token
                    ? '<span class="status-badge" style="background: rgba(245, 158, 11, 0.2); color: #f59e0b;">Deliberation</span>'
                    : '<span style="color: #64748b;">Direct</span>';
                html += `
                    <tr>
                        <td>${s.step_idx + 1}</td>
                        <td style="font-family: var(--font-mono); font-weight: 600;">'${s.token_str}'</td>
                        <td>${(s.probability * 100).toFixed(1)}%</td>
                        <td>${s.entropy.toFixed(3)}</td>
                        <td>${badge}</td>
                        <td>${typeBadge}</td>
                        <td style="font-family: var(--font-mono); font-size: 0.8rem; color: #94a3b8;">'${s.top_alternative}' (${(s.alternative_prob * 100).toFixed(1)}%)</td>
                    </tr>
                `;
            });
            tbody.innerHTML = html;
        } catch (e) {
            alert('Deliberation eval error: ' + e.message);
        } finally {
            btn.disabled = false;
            btn.textContent = 'Evaluate Cognitive Dynamics';
        }
    });
}

// SAE Studio
function setupSAEStudio() {
    const btn = document.getElementById('btn-decompose-sae');
    const layerInput = document.getElementById('sae-layer');
    const kSlider = document.getElementById('sae-k');
    const kVal = document.getElementById('val-sae-k');
    if (!btn) return;

    if (kSlider && kVal) {
        kSlider.addEventListener('input', () => { kVal.textContent = kSlider.value; });
    }

    btn.addEventListener('click', async () => {
        btn.disabled = true;
        btn.textContent = 'Decomposing Latents...';
        try {
            const res = await fetch('/api/sae/decompose', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    prompt: el.promptInput.value,
                    layer_idx: parseInt(layerInput.value) || 1,
                    k_sparsity: parseInt(kSlider.value) || 16,
                    top_features: 8,
                }),
            });
            const data = await res.json();

            document.getElementById('sae-out-layer').textContent = 'Layer ' + data.layer_idx;
            document.getElementById('sae-out-l0').textContent = data.l0_sparsity;
            document.getElementById('sae-out-var').textContent = (data.explained_variance * 100).toFixed(1) + '%';
            document.getElementById('sae-out-loss').textContent = data.reconstruction_loss.toFixed(4);

            const tbody = document.getElementById('sae-features-tbody');
            if (!tbody) return;
            if (!data.active_features || data.active_features.length === 0) {
                tbody.innerHTML = '<tr><td colspan="4" class="empty-hint">No active features identified.</td></tr>';
                return;
            }

            let html = '';
            data.active_features.forEach(f => {
                html += `
                    <tr>
                        <td style="font-family: var(--font-mono); font-weight: 700; color: #38bdf8;">#${f.feature_idx}</td>
                        <td style="font-size: 0.85rem;">${f.semantic_label || 'Untagged Feature'}</td>
                        <td style="font-family: var(--font-mono); font-weight: 600;">${f.activation.toFixed(4)}</td>
                        <td style="font-family: var(--font-mono); color: #94a3b8;">${f.decoder_norm.toFixed(3)}</td>
                    </tr>
                `;
            });
            tbody.innerHTML = html;
        } catch (e) {
            alert('SAE error: ' + e.message);
        } finally {
            btn.disabled = false;
            btn.textContent = 'Decompose Latent Representations';
        }
    });
}

// Speculative & Induction Circuits Studio
function setupSpecCircuitStudio() {
    const btnSpec = document.getElementById('btn-run-speculative');
    const btnCirc = document.getElementById('btn-run-circuits');
    const gammaSlider = document.getElementById('spec-gamma');
    const gammaVal = document.getElementById('val-spec-gamma');
    const specContainer = document.getElementById('speculative-decisions-container');
    const circContainer = document.getElementById('circuits-summary-container');

    if (gammaSlider && gammaVal) {
        gammaSlider.addEventListener('input', () => { gammaVal.textContent = gammaSlider.value; });
    }

    if (btnSpec && specContainer) {
        btnSpec.addEventListener('click', async () => {
            btnSpec.disabled = true;
            btnSpec.textContent = 'Verifying Draft...';
            try {
                const res = await fetch('/api/speculative/verify', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({
                        prefix: el.promptInput.value,
                        draft_gamma: parseInt(gammaSlider.value) || 4,
                    }),
                });
                const data = await res.json();

                document.getElementById('spec-out-proposed').textContent = data.proposed_tokens;
                document.getElementById('spec-out-accepted').textContent = data.accepted_tokens;
                document.getElementById('spec-out-speedup').textContent = data.speedup_ratio.toFixed(2) + 'x';

                let html = '';
                data.decisions.forEach(d => {
                    const statusTag = d.is_accepted
                        ? '<span class="status-badge" style="background: rgba(16, 185, 129, 0.2); color: #10b981;">ACCEPTED</span>'
                        : '<span class="status-badge" style="background: rgba(244, 63, 94, 0.2); color: #f43f5e;">REJECTED</span>';
                    html += `
                        <div style="font-family: var(--font-mono); font-size: 0.85rem; padding: 6px 0; border-bottom: 1px solid var(--border-color);">
                            <span>Pos ${d.position}: <strong>'${d.draft_token_str}'</strong> (q: ${d.draft_prob.toFixed(3)}, p: ${d.target_prob.toFixed(3)})</span>
                            <div style="margin-top: 2px;">${statusTag} ${d.is_accepted ? '' : '→ Resampled: \'' + (d.resampled_token_str || '') + '\''}</div>
                        </div>
                    `;
                });
                specContainer.innerHTML = html;
            } catch (e) {
                alert('Speculative verification error: ' + e.message);
            } finally {
                btnSpec.disabled = false;
                btnSpec.textContent = 'Verify Speculative Draft';
            }
        });
    }

    if (btnCirc && circContainer) {
        btnCirc.addEventListener('click', async () => {
            btnCirc.disabled = true;
            btnCirc.textContent = 'Evaluating Circuits...';
            try {
                const res = await fetch('/api/circuits/induction', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ seq_len: 16 }),
                });
                const data = await res.json();

                document.getElementById('circuit-out-heads').textContent = data.induction_heads + ' / ' + data.total_heads;

                let html = `<div style="font-size: 0.85rem; margin-bottom: 8px; color: #38bdf8;">Evaluated ${data.total_heads} attention heads across model layers</div>`;
                data.top_induction_heads.forEach(h => {
                    html += `
                        <div style="display: flex; justify-content: space-between; padding: 5px 0; border-bottom: 1px solid var(--border-color); font-family: var(--font-mono); font-size: 0.85rem;">
                            <span>Layer ${h.layer_idx}, Head ${h.head_idx}</span>
                            <span style="color: ${h.is_induction ? '#10b981' : '#94a3b8'};">Score: ${h.induction_score.toFixed(4)} ${h.is_induction ? '★' : ''}</span>
                        </div>
                    `;
                });
                circContainer.innerHTML = html;
            } catch (e) {
                alert('Circuits eval error: ' + e.message);
            } finally {
                btnCirc.disabled = false;
                btnCirc.textContent = 'Trace Induction Circuits';
            }
        });
    }
}

// Path Patching & Spectral Studio
function setupPathSpectralStudio() {
    const btnPath = document.getElementById('btn-run-path-patch');
    const cleanInput = document.getElementById('pp-clean-prompt');
    const corrInput = document.getElementById('pp-corr-prompt');
    const edgesTbody = document.getElementById('path-edges-tbody');

    if (btnPath && cleanInput && corrInput && edgesTbody) {
        btnPath.addEventListener('click', async () => {
            btnPath.disabled = true;
            btnPath.textContent = 'Computing Mediation...';
            try {
                const res = await fetch('/api/circuits/path-patching', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({
                        clean_prompt: cleanInput.value,
                        corrupted_prompt: corrInput.value,
                    }),
                });
                const data = await res.json();

                document.getElementById('pp-target-tok').textContent = `'${data.target_token}'`;
                document.getElementById('pp-total-effect').textContent = data.total_effect.toFixed(3);
                document.getElementById('pp-base-logit').textContent = data.baseline_logit.toFixed(3);
                document.getElementById('pp-corr-logit').textContent = data.corrupted_logit.toFixed(3);

                if (!data.edges || data.edges.length === 0) {
                    edgesTbody.innerHTML = '<tr><td colspan="5" class="empty-hint">No causal edges identified.</td></tr>';
                    return;
                }

                let html = '';
                data.edges.forEach(e => {
                    const statusTag = e.is_critical_path
                        ? '<span class="status-badge" style="background: rgba(245, 158, 11, 0.2); color: #f59e0b;">CRITICAL</span>'
                        : '<span style="color: #64748b;">Direct</span>';
                    html += `
                        <tr>
                            <td style="font-family: var(--font-mono); font-weight: 600;">${e.source}</td>
                            <td style="font-family: var(--font-mono); font-weight: 600; color: #38bdf8;">→ ${e.target}</td>
                            <td style="font-family: var(--font-mono);">${e.indirect_effect.toFixed(4)}</td>
                            <td style="font-family: var(--font-mono);">${(e.mediation_ratio * 100).toFixed(1)}%</td>
                            <td>${statusTag}</td>
                        </tr>
                    `;
                });
                edgesTbody.innerHTML = html;
            } catch (err) {
                alert('Path patching error: ' + err.message);
            } finally {
                btnPath.disabled = false;
                btnPath.textContent = 'Compute Edge Mediation';
            }
        });
    }

    const btnSpectral = document.getElementById('btn-run-spectral');
    const layerIn = document.getElementById('spec-layer-idx');
    const headIn = document.getElementById('spec-head-idx');
    const promContainer = document.getElementById('spec-promoted-tokens');
    const srcContainer = document.getElementById('spec-source-tokens');

    if (btnSpectral && layerIn && headIn && promContainer && srcContainer) {
        btnSpectral.addEventListener('click', async () => {
            btnSpectral.disabled = true;
            btnSpectral.textContent = 'Analyzing Spectrum...';
            try {
                const res = await fetch('/api/circuits/spectral-svd', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({
                        layer_idx: parseInt(layerIn.value) || 0,
                        head_idx: parseInt(headIn.value) || 0,
                        top_k_tokens: 4,
                    }),
                });
                const data = await res.json();

                document.getElementById('spec-out-archetype').textContent = data.head_archetype;
                document.getElementById('spec-out-qk-rank').textContent = data.qk.effective_rank.toFixed(2);
                document.getElementById('spec-out-ov-rank').textContent = data.ov.effective_rank.toFixed(2);
                document.getElementById('spec-out-copy-score').textContent = data.ov.copy_score.toFixed(4);

                let promHtml = '';
                (data.ov.top_target_tokens || []).forEach(t => {
                    promHtml += `
                        <div style="font-family: var(--font-mono); font-size: 0.85rem; padding: 4px 0; border-bottom: 1px solid var(--border-color);">
                            <span>'${t.token_str}'</span>
                            <span style="color: #10b981; float: right;">Boost: +${t.logit_boost.toFixed(3)}</span>
                        </div>
                    `;
                });
                promContainer.innerHTML = promHtml || '<div class="empty-hint">No token projections available.</div>';

                let srcHtml = '';
                (data.ov.top_source_tokens || []).forEach(t => {
                    srcHtml += `
                        <div style="font-family: var(--font-mono); font-size: 0.85rem; padding: 4px 0; border-bottom: 1px solid var(--border-color);">
                            <span>'${t.token_str}'</span>
                            <span style="color: #a78bfa; float: right;">Score: ${t.projection.toFixed(3)}</span>
                        </div>
                    `;
                });
                srcContainer.innerHTML = srcHtml || '<div class="empty-hint">No token projections available.</div>';
            } catch (err) {
                alert('Spectral error: ' + err.message);
            } finally {
                btnSpectral.disabled = false;
                btnSpectral.textContent = 'Analyze Circuit Spectrum';
            }
        });
    }
}

// Start application
window.addEventListener('DOMContentLoaded', init);
