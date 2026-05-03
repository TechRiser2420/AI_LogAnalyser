document.addEventListener('DOMContentLoaded', async () => {
    // Use dynamic import to avoid CORS issues when opening file:// directly
    const { pipeline, cos_sim } = await import('https://cdn.jsdelivr.net/npm/@xenova/transformers@2.17.2');
    // UI Elements
    const logInput = document.getElementById('logInput');
    const analyzeBtn = document.getElementById('analyzeBtn');
    const uploadBtn = document.getElementById('uploadBtn');
    const fileInput = document.getElementById('fileInput');
    const sampleBtn = document.getElementById('sampleBtn');
    const regenerateBtn = document.getElementById('regenerateBtn');
    const loadingSpinner = document.getElementById('loadingSpinner');
    const btnText = analyzeBtn.querySelector('.btn-text');
    const errorMessage = document.getElementById('errorMessage');
    const outputArea = document.getElementById('outputArea');
    const cardsGrid = document.getElementById('cardsGrid');
    const rawFallback = document.getElementById('rawFallback');
    const rawFallbackContent = document.getElementById('rawFallbackContent');
    const ragStatus = document.getElementById('ragStatus');
    const mainContent = document.querySelector('.main-content');
    const appContainer = document.querySelector('.container');

    // State
    let extractor = null;
    let kbEmbeddings = [];

    // Mock Knowledge Base
    const knowledgeBase = [
        {
            issue: "Database connection timeout",
            resolution: "Verify that the PostgreSQL instance is running. Check AWS Security Group sg-01234 to ensure port 5432 is open for the worker nodes. Restart the DB proxy."
        },
        {
            issue: "Service unavailable: UserService",
            resolution: "The UserService deployment might be out of memory (OOMKilled). Increase the memory limit in the Kubernetes deployment file to 512Mi and restart the pods."
        },
        {
            issue: "Redis connection reset by peer",
            resolution: "ElastiCache Redis node might be undergoing maintenance. Check AWS health dashboard. If node is healthy, verify the redis connection pool size is under 5000."
        }
    ];

    const sampleLogs = `2026-04-30 10:15:23 ERROR Database connection timeout
2026-04-30 10:15:24 WARN Retry attempt failed
2026-04-30 10:15:25 ERROR Service unavailable: UserService
2026-04-30 10:15:26 INFO Request failed for /api/user/profile`;

    const PROMPT_TEMPLATE = `You are a senior production support engineer specializing in debugging distributed systems.

Analyze the following logs and return a structured JSON response.

Here is some internal company documentation that matches the issue. Use this heavily to formulate your suggested fix and root cause:
"""
{{rag_context}}
"""

Instructions:
* Be precise and technical
* Avoid generic explanations
* Infer root causes based on log patterns and the provided company documentation
* Keep responses concise
* Do NOT include any text outside JSON
* ALWAYS provide a detailed "fix", even if it is just a general troubleshooting step.

Return JSON in this exact format:
{
"errorSummary": "",
"keyIssues": [],
"rootCause": "",
"impact": "",
"fix": "",
"testCases": [],
"severity": "Low | Medium | High"
}

Logs:
{{logs_input}}`;

    // Initialize RAG silently in background
    initRAG();

    async function initRAG() {
        try {
            ragStatus.classList.remove('hidden');
            ragStatus.textContent = 'Downloading local AI RAG engine (only happens once)...';

            // Load feature extraction pipeline
            extractor = await pipeline('feature-extraction', 'Xenova/all-MiniLM-L6-v2');

            ragStatus.textContent = 'Indexing company documentation...';
            // Pre-calculate embeddings for the Knowledge Base
            for (const doc of knowledgeBase) {
                const output = await extractor(doc.issue + " " + doc.resolution, { pooling: 'mean', normalize: true });
                kbEmbeddings.push({
                    doc: doc,
                    embedding: output.data
                });
            }

            ragStatus.textContent = '✅ RAG Engine Ready';
            setTimeout(() => { ragStatus.classList.add('hidden'); }, 3000);
        } catch (e) {
            console.error("RAG init failed:", e);
            ragStatus.textContent = '❌ Failed to load local RAG engine. Operating without it.';
            setTimeout(() => { ragStatus.classList.add('hidden'); }, 4000);
        }
    }

    sampleBtn.addEventListener('click', () => {
        logInput.value = sampleLogs;
    });

    uploadBtn.addEventListener('click', () => {
        fileInput.click();
    });

    fileInput.addEventListener('change', (e) => {
        const file = e.target.files[0];
        if (!file) return;

        const reader = new FileReader();
        reader.onload = (event) => {
            logInput.value = event.target.result;
        };
        reader.onerror = () => {
            showError("Failed to read the file.");
        };
        reader.readAsText(file);
        fileInput.value = '';
    });

    analyzeBtn.addEventListener('click', () => performAnalysis());
    regenerateBtn.addEventListener('click', () => performAnalysis());

    async function performAnalysis() {
        const rawLogs = logInput.value.trim();

        if (!rawLogs) {
            showError("Please paste some logs to analyze.");
            return;
        }

        // Prevent API 400 errors by truncating extremely long log files
        // We take the last 15,000 characters (usually where the error is)
        const logs = rawLogs.length > 15000
            ? "... [LOGS TRUNCATED DUE TO SIZE] ...\n" + rawLogs.slice(-15000)
            : rawLogs;

        hideError();
        setLoading(true);

        try {
            // 1. RAG Retrieval Step
            let ragContext = "No internal documentation found.";
            if (extractor && kbEmbeddings.length > 0) {
                ragStatus.classList.remove('hidden');
                ragStatus.textContent = 'Searching internal docs...';

                // Embed the input logs
                const inputEmbedding = await extractor(logs, { pooling: 'mean', normalize: true });

                // Find top match
                let bestMatch = null;
                let highestScore = -1;

                for (const kb of kbEmbeddings) {
                    const score = cos_sim(inputEmbedding.data, kb.embedding);
                    if (score > highestScore) {
                        highestScore = score;
                        bestMatch = kb.doc;
                    }
                }

                // If similarity is decent, use it
                if (bestMatch && highestScore > 0.15) { // low threshold since logs are messy
                    ragContext = `Issue: ${bestMatch.issue}\nResolution: ${bestMatch.resolution}`;
                }
                ragStatus.classList.add('hidden');
            }

            // 2. LLM Call
            const response = await callFreeAPI(logs, ragContext);
            renderResults(response);
            regenerateBtn.classList.remove('hidden');
        } catch (error) {
            showError(error);
        } finally {
            setLoading(false);
            ragStatus.classList.add('hidden');
        }
    }

    async function callFreeAPI(logs, ragContext) {
        let prompt = PROMPT_TEMPLATE.replace('{{logs_input}}', logs);
        prompt = prompt.replace('{{rag_context}}', ragContext);

        const response = await fetch('https://text.pollinations.ai/', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify({
                messages: [{ role: 'user', content: prompt }],
                jsonMode: true
            })
        });

        if (!response.ok) {
            throw new Error(`API Error: ${response.status}`);
        }

        const text = await response.text();

        try {
            return JSON.parse(text);
        } catch (e) {
            const match = text.match(/```(?:json)?\n([\s\S]*?)\n```/);
            if (match && match[1]) {
                try {
                    return JSON.parse(match[1]);
                } catch (e2) {
                    throw { rawResponse: text, message: "Failed to parse JSON response." };
                }
            }
            throw { rawResponse: text, message: "Failed to parse JSON response." };
        }
    }

    function renderResults(data) {
        outputArea.classList.remove('hidden');
        mainContent.classList.add('split-view');
        appContainer.classList.add('wide-mode');
        cardsGrid.innerHTML = '';
        rawFallback.classList.add('hidden');

        const rawSeverity = data.severity || 'Unknown';
        let severityClass = 'badge-unknown';
        const lowerSev = rawSeverity.toLowerCase();
        if (lowerSev.includes('low')) severityClass = 'badge-low';
        else if (lowerSev.includes('medium')) severityClass = 'badge-medium';
        else if (lowerSev.includes('high')) severityClass = 'badge-high';

        data.fix = data.fix || "No specific fix could be determined from the logs. Please review the root cause and investigate further.";
        data.rootCause = data.rootCause || "Unknown root cause.";

        const sections = [
            { id: 'severity', title: 'Severity Level', content: `<span class="badge ${severityClass}">${escapeHTML(rawSeverity)}</span>`, fullWidth: false },
            { id: 'summary', title: 'Error Summary', content: `<p>${escapeHTML(data.errorSummary)}</p>`, fullWidth: true },
            { id: 'issues', title: 'Key Issues Detected', content: formatList(data.keyIssues), fullWidth: true },
            { id: 'rootCause', title: 'Probable Root Cause', content: `<p>${escapeHTML(data.rootCause)}</p>`, fullWidth: false },
            { id: 'impact', title: 'Impact Analysis', content: `<p>${escapeHTML(data.impact)}</p>`, fullWidth: false },
            { id: 'fix', title: 'Suggested Fix', content: `<p>${escapeHTML(data.fix)}</p>`, fullWidth: true },
            { id: 'testCases', title: 'Suggested Test Cases', content: formatList(data.testCases), fullWidth: true }
        ];

        sections.forEach(sec => {
            if (sec.content && sec.content !== '<p></p>' && sec.content !== '') {
                const card = document.createElement('div');
                card.className = `card ${sec.fullWidth ? 'card-full-width' : ''}`;

                card.innerHTML = `
                    <div class="card-header">
                        <h2>${sec.title}</h2>
                        <button class="copy-btn" onclick="copyCardContent(this)">Copy</button>
                    </div>
                    <div class="card-content">${sec.content}</div>
                `;

                cardsGrid.appendChild(card);
            }
        });
    }

    function formatList(items) {
        if (!items || !Array.isArray(items) || items.length === 0) return '';
        const lis = items.map(item => `<li>${escapeHTML(item)}</li>`).join('');
        return `<ul>${lis}</ul>`;
    }

    function escapeHTML(str) {
        if (!str) return '';
        if (typeof str !== 'string') str = String(str);
        const div = document.createElement('div');
        div.textContent = str;
        return div.innerHTML;
    }

    function showError(msg) {
        mainContent.classList.remove('split-view');
        appContainer.classList.remove('wide-mode');
        if (typeof msg === 'object' && msg.rawResponse) {
            errorMessage.textContent = msg.message;
            errorMessage.classList.remove('hidden');
            outputArea.classList.remove('hidden');
            cardsGrid.innerHTML = '';
            rawFallback.classList.remove('hidden');
            rawFallbackContent.textContent = msg.rawResponse;
        } else {
            errorMessage.textContent = msg.message || msg;
            errorMessage.classList.remove('hidden');
            outputArea.classList.add('hidden');
        }
    }

    function hideError() {
        errorMessage.classList.add('hidden');
        errorMessage.textContent = '';
    }

    function setLoading(isLoading) {
        analyzeBtn.disabled = isLoading;
        if (isLoading) {
            btnText.textContent = 'Analyzing...';
            loadingSpinner.classList.remove('hidden');
        } else {
            btnText.textContent = 'Analyze Logs';
            loadingSpinner.classList.add('hidden');
        }
    }

    window.copyCardContent = function (btn) {
        const contentDiv = btn.closest('.card').querySelector('.card-content');
        const textToCopy = contentDiv.innerText;

        navigator.clipboard.writeText(textToCopy).then(() => {
            const originalText = btn.textContent;
            btn.textContent = 'Copied!';
            setTimeout(() => {
                btn.textContent = originalText;
            }, 2000);
        });
    }

    const rawCopyBtn = document.querySelector('[data-target="rawFallbackContent"]');
    if (rawCopyBtn) {
        rawCopyBtn.addEventListener('click', () => {
            const textToCopy = rawFallbackContent.textContent;
            navigator.clipboard.writeText(textToCopy).then(() => {
                const originalText = rawCopyBtn.textContent;
                rawCopyBtn.textContent = 'Copied!';
                setTimeout(() => {
                    rawCopyBtn.textContent = originalText;
                }, 2000);
            });
        });
    }
});
