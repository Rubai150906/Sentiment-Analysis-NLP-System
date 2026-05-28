// SentiMind AI - Frontend Controller

// Application State
let activeModel = "logistic_regression";
let predictionHistory = [];
let datasetStats = null;

// Benchmark cache for the cross-algorithm model comparison table
let cachedModelMetrics = {
    logistic_regression: null,
    naive_bayes: null,
    linear_svm: null
};

// Chart.js Instances
let charts = {
    rocCurve: null,
    vocabWeights: null,
    datasetBalance: null,
    datasetLength: null,
    datasetTopWords: null
};

// DOM Elements
const playgroundInput = document.getElementById("playground-input");
const charCountSpan = document.getElementById("char-count");
const wordCountSpan = document.getElementById("word-count");
const btnAnalyze = document.getElementById("btn-analyze");
const btnRetrain = document.getElementById("btn-retrain");
const btnExportMetrics = document.getElementById("btn-export-metrics");
const btnExportHistory = document.getElementById("btn-export-history");
const btnClearHistory = document.getElementById("btn-clear-history");

const systemStatusDot = document.getElementById("system-status-dot");
const systemStatusText = document.getElementById("system-status-text");

// Tuner elements
const tunerClassifier = document.getElementById("tuner-classifier");
const tunerSplit = document.getElementById("tuner-split");
const tunerSplitVal = document.getElementById("tuner-split-val");
const tunerVocab = document.getElementById("tuner-vocab");
const tunerVocabVal = document.getElementById("tuner-vocab-val");
const tunerSample = document.getElementById("tuner-sample");
const tunerSampleVal = document.getElementById("tuner-sample-val");
const tunerLoader = document.getElementById("tuner-loader");

// Initialize Frontend App
document.addEventListener("DOMContentLoaded", () => {
    checkBackendConnection();
    setupEventListeners();
    loadDatasetStats();
    loadModelMetrics(activeModel);
    loadAllModelMetrics(); // Cache benchmarks for comparison table
});

// Setup event listeners for UI interactive elements
function setupEventListeners() {
    // Realtime character and word counting
    playgroundInput.addEventListener("input", () => {
        const text = playgroundInput.value;
        charCountSpan.textContent = text.length;
        wordCountSpan.textContent = text.trim() === "" ? 0 : text.trim().split(/\s+/).length;
    });

    // Analyze click
    btnAnalyze.addEventListener("click", runSentimentPlayground);

    // Classifier Tuner Swapped -> load corresponding saved metrics
    tunerClassifier.addEventListener("change", (e) => {
        activeModel = e.target.value;
        loadModelMetrics(activeModel);
        renderComparisonTable(); // Instantly update active highlight in table
    });

    // Hyperparameter Sliders live text updates
    tunerSplit.addEventListener("input", (e) => {
        const val = e.target.value;
        tunerSplitVal.textContent = `${val}/${100 - val}`;
    });

    tunerVocab.addEventListener("input", (e) => {
        tunerVocabVal.textContent = Number(e.target.value).toLocaleString();
    });

    tunerSample.addEventListener("input", (e) => {
        tunerSampleVal.textContent = Number(e.target.value).toLocaleString();
    });

    // Retrain button
    btnRetrain.addEventListener("click", retrainModelJob);

    // CSV Exports
    btnExportMetrics.addEventListener("click", () => {
        window.open(`/api/export/metrics?model_type=${activeModel}`);
    });

    btnExportHistory.addEventListener("click", exportPredictionsCSV);
    
    btnClearHistory.addEventListener("click", () => {
        predictionHistory = [];
        updateHistoryUI();
    });
}

// 1. Connectivity Checker
async function checkBackendConnection() {
    try {
        const response = await fetch("/api/metrics?model_type=logistic_regression");
        if (response.ok) {
            systemStatusDot.style.backgroundColor = "var(--color-pos)";
            systemStatusDot.style.boxShadow = "0 0 10px var(--color-pos)";
            systemStatusText.textContent = "Backend Connected";
        } else {
            setOfflineStatus();
        }
    } catch (e) {
        setOfflineStatus();
    }
}

function setOfflineStatus() {
    systemStatusDot.style.backgroundColor = "var(--color-neg)";
    systemStatusDot.style.boxShadow = "0 0 10px var(--color-neg)";
    systemStatusText.textContent = "Backend Disconnected";
}

// 2. Playground Inference Pipeline (Phase 1)
async function runSentimentPlayground() {
    const text = playgroundInput.value.trim();
    if (!text) {
        alert("Please enter or paste a review to analyze.");
        return;
    }

    btnAnalyze.disabled = true;
    btnAnalyze.innerHTML = '<i class="fa-solid fa-spinner fa-spin"></i><span>Analyzing...</span>';

    try {
        const response = await fetch("/api/analyze", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ text: text, model_type: activeModel })
        });

        const data = await response.json();
        
        if (response.ok) {
            updatePlaygroundUI(data, text);
            
            // Add to session history
            const historyItem = {
                timestamp: new Date().toLocaleTimeString(),
                text: text,
                model: activeModel,
                sentiment: data.label,
                confidence_positive: data.confidence_positive,
                confidence_negative: data.confidence_negative
            };
            predictionHistory.unshift(historyItem); // Add to beginning
            updateHistoryUI();
        } else {
            alert(`Analysis failed: ${data.error}`);
        }
    } catch (err) {
        console.error("Error analyzing review:", err);
        alert("Error connecting to backend API.");
    } finally {
        btnAnalyze.disabled = false;
        btnAnalyze.innerHTML = '<i class="fa-solid fa-wand-magic-sparkles"></i><span>Analyze Sentiment</span>';
    }
}

// Updates sentiment widgets, gauges, and preprocessor lists
function updatePlaygroundUI(data, originalText) {
    const isPos = data.label === "positive";
    
    // A. Update Badge display
    const badge = document.getElementById("sentiment-badge-display");
    badge.className = `sentiment-badge ${data.label}`;
    badge.textContent = data.label;

    // B. Calculate primary confidence percentage
    const primaryProb = isPos ? data.confidence_positive : data.confidence_negative;
    const primaryPercent = Math.round(primaryProb * 100);
    
    document.getElementById("gauge-prob-percent").textContent = `${primaryPercent}%`;
    document.getElementById("gauge-prob-label").textContent = isPos ? "Positive" : "Negative";

    // C. Adjust SVG radial gauge offset
    const radialFill = document.getElementById("radial-gauge-fill");
    const circumference = 471.2; // 2 * pi * r = 2 * 3.14159 * 75
    const offset = circumference * (1.0 - primaryProb);
    radialFill.style.strokeDashoffset = offset;
    
    // Set circle stroke color depending on prediction
    if (isPos) {
        radialFill.style.stroke = "var(--color-pos)";
        radialFill.style.filter = "drop-shadow(0 0 6px var(--color-pos-glow))";
    } else {
        radialFill.style.stroke = "var(--color-neg)";
        radialFill.style.filter = "drop-shadow(0 0 6px var(--color-neg-glow))";
    }

    // D. Update Linear breakdown meters
    const posPercent = (data.confidence_positive * 100).toFixed(1);
    const negPercent = (data.confidence_negative * 100).toFixed(1);
    
    document.getElementById("pos-meter-val").textContent = `${posPercent}%`;
    document.getElementById("pos-meter-fill").style.width = `${posPercent}%`;
    document.getElementById("neg-meter-val").textContent = `${negPercent}%`;
    document.getElementById("neg-meter-fill").style.width = `${negPercent}%`;

    // E. NLP Stages logs
    document.getElementById("stage-raw").textContent = data.pipeline.raw;
    document.getElementById("stage-html").textContent = data.pipeline.html_cleaned || "(Clean, no changes)";
    document.getElementById("stage-clean").textContent = data.pipeline.lowercase_punc_removed || "(No text remaining)";
    
    // Tokens array layout
    const tokens = data.pipeline.tokenized;
    document.getElementById("stage-tokens").textContent = tokens.length > 0 ? tokens.join(" | ") : "Empty";
    
    // Stopwords removed list
    const filteredTokens = data.pipeline.stopwords_removed;
    document.getElementById("stage-stopwords").textContent = filteredTokens.length > 0 ? filteredTokens.join(" | ") : "Empty";

    // Extra metrics
    document.getElementById("stats-readability").textContent = data.text_stats.readability;
    document.getElementById("stats-chars").textContent = data.text_stats.char_count;
    document.getElementById("stats-words").textContent = data.text_stats.word_count;
    
    // Count active tokens (words recognized by the vectorizer)
    const activeTokens = data.word_contributions.filter(w => w.weight !== 0).length;
    
    // FIXED: Corrected the denominator display bug to be mathematically sound: active words of total raw word count
    document.getElementById("stats-contrib-tokens").textContent = `${activeTokens} of ${data.text_stats.word_count}`;

    // F. Render Word Highlights (Phase 2 - Killer Feature)
    renderWordHighlights(data.word_contributions);
}

// 3. Word Highlighting Explainer Panel (Phase 2 - Killer Feature)
function renderWordHighlights(contributions) {
    const highlightBox = document.getElementById("highlight-output");
    highlightBox.innerHTML = ""; // Clear text
    
    if (contributions.length === 0) {
        highlightBox.textContent = "No valid word coefficients to highlight.";
        return;
    }

    // Build the highlighted spans element by element
    contributions.forEach(token => {
        const rawWord = token.original_word;
        const weight = token.weight;
        
        if (weight === 0.0) {
            // Unrecognized vocabulary word or basic stopword, normal style
            const textNode = document.createTextNode(rawWord + " ");
            highlightBox.appendChild(textNode);
        } else {
            const span = document.createElement("span");
            span.className = "highlight-word";
            span.textContent = rawWord;
            
            // Format dynamic weight values for tooltips
            const sign = weight > 0 ? "+" : "";
            span.setAttribute("data-weight-label", `${token.normalized_word} (Weight: ${sign}${weight.toFixed(3)})`);
            
            // Calculate glowing background values based on coefficients magnitude
            const absWeight = Math.abs(weight);
            // Clamp opacity between 0.15 and 0.8
            const opacity = Math.min(0.8, Math.max(0.15, absWeight * 0.45));
            const borderOpacity = Math.min(0.9, opacity + 0.25);
            
            if (weight > 0) {
                // Positive contributor: Emerald green glow
                span.style.backgroundColor = `rgba(16, 185, 129, ${opacity})`;
                span.style.border = `1px solid rgba(16, 185, 129, ${borderOpacity})`;
                span.style.color = "#ffffff";
            } else {
                // Negative contributor: Rose red glow
                span.style.backgroundColor = `rgba(244, 63, 94, ${opacity})`;
                span.style.border = `1px solid rgba(244, 63, 94, ${borderOpacity})`;
                span.style.color = "#ffffff";
            }
            
            highlightBox.appendChild(span);
            // Append spacer after span
            highlightBox.appendChild(document.createTextNode(" "));
        }
    });
}

// 4. Model Dashboard Metrics & Chart.js Integration (Phase 3)
async function loadModelMetrics(modelType) {
    try {
        const response = await fetch(`/api/metrics?model_type=${modelType}`);
        const data = await response.json();
        
        if (response.ok && data.trained) {
            updateMetricsDashboardUI(data.metrics, data.hyperparameters);
        } else {
            console.log(`Model ${modelType} is not trained yet.`);
        }
    } catch (e) {
        console.error("Error loading model metrics:", e);
    }
}

function updateMetricsDashboardUI(metrics, hyperparams) {
    // A. Update Mini Card metrics percentages
    document.getElementById("metric-accuracy").textContent = `${(metrics.accuracy * 100).toFixed(2)}%`;
    document.getElementById("metric-f1").textContent = `${(metrics.f1_score * 100).toFixed(2)}%`;
    document.getElementById("metric-precision").textContent = `${(metrics.precision * 100).toFixed(2)}%`;
    document.getElementById("metric-recall").textContent = `${(metrics.recall * 100).toFixed(2)}%`;

    // Update hyperparameter sliders to match currently loaded model
    tunerClassifier.value = activeModel;
    
    tunerSplit.value = hyperparams.train_ratio * 100;
    tunerSplitVal.textContent = `${hyperparams.train_ratio * 100}/${Math.round((1 - hyperparams.train_ratio) * 100)}`;
    
    tunerVocab.value = hyperparams.max_features;
    tunerVocabVal.textContent = Number(hyperparams.max_features).toLocaleString();
    
    tunerSample.value = hyperparams.sample_size;
    tunerSampleVal.textContent = Number(hyperparams.sample_size).toLocaleString();

    // AUC Score Badge
    document.getElementById("roc-auc-badge").textContent = `AUC: ${metrics.roc_curve.auc.toFixed(3)}`;

    // B. Draw/Redraw Charts (Phase 3)
    renderConfusionMatrixGrid(metrics.confusion_matrix); // FIXED: Swapped canvas bar chart for custom HTML grid
    renderRocCurveChart(metrics.roc_curve);
    renderVocabWeightsChart(metrics.weights);
}

// Chart 1: Confusion Matrix Grid (Rendered as 2x2 Heatmap grid with visual shading and values)
function renderConfusionMatrixGrid(cm) {
    document.getElementById("cm-tp-val").textContent = Number(cm.true_positive).toLocaleString();
    document.getElementById("cm-tn-val").textContent = Number(cm.true_negative).toLocaleString();
    document.getElementById("cm-fp-val").textContent = Number(cm.false_positive).toLocaleString();
    document.getElementById("cm-fn-val").textContent = Number(cm.false_negative).toLocaleString();
    
    // Add percentage labels to details if desired
    const total = cm.true_positive + cm.true_negative + cm.false_positive + cm.false_negative;
    const tpPct = ((cm.true_positive / total) * 100).toFixed(1);
    const tnPct = ((cm.true_negative / total) * 100).toFixed(1);
    const fpPct = ((cm.false_positive / total) * 100).toFixed(1);
    const fnPct = ((cm.false_negative / total) * 100).toFixed(1);
    
    document.getElementById("cm-tp").setAttribute("title", `True Positive: ${tpPct}% of test set`);
    document.getElementById("cm-tn").setAttribute("title", `True Negative: ${tnPct}% of test set`);
    document.getElementById("cm-fp").setAttribute("title", `False Positive: ${fpPct}% of test set`);
    document.getElementById("cm-fn").setAttribute("title", `False Negative: ${fnPct}% of test set`);
}

// Chart 2: ROC-AUC Line Graph
function renderRocCurveChart(roc) {
    const ctx = document.getElementById("rocCurveChart").getContext("2d");
    
    if (charts.rocCurve) {
        charts.rocCurve.destroy();
    }

    // Prepare chart data pairs (FPR, TPR)
    const points = roc.fpr.map((fprVal, index) => ({
        x: fprVal,
        y: roc.tpr[index]
    }));

    charts.rocCurve = new Chart(ctx, {
        type: 'line',
        data: {
            datasets: [
                {
                    label: 'Model ROC',
                    data: points,
                    borderColor: '#a855f7',
                    borderWidth: 2.5,
                    fill: false,
                    tension: 0.1,
                    pointRadius: 1,
                    pointHoverRadius: 4
                },
                {
                    label: 'Random Guess',
                    data: [{x: 0, y: 0}, {x: 1, y: 1}],
                    borderColor: 'rgba(255, 255, 255, 0.25)',
                    borderWidth: 1.5,
                    borderDash: [5, 5],
                    fill: false,
                    pointRadius: 0
                }
            ]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: { display: false },
                tooltip: {
                    backgroundColor: 'rgba(15, 23, 42, 0.95)',
                    callbacks: {
                        label: function(context) {
                            return `FPR: ${context.parsed.x.toFixed(3)}, TPR: ${context.parsed.y.toFixed(3)}`;
                        }
                    }
                }
            },
            scales: {
                x: {
                    type: 'linear',
                    position: 'bottom',
                    title: { display: true, text: 'False Positive Rate', color: '#64748b', font: { size: 10 } },
                    grid: { color: 'rgba(255,255,255,0.03)' },
                    ticks: { color: '#64748b' },
                    min: 0,
                    max: 1
                },
                y: {
                    title: { display: true, text: 'True Positive Rate', color: '#64748b', font: { size: 10 } },
                    grid: { color: 'rgba(255,255,255,0.05)' },
                    ticks: { color: '#64748b' },
                    min: 0,
                    max: 1
                }
            }
        }
    });
}

// Chart 3: Top Vocabulary Feature Weights Coefficients Chart (Two-sided horizontal bars)
function renderVocabWeightsChart(weights) {
    const ctx = document.getElementById("vocabWeightsChart").getContext("2d");
    
    if (charts.vocabWeights) {
        charts.vocabWeights.destroy();
    }

    // Combine top positive (ascending) and negative (descending) coefficients
    const negs = [...weights.negative].reverse(); // Negative weights will be negative values
    const poss = [...weights.positive];

    // Plot negative weights as actual negative values and positive as positive values
    const labels = [];
    const values = [];
    const colors = [];
    const borders = [];

    negs.forEach(item => {
        labels.push(item.word);
        // Naive Bayes outputs relative log-probabilities (always positive ratio), scale negative accordingly
        const val = activeModel === "naive_bayes" ? -item.weight : item.weight;
        values.push(val);
        colors.push('rgba(244, 63, 94, 0.6)'); // red
        borders.push('#f43f5e');
    });

    // Spacer block in between positive and negative
    poss.reverse().forEach(item => {
        labels.push(item.word);
        values.push(item.weight);
        colors.push('rgba(16, 185, 129, 0.6)'); // green
        borders.push('#10b981');
    });

    charts.vocabWeights = new Chart(ctx, {
        type: 'pointer' in Chart.defaults ? 'pointer' : 'bar',
        data: {
            labels: labels,
            datasets: [{
                data: values,
                backgroundColor: colors,
                borderColor: borders,
                borderWidth: 1.2,
                borderRadius: 4
            }]
        },
        options: {
            indexAxis: 'y', // Makes it a horizontal bar chart!
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: { display: false },
                tooltip: {
                    backgroundColor: 'rgba(15, 23, 42, 0.95)',
                    callbacks: {
                        label: function(context) {
                            return `Weight Coefficient: ${context.parsed.x.toFixed(4)}`;
                        }
                    }
                }
            },
            scales: {
                x: {
                    grid: { color: 'rgba(255,255,255,0.05)' },
                    ticks: { color: '#64748b' }
                },
                y: {
                    grid: { display: false },
                    ticks: { color: '#e2e8f0', font: { size: 10 } }
                }
            }
        }
    });
}

// 5. Dataset Insights Panel Dashboard
async function loadDatasetStats() {
    try {
        const response = await fetch("/api/stats");
        const data = await response.json();
        
        if (response.ok) {
            datasetStats = data;
            
            // Mini Stats Cards
            document.getElementById("dataset-total").textContent = Number(data.total_records).toLocaleString();
            document.getElementById("dataset-avg-char").textContent = `${Number(data.avg_characters).toLocaleString()} chars`;
            document.getElementById("dataset-avg-words").textContent = `${data.avg_words} words`;

            // Draw Charts
            renderDatasetBalanceChart(data.sentiment_distribution);
            renderDatasetLengthChart(data.length_distribution);
            renderDatasetTopWordsChart(data.top_positive_words, data.top_negative_words);
        }
    } catch (e) {
        console.error("Error loading dataset stats:", e);
    }
}

// Doughnut class balance
function renderDatasetBalanceChart(distribution) {
    const ctx = document.getElementById("datasetBalanceChart").getContext("2d");
    if (charts.datasetBalance) {
        charts.datasetBalance.destroy();
    }

    const labels = Object.keys(distribution).map(k => k.toUpperCase());
    const values = Object.values(distribution);

    charts.datasetBalance = new Chart(ctx, {
        type: 'doughnut',
        data: {
            labels: labels,
            datasets: [{
                data: values,
                backgroundColor: ['rgba(16, 185, 129, 0.6)', 'rgba(244, 63, 94, 0.6)'],
                borderColor: ['#10b981', '#f43f5e'],
                borderWidth: 1.5
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: {
                    position: 'bottom',
                    labels: { color: '#94a3b8', font: { size: 11 } }
                }
            },
            cutout: '70%'
        }
    });
}

// Word Count Histogram Bar Chart
function renderDatasetLengthChart(hist) {
    const ctx = document.getElementById("datasetLengthChart").getContext("2d");
    if (charts.datasetLength) {
        charts.datasetLength.destroy();
    }

    charts.datasetLength = new Chart(ctx, {
        type: 'bar',
        data: {
            labels: hist.bins,
            datasets: [{
                data: hist.counts,
                backgroundColor: 'rgba(99, 102, 241, 0.45)',
                borderColor: '#6366f1',
                borderWidth: 1,
                borderRadius: 4
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: { display: false }
            },
            scales: {
                y: {
                    grid: { color: 'rgba(255,255,255,0.05)' },
                    ticks: { color: '#64748b' }
                },
                x: {
                    title: { display: true, text: 'Review Word Count Bins', color: '#64748b', font: { size: 10 } },
                    grid: { display: false },
                    ticks: { color: '#64748b', font: { size: 9 } }
                }
            }
        }
    });
}

// Top Frequent words chart
function renderDatasetTopWordsChart(posWords, negWords) {
    const ctx = document.getElementById("datasetTopWordsChart").getContext("2d");
    if (charts.datasetTopWords) {
        charts.datasetTopWords.destroy();
    }

    // Take top 10 from each
    const topPos = posWords.slice(0, 10);
    const topNeg = negWords.slice(0, 10);

    const labels = [];
    const posCounts = [];
    const negCounts = [];

    // Combine labels uniquely
    topPos.forEach(p => {
        if (!labels.includes(p.word)) labels.push(p.word);
    });
    topNeg.forEach(n => {
        if (!labels.includes(n.word)) labels.push(n.word);
    });

    labels.forEach(label => {
        const pObj = topPos.find(x => x.word === label);
        posCounts.push(pObj ? pObj.count : 0);
        
        const nObj = topNeg.find(x => x.word === label);
        negCounts.push(nObj ? nObj.count : 0);
    });

    charts.datasetTopWords = new Chart(ctx, {
        type: 'bar',
        data: {
            labels: labels,
            datasets: [
                {
                    label: 'Positive Reviews Frequency',
                    data: posCounts,
                    backgroundColor: 'rgba(16, 185, 129, 0.5)',
                    borderColor: '#10b981',
                    borderWidth: 1,
                    borderRadius: 4
                },
                {
                    label: 'Negative Reviews Frequency',
                    data: negCounts,
                    backgroundColor: 'rgba(244, 63, 94, 0.5)',
                    borderColor: '#f43f5e',
                    borderWidth: 1,
                    borderRadius: 4
                }
            ]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: {
                    position: 'top',
                    labels: { color: '#94a3b8', font: { size: 10 } }
                }
            },
            scales: {
                y: {
                    grid: { color: 'rgba(255,255,255,0.05)' },
                    ticks: { color: '#64748b' }
                },
                x: {
                    grid: { display: false },
                    ticks: { color: '#cbd5e1', font: { size: 10 } }
                }
            }
        }
    });
}

// 6. Hyperparameter Live Retraining Control (Phase 4)
async function retrainModelJob() {
    const splitRatio = tunerSplit.value / 100.0;
    const maxVocab = parseInt(tunerVocab.value);
    const sampleSize = parseInt(tunerSample.value);
    
    btnRetrain.disabled = true;
    btnRetrain.innerHTML = '<i class="fa-solid fa-spinner fa-spin"></i><span>Retraining Model...</span>';
    tunerLoader.style.display = "flex";

    try {
        const response = await fetch("/api/train", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
                model_type: activeModel,
                max_features: maxVocab,
                train_ratio: splitRatio,
                sample_size: sampleSize,
                ngram_min: 1,
                ngram_max: 2
            })
        });

        const data = await response.json();
        
        if (response.ok && data.success) {
            updateMetricsDashboardUI(data.metrics, {
                train_ratio: splitRatio,
                max_features: maxVocab,
                sample_size: sampleSize
            });
            
            // Refresh cachers & redraw comparison benchmarks table
            await loadAllModelMetrics();
            
            // Re-trigger inference if we have input text to adapt highlights immediately!
            if (playgroundInput.value.trim().length > 0) {
                runSentimentPlayground();
            }
            
            alert(`Model retrained successfully! Accuracy: ${(data.metrics.accuracy * 100).toFixed(2)}%`);
        } else {
            alert(`Training job failed: ${data.error}`);
        }
    } catch (e) {
        console.error("Retrain HTTP Error:", e);
        alert("Server failed or connection timed out during training.");
    } finally {
        btnRetrain.disabled = false;
        btnRetrain.innerHTML = '<i class="fa-solid fa-dumbbell"></i><span>Retrain Custom Model</span>';
        tunerLoader.style.display = "none";
    }
}

// 7. Dynamic Cross-Algorithm Benchmarks Table Populator (New Feature!)
async function loadAllModelMetrics() {
    const models = ["logistic_regression", "naive_bayes", "linear_svm"];
    for (const model of models) {
        try {
            const response = await fetch(`/api/metrics?model_type=${model}`);
            const data = await response.json();
            if (response.ok && data.trained) {
                cachedModelMetrics[model] = data.metrics;
            } else {
                cachedModelMetrics[model] = null;
            }
        } catch (e) {
            console.error(`Error loading metrics for ${model}:`, e);
        }
    }
    renderComparisonTable();
}

function renderComparisonTable() {
    const tbody = document.getElementById("comparison-table-body");
    if (!tbody) return;
    
    tbody.innerHTML = "";
    
    const algos = [
        { id: "logistic_regression", name: "Logistic Regression" },
        { id: "naive_bayes", name: "Multinomial Naive Bayes" },
        { id: "linear_svm", name: "Linear Support Vector Machine" }
    ];
    
    algos.forEach(algo => {
        const metrics = cachedModelMetrics[algo.id];
        const row = document.createElement("tr");
        if (algo.id === activeModel) {
            row.className = "active-row";
        }
        
        if (metrics) {
            const statusBadge = algo.id === activeModel 
                ? '<span class="badge-active">ACTIVE</span>' 
                : '<span class="badge-cached">CACHED</span>';
                
            row.innerHTML = `
                <td><span class="algo-name">${algo.name}</span></td>
                <td><strong>${(metrics.accuracy * 100).toFixed(2)}%</strong></td>
                <td>${(metrics.precision * 100).toFixed(2)}%</td>
                <td>${(metrics.recall * 100).toFixed(2)}%</td>
                <td>${(metrics.f1_score * 100).toFixed(2)}%</td>
                <td>${statusBadge}</td>
            `;
        } else {
            row.innerHTML = `
                <td><span class="algo-name">${algo.name}</span></td>
                <td>-</td>
                <td>-</td>
                <td>-</td>
                <td>-</td>
                <td><span class="badge-not-trained">NOT TRAINED</span></td>
            `;
        }
        tbody.appendChild(row);
    });
}

// 8. Prediction History logger rendering
function updateHistoryUI() {
    const list = document.getElementById("predictions-history-list");
    list.innerHTML = "";

    if (predictionHistory.length === 0) {
        list.innerHTML = `
            <div style="text-align: center; color: var(--text-low); padding: 30px; font-size: 0.9rem;">
                No predictions run in this session yet. Try typing a review and clicking "Analyze Sentiment"!
            </div>
        `;
        return;
    }

    predictionHistory.forEach(item => {
        const element = document.createElement("div");
        element.className = "history-item";
        
        const isPos = item.sentiment === "positive";
        const primaryProb = isPos ? item.confidence_positive : item.confidence_negative;
        const formattedConf = `${Math.round(primaryProb * 100)}%`;

        element.innerHTML = `
            <div class="history-item-left">
                <div class="history-item-text">${item.text}</div>
                <div class="history-item-meta">${item.timestamp} | Model: ${item.model}</div>
            </div>
            <div class="history-item-right">
                <span class="history-item-badge ${item.sentiment}">${item.sentiment}</span>
                <span class="history-item-conf">${formattedConf}</span>
            </div>
        `;
        
        list.appendChild(element);
    });
}

// 9. Custom CSV downloads builder
async function exportPredictionsCSV() {
    if (predictionHistory.length === 0) {
        alert("No playground prediction history to export yet.");
        return;
    }

    try {
        const response = await fetch("/api/export/predictions", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ history: predictionHistory })
        });

        if (response.ok) {
            const blob = await response.blob();
            const url = window.URL.createObjectURL(blob);
            const a = document.createElement("a");
            a.href = url;
            a.download = "sentiment_history_export.csv";
            document.body.appendChild(a);
            a.click();
            a.remove();
        } else {
            alert("Failed to compile CSV payload.");
        }
    } catch (e) {
        console.error("Export History Error:", e);
    }
}
