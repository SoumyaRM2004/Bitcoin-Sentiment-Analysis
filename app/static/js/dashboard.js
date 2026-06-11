/**
 * Bitcoin Risk Analytics — Dynamic Dashboard Script
 * ===================================================
 * Manages UI updates, Plotly chart generation, data formatting,
 * and AJAX predictions for the Flask web application.
 */

document.addEventListener("DOMContentLoaded", function () {
    // Set Header Timestamp
    const timestampEl = document.getElementById("headerTimestamp");
    if (timestampEl) {
        const options = { weekday: 'long', year: 'numeric', month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit' };
        timestampEl.innerText = new Date().toLocaleDateString('en-US', options);
    }

    // Initialize Dashboard Page if elements are present
    if (document.getElementById("gaugeRiskScore")) {
        initDashboard();
    }
});

// Common Plotly Style Settings for Dark Theme
const PLOTLY_LAYOUT_BASE = {
    paper_bgcolor: 'rgba(0,0,0,0)',
    plot_bgcolor: 'rgba(0,0,0,0)',
    font: {
        family: "'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif",
        color: '#8892b0'
    },
    margin: { t: 40, r: 20, l: 50, b: 40 },
    xaxis: {
        gridcolor: 'rgba(79, 140, 255, 0.06)',
        zerolinecolor: 'rgba(79, 140, 255, 0.12)',
        tickcolor: 'rgba(79, 140, 255, 0.15)',
        tickfont: { color: '#8892b0' }
    },
    yaxis: {
        gridcolor: 'rgba(79, 140, 255, 0.06)',
        zerolinecolor: 'rgba(79, 140, 255, 0.12)',
        tickcolor: 'rgba(79, 140, 255, 0.15)',
        tickfont: { color: '#8892b0' }
    }
};

/**
 * Return hexadecimal color mapping for a given risk score.
 */
function getRiskColor(score) {
    if (score < 25) return '#00ff88'; // Low (Green)
    if (score < 50) return '#ffd700'; // Moderate (Yellow)
    if (score < 75) return '#ff8c00'; // High (Orange)
    return '#ff4444';                // Extreme (Red)
}

/**
 * Render standard semi-gauge indicator.
 */
function drawGaugeChart(elementId, value, title, rangeMax = 100) {
    const barColor = getRiskColor(value);
    const data = [
        {
            type: "indicator",
            mode: "gauge+number",
            value: value,
            number: { 
                font: { size: 32, color: '#e0e6ff', weight: '700' },
                valueformat: elementId.includes('Sentiment') || elementId.includes('Attention') ? '.0f' : '.1f'
            },
            gauge: {
                axis: { 
                    range: [0, rangeMax], 
                    tickwidth: 1, 
                    tickcolor: "rgba(8, 12, 25, 0.8)",
                    tickfont: { size: 10, color: '#5a6480' }
                },
                bar: { color: barColor, thickness: 0.3 },
                bgcolor: "rgba(10, 14, 30, 0.4)",
                borderwidth: 1,
                bordercolor: "rgba(79, 140, 255, 0.15)",
                steps: [
                    { range: [0, 25], color: "rgba(0, 255, 136, 0.02)" },
                    { range: [25, 50], color: "rgba(255, 215, 0, 0.02)" },
                    { range: [50, 75], color: "rgba(255, 140, 0, 0.02)" },
                    { range: [75, 100], color: "rgba(255, 68, 68, 0.02)" }
                ]
            }
        }
    ];

    const layout = {
        width: undefined,
        height: undefined,
        margin: { t: 25, b: 15, l: 30, r: 30 },
        paper_bgcolor: "rgba(0,0,0,0)",
        font: { family: "Inter, sans-serif" }
    };

    const config = { responsive: true, displayModeBar: false };
    Plotly.newPlot(elementId, data, layout, config);
}

/**
 * Load dashboard data from API and render page indicators/charts.
 */
function initDashboard() {
    fetch("/api/dashboard-data")
        .then(response => {
            if (!response.ok) throw new Error("Dashboard API returned error status.");
            return response.json();
        })
        .then(data => {
            // 1. Update Badges & Timestamps
            const modeBadge = document.getElementById("modeBadge");
            if (modeBadge) {
                modeBadge.innerText = data.models_loaded ? "REAL ANALYTICS" : "DEMO MODE";
                modeBadge.style.borderColor = data.models_loaded ? "var(--color-success)" : "var(--accent-primary)";
                modeBadge.style.color = data.models_loaded ? "var(--color-success)" : "var(--accent-primary)";
                modeBadge.style.background = data.models_loaded ? "rgba(0, 255, 136, 0.08)" : "rgba(79, 140, 255, 0.08)";
            }

            // 2. Render Indicator Gauges
            drawGaugeChart("gaugeRiskScore", data.current.risk_score, "Risk Score");
            drawGaugeChart("gaugeSentiment", data.current.fear_greed, "Fear & Greed");
            drawGaugeChart("gaugeAttention", data.current.search_interest, "Trends Interest");

            // Fill text sub-labels for gauges
            document.getElementById("riskBandLabel").innerText = data.current.risk_band;
            document.getElementById("riskBandLabel").style.color = data.current.risk_color;
            document.getElementById("riskConfidence").innerText = `Confidence: ${(data.current.confidence * 100).toFixed(0)}%`;
            document.getElementById("sentimentLabel").innerText = `Index Value: ${data.current.fear_greed}`;
            document.getElementById("attentionLabel").innerText = `Trend Index: ${data.current.search_interest.toFixed(0)}`;

            // 3. Update Metric Cards
            document.getElementById("metricPrice").innerText = `$${data.current.btc_price.toLocaleString(undefined, { minimumFractionDigits: 2 })}`;
            
            const priceChangeEl = document.getElementById("metricPriceChange");
            const sign = data.current.price_change_24h >= 0 ? "+" : "";
            priceChangeEl.innerText = `${sign}${data.current.price_change_24h.toFixed(2)}% (24h)`;
            priceChangeEl.className = `metric-change ${data.current.price_change_24h >= 0 ? 'positive' : 'negative'}`;

            document.getElementById("metricVolatility").innerText = `${data.current.volatility_7d.toFixed(2)}%`;
            const volTrendEl = document.getElementById("metricVolTrend");
            volTrendEl.innerText = data.current.volatility_7d > 5.0 ? "High Volatility" : "Normal Volatility";
            volTrendEl.className = `metric-change ${data.current.volatility_7d > 5.0 ? 'negative' : 'positive'}`;

            document.getElementById("metricConfidence").innerText = `${(data.current.confidence * 100).toFixed(1)}%`;
            document.getElementById("metricAgreement").innerText = data.current.confidence >= 0.85 ? "High Model Agreement" : "Moderate Agreement";
            document.getElementById("metricAgreement").className = `metric-change ${data.current.confidence >= 0.85 ? 'positive' : 'neutral'}`;

            document.getElementById("metricAlerts").innerText = data.current.active_alerts;
            const alertStatusEl = document.getElementById("metricAlertStatus");
            alertStatusEl.innerText = data.current.active_alerts > 0 ? "Warning Alert Active" : "Risk Environment Safe";
            alertStatusEl.className = `metric-change ${data.current.active_alerts > 0 ? 'negative' : 'positive'}`;

            // 4. Render Main Double-Y Line Chart (Bitcoin Price & Risk Score)
            drawPriceRiskChart(data.history);

            // 5. Render Feature Importance Horizontal Bar Chart
            drawFeatureImportanceChart(data.feature_importance);

            // 6. Render Model Performance Metrics Grouped Bar Chart
            drawModelPerformanceChart(data.model_performance);

            // 7. Populate Recent Predictions Table
            populateRecentPredictions(data.recent_predictions);
        })
        .catch(err => {
            console.error("Error loading dashboard data:", err);
        });
}

/**
 * Render time series chart using Plotly.
 */
function drawPriceRiskChart(history) {
    const tracePrice = {
        x: history.dates,
        y: history.prices,
        name: "BTC Price ($)",
        type: "scatter",
        mode: "lines",
        line: { color: "#4f8cff", width: 2.5 },
        yaxis: "y1"
    };

    const traceRisk = {
        x: history.dates,
        y: history.risk_scores,
        name: "Risk Score (0-100)",
        type: "scatter",
        mode: "lines",
        fill: "tozeroy",
        fillcolor: "rgba(255, 140, 0, 0.06)",
        line: { color: "rgba(255, 140, 0, 0.65)", width: 1.5 },
        yaxis: "y2"
    };

    const layout = {
        ...PLOTLY_LAYOUT_BASE,
        margin: { t: 20, r: 60, l: 60, b: 40 },
        showlegend: true,
        legend: {
            orientation: "h",
            x: 0.5,
            xanchor: "center",
            y: 1.1,
            font: { color: '#8892b0', size: 11 }
        },
        yaxis: {
            title: "BTC Price ($)",
            titlefont: { color: "#4f8cff" },
            tickfont: { color: "#4f8cff" },
            gridcolor: 'rgba(79, 140, 255, 0.04)',
            zerolinecolor: 'rgba(79, 140, 255, 0.1)'
        },
        yaxis2: {
            title: "Risk Score (0-100)",
            titlefont: { color: "#ff8c00" },
            tickfont: { color: "#ff8c00" },
            overlaying: "y",
            side: "right",
            range: [0, 100],
            gridcolor: 'transparent'
        }
    };

    const config = { responsive: true, displayModeBar: false };
    Plotly.newPlot("chartPriceRisk", [tracePrice, traceRisk], layout, config);
}

/**
 * Render horizontal bar chart of Feature Importance.
 */
function drawFeatureImportanceChart(fi) {
    // Reverse values so highest importance renders on top
    const names = [...fi.names].reverse();
    const values = [...fi.values].reverse();

    const trace = {
        x: values,
        y: names,
        type: "bar",
        orientation: "h",
        marker: {
            color: values.map(v => v > 0.08 ? "#4f8cff" : "rgba(79, 140, 255, 0.6)"),
            line: { color: "rgba(79, 140, 255, 0.4)", width: 1 }
        }
    };

    const layout = {
        ...PLOTLY_LAYOUT_BASE,
        margin: { t: 10, r: 20, l: 110, b: 35 },
        xaxis: {
            ...PLOTLY_LAYOUT_BASE.xaxis,
            title: "Importance Magnitude",
            titlefont: { size: 10, color: '#5a6480' }
        },
        yaxis: {
            ...PLOTLY_LAYOUT_BASE.yaxis,
            tickfont: { size: 10, color: '#8892b0' }
        }
    };

    const config = { responsive: true, displayModeBar: false };
    Plotly.newPlot("chartFeatureImportance", [trace], layout, config);
}

/**
 * Render grouped bar chart comparing performance metrics across classifiers.
 */
function drawModelPerformanceChart(perf) {
    const models = Object.keys(perf);
    const metrics = ["accuracy", "precision", "recall", "f1_score", "roc_auc"];
    const metricLabels = ["Accuracy", "Precision", "Recall", "F1 Score", "ROC-AUC"];
    
    const colors = {
        "logistic_regression": "rgba(79, 140, 255, 0.8)",
        "random_forest": "rgba(124, 92, 255, 0.8)",
        "xgboost": "rgba(0, 255, 136, 0.8)"
    };
    
    const friendlyNames = {
        "logistic_regression": "Log. Regression",
        "random_forest": "Random Forest",
        "xgboost": "XGBoost"
    };

    const traces = models.map(m => {
        const yVals = metrics.map(met => perf[m][met] || perf[m][met === "f1_score" ? "f1" : met] || 0.0);
        return {
            x: metricLabels,
            y: yVals,
            name: friendlyNames[m] || m,
            type: "bar",
            marker: { color: colors[m] || '#8892b0' }
        };
    });

    const layout = {
        ...PLOTLY_LAYOUT_BASE,
        barmode: "group",
        margin: { t: 20, r: 15, l: 40, b: 40 },
        legend: {
            orientation: "h",
            x: 0.5,
            xanchor: "center",
            y: 1.15,
            font: { color: '#8892b0', size: 10 }
        },
        yaxis: {
            ...PLOTLY_LAYOUT_BASE.yaxis,
            range: [0.0, 1.05]
        }
    };

    const config = { responsive: true, displayModeBar: false };
    Plotly.newPlot("chartModelPerformance", traces, layout, config);
}

/**
 * Populate recent predictions table rows.
 */
function populateRecentPredictions(predictions) {
    const tbody = document.getElementById("recentPredictionsBody");
    if (!tbody) return;

    tbody.innerHTML = "";

    if (!predictions || predictions.length === 0) {
        tbody.innerHTML = `<tr><td colspan="5" class="table-loading">No predictions logged.</td></tr>`;
        return;
    }

    predictions.forEach(p => {
        const tr = document.createElement("tr");
        
        // Date
        const tdDate = document.createElement("td");
        tdDate.innerText = p.date;
        tr.appendChild(tdDate);

        // Risk Score
        const tdScore = document.createElement("td");
        tdScore.innerText = p.risk_score.toFixed(1);
        tdScore.style.fontWeight = "bold";
        tdScore.style.color = p.band_color;
        tr.appendChild(tdScore);

        // Risk Band Badge
        const tdIndex = document.createElement("td");
        const badge = document.createElement("span");
        badge.className = "risk-badge";
        badge.innerText = p.risk_band;
        badge.style.background = `${p.band_color}12`;
        badge.style.color = p.band_color;
        badge.style.border = `1px solid ${p.band_color}25`;
        tdIndex.appendChild(badge);
        tr.appendChild(tdIndex);

        // Price
        const tdPrice = document.createElement("td");
        tdPrice.innerText = `$${p.price.toLocaleString(undefined, { minimumFractionDigits: 2 })}`;
        tr.appendChild(tdPrice);

        // Confidence
        const tdConf = document.createElement("td");
        tdConf.innerText = `${(p.confidence * 100).toFixed(0)}%`;
        tr.appendChild(tdConf);

        tbody.appendChild(tr);
    });
}

/**
 * Handle prediction form submit (Prediction Page).
 */
function submitPrediction() {
    const btn = document.getElementById("btnPredict");
    if (btn) {
        btn.disabled = true;
        btn.innerHTML = `<span class="btn-icon">⏳</span> Predicting…`;
    }

    // Collect features from input fields
    const features = {};
    const inputs = document.querySelectorAll(".feature-input");
    inputs.forEach(input => {
        features[input.name] = parseFloat(input.value) || 0.0;
    });

    fetch("/api/predict", {
        method: "POST",
        headers: {
            "Content-Type": "application/json"
        },
        body: JSON.stringify({ features: features })
    })
        .then(response => {
            if (!response.ok) throw new Error("API call returned error status.");
            return response.json();
        })
        .then(data => {
            // Restore button
            if (btn) {
                btn.disabled = false;
                btn.innerHTML = `<span class="btn-icon">⚡</span> Generate Prediction`;
            }

            // Reveal cards
            document.getElementById("predictionResultCard").style.display = "block";
            document.getElementById("shapCard").style.display = "block";
            document.getElementById("agreementCard").style.display = "block";

            // Update Prediction Metadata
            document.getElementById("predRiskScore").innerText = data.risk_score.toFixed(1);
            document.getElementById("predRiskBand").innerText = data.risk_band;
            document.getElementById("predConfidence").innerText = `${(data.confidence * 100).toFixed(1)}%`;

            // Style Banner
            const banner = document.getElementById("riskBanner");
            const label = document.getElementById("riskBannerLabel");
            banner.style.background = `${data.band_color}18`;
            banner.style.border = `1px solid ${data.band_color}35`;
            label.style.color = data.band_color;
            label.innerText = `${data.risk_band} Environment`;

            // Draw Gauge
            drawGaugeChart("predictionGauge", data.risk_score, "Predicted Risk");

            // Draw SHAP Horizontal Bar Chart
            drawSHAPChart(data.shap_explanation);

            // Populate Model Agreement
            populateModelAgreement(data.model_predictions);

            // Scroll results column into view on mobile
            document.getElementById("predictionResultCard").scrollIntoView({ behavior: 'smooth' });
        })
        .catch(err => {
            console.error("Prediction API failed:", err);
            if (btn) {
                btn.disabled = false;
                btn.innerHTML = `<span class="btn-icon">⚡</span> Generate Prediction`;
            }
            alert("Model prediction failed. Check logs.");
        });
}

// Bind to window to allow HTML onClick handler to resolve
window.submitPrediction = submitPrediction;

/**
 * Draw SHAP local explanations horizontal chart.
 */
function drawSHAPChart(shap) {
    // Reverse elements for descending importance top-to-bottom
    const names = [...shap.features].reverse();
    const values = [...shap.values].reverse();

    const trace = {
        x: values,
        y: names,
        type: "bar",
        orientation: "h",
        marker: {
            color: values.map(v => v >= 0 ? "rgba(255, 68, 68, 0.75)" : "rgba(0, 255, 136, 0.75)"), // Red positive, Green negative drivers
            line: { 
                color: values.map(v => v >= 0 ? "rgba(255, 68, 68, 0.5)" : "rgba(0, 255, 136, 0.5)"), 
                width: 1 
            }
        }
    };

    const layout = {
        ...PLOTLY_LAYOUT_BASE,
        margin: { t: 10, r: 20, l: 110, b: 35 },
        xaxis: {
            ...PLOTLY_LAYOUT_BASE.xaxis,
            title: "SHAP Value (Contribution)",
            titlefont: { size: 10, color: '#5a6480' }
        },
        yaxis: {
            ...PLOTLY_LAYOUT_BASE.yaxis,
            tickfont: { size: 9, color: '#8892b0' }
        }
    };

    const config = { responsive: true, displayModeBar: false };
    Plotly.newPlot("chartSHAP", [trace], layout, config);
}

/**
 * Populates model agreement details.
 */
function populateModelAgreement(preds) {
    const grid = document.getElementById("modelAgreementGrid");
    if (!grid) return;

    grid.innerHTML = "";

    const friendlyNames = {
        "logistic_regression": "Logistic Regression",
        "random_forest": "Random Forest Classifier",
        "xgboost": "XGBoost Classifier"
    };

    Object.keys(preds).forEach(name => {
        const item = preds[name];
        const row = document.createElement("div");
        row.className = "model-agreement-row";

        const labelName = document.createElement("span");
        labelName.className = "model-name";
        labelName.innerText = friendlyNames[name] || name;
        row.appendChild(labelName);

        const badgeWrap = document.createElement("div");
        badgeWrap.style.display = "flex";
        badgeWrap.style.alignItems = "center";
        badgeWrap.style.gap = "12px";

        // Probability
        const probLabel = document.createElement("span");
        probLabel.className = "model-prob";
        probLabel.innerText = `p = ${(item.probability * 100).toFixed(0)}%`;
        badgeWrap.appendChild(probLabel);

        // Classification badge
        const badge = document.createElement("span");
        badge.className = "model-pred-label";
        badge.innerText = item.label;
        
        const color = item.prediction === 1 ? "#ff4444" : "#00ff88";
        badge.style.color = color;
        badge.style.background = `${color}12`;
        badge.style.border = `1px solid ${color}25`;

        badgeWrap.appendChild(badge);
        row.appendChild(badgeWrap);
        grid.appendChild(row);
    });
}
