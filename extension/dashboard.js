/**
 * Ethical Eye - Analytics Dashboard Logic
 */

document.addEventListener("DOMContentLoaded", () => {
  const kpiScans = document.getElementById("kpi-total-scans");
  const kpiWebsites = document.getElementById("kpi-websites");
  const kpiFindings = document.getElementById("kpi-findings");
  const kpiAvgRisk = document.getElementById("kpi-avg-risk");
  const historyTbody = document.getElementById("history-tbody");
  const filterSearch = document.getElementById("filter-search");
  const filterRisk = document.getElementById("filter-risk");
  const btnExport = document.getElementById("btn-export-json");
  const btnClear = document.getElementById("btn-clear-history");
  const modal = document.getElementById("findings-modal");
  const modalClose = document.getElementById("modal-close");
  const modalTitle = document.getElementById("modal-scan-title");
  const modalContent = document.getElementById("modal-findings-content");
  const sidebarStatus = document.getElementById("sidebar-status");
  const backendStatusText = document.getElementById("backend-status-text");

  let allScans = [];
  let categoryChartInstance = null;
  let riskChartInstance = null;

  // 1. Fetch Stats and History
  function loadDashboardData() {
    chrome.runtime.sendMessage({ type: "CHECK_BACKEND" }, (healthRes) => {
      const isOnline = healthRes && healthRes.success;
      if (!isOnline) {
        sidebarStatus.querySelector(".status-dot").classList.add("offline");
        backendStatusText.textContent = "Backend Offline (Local Cache)";
      }

      // Fetch Stats
      chrome.runtime.sendMessage({ type: "GET_STATS" }, (statsRes) => {
        if (statsRes && statsRes.success && statsRes.data) {
          renderStats(statsRes.data);
        } else {
          // Fallback from storage
          loadFallbackData();
        }
      });

      // Fetch History
      chrome.runtime.sendMessage({ type: "GET_HISTORY" }, (histRes) => {
        if (histRes && histRes.success && histRes.data) {
          allScans = histRes.data || [];
          renderHistoryTable(allScans);
        } else {
          loadFallbackHistory();
        }
      });
    });
  }

  function loadFallbackData() {
    chrome.storage.local.get(null, (items) => {
      let scans = [];
      for (const k in items) {
        if (k.startsWith("scan_") && items[k]) {
          scans.push(items[k]);
        }
      }
      const totalFindings = scans.reduce((acc, s) => acc + (s.findings_count || 0), 0);
      const avgRisk = scans.length > 0 ? (scans.reduce((acc, s) => acc + (s.risk_score || 0), 0) / scans.length).toFixed(1) : "0.0";
      
      const catDist = {};
      const riskDist = { low: 0, medium: 0, high: 0 };
      scans.forEach(s => {
        const lvl = s.risk_level || "low";
        riskDist[lvl] = (riskDist[lvl] || 0) + 1;
        (s.findings || []).forEach(f => {
          catDist[f.pattern_category] = (catDist[f.pattern_category] || 0) + 1;
        });
      });

      renderStats({
        total_scans: scans.length,
        websites_analyzed: new Set(scans.map(s => s.website_origin)).size,
        total_findings: totalFindings,
        average_risk_score: parseFloat(avgRisk),
        category_distribution: catDist,
        risk_distribution: riskDist
      });
    });
  }

  function loadFallbackHistory() {
    chrome.storage.local.get(null, (items) => {
      let scans = [];
      for (const k in items) {
        if (k.startsWith("scan_") && items[k]) {
          scans.push(items[k]);
        }
      }
      allScans = scans;
      renderHistoryTable(allScans);
    });
  }

  // 2. Render KPIs & Charts
  function renderStats(stats) {
    kpiScans.textContent = String(stats.total_scans || 0);
    kpiWebsites.textContent = String(stats.websites_analyzed || 0);
    kpiFindings.textContent = String(stats.total_findings || 0);
    kpiAvgRisk.textContent = String(stats.average_risk_score || 0.0);

    renderCategoryChart(stats.category_distribution || {});
    renderRiskChart(stats.risk_distribution || {});
  }

  function renderCategoryChart(catDist) {
    const ctx = document.getElementById("categoryChart");
    if (!ctx || typeof Chart === "undefined") return;

    const labels = Object.keys(catDist).map(l => l.replace(/_/g, " ").toUpperCase());
    const data = Object.values(catDist);

    if (categoryChartInstance) categoryChartInstance.destroy();

    const chartColors = [
      "#ef4444", "#f59e0b", "#38bdf8", "#10b981", "#8b5cf6",
      "#ec4899", "#6366f1", "#14b8a6", "#f97316", "#a855f7"
    ];

    categoryChartInstance = new Chart(ctx, {
      type: "doughnut",
      data: {
        labels: labels.length > 0 ? labels : ["No Data"],
        datasets: [{
          data: data.length > 0 ? data : [1],
          backgroundColor: data.length > 0 ? chartColors.slice(0, data.length) : ["#334155"],
          borderWidth: 2,
          borderColor: "#0f172a"
        }]
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: {
            position: "right",
            labels: { color: "#94a3b8", font: { size: 11 } }
          }
        }
      }
    });
  }

  function renderRiskChart(riskDist) {
    const ctx = document.getElementById("riskChart");
    if (!ctx || typeof Chart === "undefined") return;

    if (riskChartInstance) riskChartInstance.destroy();

    riskChartInstance = new Chart(ctx, {
      type: "bar",
      data: {
        labels: ["Low Risk (0-25)", "Moderate Risk (26-65)", "High Risk (66-100)"],
        datasets: [{
          label: "Pages",
          data: [riskDist.low || 0, riskDist.medium || 0, riskDist.high || 0],
          backgroundColor: ["#10b981", "#f59e0b", "#ef4444"],
          borderRadius: 6
        }]
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        scales: {
          x: { ticks: { color: "#94a3b8" }, grid: { display: false } },
          y: { ticks: { color: "#94a3b8", stepSize: 1 }, grid: { color: "#1e293b" } }
        },
        plugins: {
          legend: { display: false }
        }
      }
    });
  }

  // 3. Render Scan History Table
  function renderHistoryTable(scans) {
    const query = filterSearch.value.trim().toLowerCase();
    const riskFilter = filterRisk.value;

    const filtered = scans.filter(s => {
      const originMatch = (s.website_origin || "").toLowerCase().includes(query);
      const riskMatch = riskFilter === "all" || (s.risk_level || "").toLowerCase() === riskFilter;
      return originMatch && riskMatch;
    });

    historyTbody.innerHTML = "";

    if (filtered.length === 0) {
      historyTbody.innerHTML = `
        <tr>
          <td colspan="6" class="text-center empty-cell">No matching scan history records.</td>
        </tr>
      `;
      return;
    }

    filtered.forEach((scan, index) => {
      const tr = document.createElement("tr");
      const dateStr = scan.timestamp ? new Date(scan.timestamp).toLocaleString() : "Just now";
      const lvl = scan.risk_level || "low";
      const badgeClass = `badge-${lvl}`;

      tr.innerHTML = `
        <td><strong>${scan.website_origin}</strong></td>
        <td>${dateStr}</td>
        <td><strong>${Math.round(scan.risk_score || 0)}</strong> / 100</td>
        <td><span class="badge ${badgeClass}">${lvl}</span></td>
        <td>${scan.findings_count || (scan.findings ? scan.findings.length : 0)}</td>
        <td><button class="btn btn-outline btn-sm btn-inspect" data-idx="${index}">Inspect</button></td>
      `;
      historyTbody.appendChild(tr);
    });

    // Attach inspect listeners
    document.querySelectorAll(".btn-inspect").forEach(btn => {
      btn.addEventListener("click", (e) => {
        const idx = parseInt(e.target.getAttribute("data-idx"));
        showFindingsModal(filtered[idx]);
      });
    });
  }

  // 4. Modal Inspection
  function showFindingsModal(scan) {
    modalTitle.textContent = `Findings for ${scan.website_origin}`;
    modalContent.innerHTML = "";

    const findings = scan.findings || [];
    if (findings.length === 0) {
      modalContent.innerHTML = "<p class='text-muted'>No dark patterns identified in this scan.</p>";
    } else {
      findings.forEach(f => {
        const card = document.createElement("div");
        card.className = "modal-finding-card";
        const evidenceStr = Array.isArray(f.evidence) 
          ? f.evidence.map(e => `<li><strong>${e.type}</strong>: ${e.value} <em>(${e.source})</em></li>`).join("")
          : `<li>${f.evidence}</li>`;

        card.innerHTML = `
          <div class="modal-finding-header">
            <h4>${f.title || f.pattern_category}</h4>
            <span class="badge badge-${f.severity || 'medium'}">${f.severity || 'med'}</span>
          </div>
          <p>${f.description || ''}</p>
          <div class="ee-evidence-box"><ul>${evidenceStr}</ul></div>
          <p><strong>Recommendation:</strong> ${f.suggested_action || 'Review before clicking.'}</p>
          <div style="display:flex; justify-content:space-between; align-items:center; margin-top:6px;">
            <span class="text-muted">Confidence: ${Math.round((f.confidence || 0.8) * 100)}% • Selector: <code>${f.element_selector || 'N/A'}</code></span>
            <button class="btn btn-outline btn-sm btn-mark-fp" data-id="${f.finding_id}">Mark False Positive</button>
          </div>
        `;
        modalContent.appendChild(card);
      });

      modalContent.querySelectorAll(".btn-mark-fp").forEach(b => {
        b.addEventListener("click", (e) => {
          const fid = e.target.getAttribute("data-id");
          chrome.runtime.sendMessage({
            type: "SUBMIT_FEEDBACK",
            payload: { finding_id: fid, feedback_status: "false_positive" }
          });
          e.target.textContent = "Marked False Positive";
          e.target.disabled = true;
        });
      });
    }

    modal.style.display = "flex";
  }

  modalClose.addEventListener("click", () => {
    modal.style.display = "none";
  });

  modal.addEventListener("click", (e) => {
    if (e.target === modal) modal.style.display = "none";
  });

  // 5. Filter Listeners
  filterSearch.addEventListener("input", () => renderHistoryTable(allScans));
  filterRisk.addEventListener("change", () => renderHistoryTable(allScans));

  // 6. Action Buttons
  const btnExportReport = document.getElementById("btn-export-report");
  if (btnExportReport) {
    btnExportReport.addEventListener("click", () => {
      exportPrintableReport(allScans);
    });
  }

  function exportPrintableReport(scans) {
    const now = new Date().toLocaleString();
    const rowsHtml = scans.map((s, idx) => {
      const dateStr = s.timestamp ? new Date(s.timestamp).toLocaleString() : "N/A";
      const lvl = (s.risk_level || "low").toUpperCase();
      const findingsList = Array.isArray(s.findings)
        ? s.findings.map(f => `<li><strong>${f.pattern_category || 'Pattern'}</strong>: ${f.title || ''}</li>`).join("")
        : "None";

      return `
        <tr>
          <td>${idx + 1}</td>
          <td><strong>${s.website_origin || s.origin || 'Web Page'}</strong></td>
          <td>${dateStr}</td>
          <td><strong>${Math.round(s.risk_score || 0)}</strong> / 100</td>
          <td><span class="badge badge-${(s.risk_level || 'low').toLowerCase()}">${lvl}</span></td>
          <td>${s.findings_count || (s.findings ? s.findings.length : 0)}</td>
          <td><ul style="padding-left:15px;margin:0;">${findingsList}</ul></td>
        </tr>
      `;
    }).join("");

    const htmlContent = `<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <title>Ethical Eye — Deceptive Pattern Audit Report</title>
  <style>
    body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Arial, sans-serif; margin: 40px; color: #1e293b; background: #ffffff; line-height: 1.5; }
    .header { border-bottom: 2px solid #0284c7; padding-bottom: 15px; margin-bottom: 25px; display: flex; justify-content: space-between; align-items: flex-end; }
    .brand { font-size: 22px; font-weight: 800; color: #0284c7; }
    .meta { font-size: 12px; color: #64748b; text-align: right; }
    table { width: 100%; border-collapse: collapse; margin-top: 20px; font-size: 13px; }
    th, td { border: 1px solid #cbd5e1; padding: 9px 12px; text-align: left; vertical-align: top; }
    th { background: #f8fafc; font-weight: 700; color: #334155; }
    .badge { padding: 3px 8px; border-radius: 4px; font-weight: 700; font-size: 11px; }
    .badge-high { background: #fee2e2; color: #dc2626; }
    .badge-medium { background: #fef3c7; color: #d97706; }
    .badge-low { background: #dcfce7; color: #16a34a; }
    .print-btn { background: #0284c7; color: #ffffff; border: none; padding: 10px 18px; border-radius: 6px; font-weight: 600; cursor: pointer; margin-bottom: 20px; }
    @media print { .print-btn { display: none; } }
  </style>
</head>
<body>
  <button class="print-btn" onclick="window.print()">🖨️ Print / Save as PDF</button>
  <div class="header">
    <div>
      <div class="brand">Ethical Eye: AI Deceptive Pattern Audit Report</div>
      <div style="font-size: 13px; color: #475569; margin-top: 4px;">Audited Interface Patterns & Behavioral Manipulation Analysis</div>
    </div>
    <div class="meta">
      <div>Generated: ${now}</div>
      <div>Local Zero-Telemetry Verification</div>
    </div>
  </div>
  <h3>Audit History Records (${scans.length} Scans)</h3>
  <table>
    <thead>
      <tr>
        <th>#</th>
        <th>Website Origin</th>
        <th>Timestamp</th>
        <th>Risk Score</th>
        <th>Level</th>
        <th>Findings</th>
        <th>Identified Deceptive Patterns</th>
      </tr>
    </thead>
    <tbody>
      ${rowsHtml || '<tr><td colspan="7">No scans recorded yet.</td></tr>'}
    </tbody>
  </table>
</body>
</html>`;

    const blob = new Blob([htmlContent], { type: "text/html;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `ethical_eye_audit_report_${Date.now()}.html`;
    a.click();
    URL.revokeObjectURL(url);
  }

  btnExport.addEventListener("click", () => {
    const blob = new Blob([JSON.stringify(allScans, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `ethical_eye_audit_${Date.now()}.json`;
    a.click();
    URL.revokeObjectURL(url);
  });

  btnClear.addEventListener("click", () => {
    if (confirm("Clear all recorded scan history and statistics?")) {
      chrome.runtime.sendMessage({ type: "CLEAR_HISTORY" }, () => {
        allScans = [];
        loadDashboardData();
      });
    }
  });

  // Initial load
  loadDashboardData();
});
