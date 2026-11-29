console.log('LIMEN Application Platform Initialized');

document.addEventListener('DOMContentLoaded', () => {
  // Tab 1: Federated Training
  const form = document.getElementById('federatedForm');
  const resultDiv = document.getElementById('result');
  const resetBtn = document.getElementById('resetBtn');

  if (resetBtn) {
    resetBtn.addEventListener('click', async () => {
      try {
        const resp = await fetch('/session/reset', { method: 'POST' });
        const json = await resp.json();
        resultDiv.innerHTML = json.error
          ? `<div class="alert alert-danger"><i class="fa-solid fa-triangle-exclamation me-1"></i>Error: ${json.error}</div>`
          : '<div class="alert alert-info"><i class="fa-solid fa-info-circle me-1"></i>Session reset. Next round will initialize a fresh global model.</div>';
      } catch (err) {
        resultDiv.innerHTML = `<div class="alert alert-danger">Reset failed: ${err}</div>`;
      }
    });
  }

  if (form) {
    form.addEventListener('submit', async (e) => {
      e.preventDefault();
      resultDiv.innerHTML = '<div class="alert alert-primary"><i class="fa-solid fa-spinner fa-spin me-2"></i>Executing federated round(s)... Dispatching edge model training.</div>';

      const data = {
        num_clients: parseInt(form.num_clients.value),
        clients_per_round: parseInt(form.clients_per_round.value),
        client_selection: form.client_selection.value,
        epochs: parseInt(form.epochs.value),
        rounds: parseInt(form.rounds.value),
        batch_size: 256,
        lr: 0.001,
        alpha: parseFloat(form.alpha.value),
        target: form.target.value,
        model_type: form.model_type.value,
        aggregation_method: form.aggregation_method.value,
        enable_dp: form.enable_dp.checked,
        enable_secagg: form.enable_secagg.checked,
      };

      try {
        const resp = await fetch('/federated-round', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(data),
        });
        const json = await resp.json();
        if (json.error) {
          resultDiv.innerHTML = `<div class="alert alert-danger"><i class="fa-solid fa-triangle-exclamation me-2"></i>Error: ${json.error}</div>`;
          return;
        }

        const clientRows = (json.client_metrics || [])
          .map(m => `<span class="badge bg-light text-dark border me-2 mb-1">Client ${m.client}: Loss ${m.loss?.toFixed(3) ?? '—'}, Acc ${(m.accuracy*100)?.toFixed(1) ?? '—'}% (n=${m.n_samples})</span>`)
          .join('');

        const limenBadge = json.limen
          ? `<div class="alert alert-light border mt-2"><i class="fa-solid fa-certificate text-primary me-1"></i><strong>LIMEN Certificate:</strong> Damage slack: ${json.limen.slacks?.map(s => s.toExponential(2)).join(', ') || 'OK'} | Solver: <span class="badge bg-success">${json.limen.solver_success ? 'Optimal' : 'Fallback'}</span></div>`
          : '';

        resultDiv.innerHTML = `
          <div class="card card-custom p-3 border-start border-4 border-primary">
            <div class="d-flex justify-content-between align-items-center mb-2">
              <h5 class="mb-0 text-primary">Round ${json.round} Completed (${json.aggregation.toUpperCase()})</h5>
              <span class="badge bg-secondary font-monospace">Session: ${json.session_id}</span>
            </div>
            <div class="row g-2 my-2">
              <div class="col-md-4">
                <div class="p-2 border rounded bg-white text-center">
                  <small class="text-muted">Global Accuracy</small>
                  <h4 class="text-success mb-0">${(json.global_metrics.accuracy * 100).toFixed(2)}%</h4>
                </div>
              </div>
              <div class="col-md-4">
                <div class="p-2 border rounded bg-white text-center">
                  <small class="text-muted">Global Loss</small>
                  <h4 class="text-dark mb-0">${json.global_metrics.loss.toFixed(4)}</h4>
                </div>
              </div>
              <div class="col-md-4">
                <div class="p-2 border rounded bg-white text-center">
                  <small class="text-muted">Global Macro-F1</small>
                  <h4 class="text-info mb-0">${json.global_metrics.macro_f1.toFixed(4)}</h4>
                </div>
              </div>
            </div>
            <div class="mt-2">
              <strong class="small text-muted d-block mb-1">Participating Edge Clients:</strong>
              <div>${clientRows}</div>
            </div>
            ${limenBadge}
            <div class="text-muted small mt-2"><i class="fa-solid fa-file-shield me-1"></i>Persisted session ledger: results/${json.result_file}</div>
          </div>
        `;

        // Auto refresh ledger tab if visible
        loadLedger();
      } catch (err) {
        resultDiv.innerHTML = `<div class="alert alert-danger">Fetch failed: ${err}</div>`;
      }
    });
  }

  // Tab 2: Live IoT Flow Inspector
  const inspectBtn = document.getElementById('inspectSampleBtn');
  const liveInspectResult = document.getElementById('liveInspectResult');

  if (inspectBtn) {
    inspectBtn.addEventListener('click', async () => {
      liveInspectResult.innerHTML = '<div class="text-muted"><i class="fa-solid fa-spinner fa-spin me-2"></i>Capturing live flow packet and running edge inference...</div>';
      try {
        const resp = await fetch('/predict', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ use_random_test_sample: true }),
        });
        const res = await resp.json();
        if (res.error) {
          liveInspectResult.innerHTML = `<div class="alert alert-danger">${res.error}</div>`;
          return;
        }

        const isAnomaly = res.is_anomaly;
        const statusBadge = isAnomaly
          ? '<span class="badge bg-danger fs-6"><i class="fa-solid fa-skull-crossbones me-1"></i> INTRUSION DETECTED</span>'
          : '<span class="badge bg-success fs-6"><i class="fa-solid fa-shield-check me-1"></i> BENIGN / NORMAL</span>';

        const probList = Object.entries(res.class_probabilities)
          .map(([cls, prob]) => `<div class="d-flex justify-content-between small py-1 border-bottom"><span>${cls}</span><strong>${(prob * 100).toFixed(1)}%</strong></div>`)
          .join('');

        liveInspectResult.innerHTML = `
          <div class="card p-3 border-0 bg-white shadow-sm">
            <div class="d-flex justify-content-between align-items-center mb-3">
              <div>${statusBadge}</div>
              <div><span class="badge bg-dark font-monospace">${res.latency_ms} ms Latency</span> <span class="badge bg-info">${res.model_type.toUpperCase()}</span></div>
            </div>
            <div class="row">
              <div class="col-md-6">
                <p class="mb-1"><strong>Predicted Classification:</strong> <span class="text-primary">${res.predicted_class}</span> (Confidence: ${(res.confidence * 100).toFixed(1)}%)</p>
                ${res.true_label ? `<p class="mb-2 text-muted small"><strong>Ground Truth (Dataset):</strong> ${res.true_label}</p>` : ''}
                <strong class="small text-muted">Raw Normalized Flow Features (Sample):</strong>
                <pre class="bg-light p-2 rounded small mt-1 font-monospace">[${res.features_used.map(f => f.toFixed(3)).join(', ')}, ...]</pre>
              </div>
              <div class="col-md-6 border-start">
                <strong class="small text-muted mb-2 d-block">Prediction Probability Distribution:</strong>
                ${probList}
              </div>
            </div>
          </div>
        `;
      } catch (err) {
        liveInspectResult.innerHTML = `<div class="alert alert-danger">Inference error: ${err}</div>`;
      }
    });
  }

  // Tab 3: Causal Explainability Studio
  const runExplainBtn = document.getElementById('runExplainBtn');
  const explainResult = document.getElementById('explainResult');

  if (runExplainBtn) {
    runExplainBtn.addEventListener('click', async () => {
      explainResult.innerHTML = '<div class="text-muted"><i class="fa-solid fa-spinner fa-spin me-2"></i>Computing causal feature attribution and counterfactual gradients...</div>';
      try {
        const resp = await fetch('/explain');
        const res = await resp.json();
        if (res.error) {
          explainResult.innerHTML = `<div class="alert alert-warning"><i class="fa-solid fa-circle-exclamation me-1"></i>${res.error}</div>`;
          return;
        }

        const topFeatureBadges = (res.top_features || [])
          .map((f, i) => `<div class="d-flex justify-content-between p-2 border-bottom"><span><strong>#${i+1}</strong> ${f}</span><span class="badge bg-primary">${(res.global_feature_importance[f] * 100).toFixed(2)}% attribution</span></div>`)
          .join('');

        explainResult.innerHTML = `
          <div class="card p-3 border-0 bg-white shadow-sm">
            <h6 class="text-primary mb-3"><i class="fa-solid fa-chart-simple me-2"></i>Global Causal Feature Drivers (Counterfactual Sensitivity)</h6>
            <div class="row">
              <div class="col-md-6">
                ${topFeatureBadges}
              </div>
              <div class="col-md-6 border-start">
                <h6 class="text-muted small">Causal Impact Insight:</h6>
                <p class="small text-muted">These network flow attributes exert the highest direct counterfactual control on the global model's classification boundary. Modifying these flow properties produces maximal variance in attack detection confidence.</p>
              </div>
            </div>
          </div>
        `;
      } catch (err) {
        explainResult.innerHTML = `<div class="alert alert-danger">Explainability failed: ${err}</div>`;
      }
    });
  }

  // Tab 4: Blockchain Ledger Explorer
  const refreshLedgerBtn = document.getElementById('refreshLedgerBtn');
  const ledgerContainer = document.getElementById('ledgerContainer');

  async function loadLedger() {
    if (!ledgerContainer) return;
    try {
      const resp = await fetch('/ledger');
      const res = await resp.json();
      if (res.error) {
        ledgerContainer.innerHTML = `<div class="alert alert-danger">${res.error}</div>`;
        return;
      }

      const statusBadge = res.integrity_verified
        ? '<span class="badge bg-success"><i class="fa-solid fa-check-double me-1"></i> CHAIN INTEGRITY VERIFIED (NO TAMPERING)</span>'
        : '<span class="badge bg-danger"><i class="fa-solid fa-triangle-exclamation me-1"></i> CORRUPTED CHAIN</span>';

      const blocksHtml = (res.blocks || [])
        .map(b => `
          <div class="chain-block">
            <div class="d-flex justify-content-between align-items-center mb-1">
              <h6 class="mb-0 text-primary">Block #${b.index}: Round ${b.round_number} (${b.aggregation_method.toUpperCase()})</h6>
              <span class="badge bg-light text-dark border font-monospace small">Hash: ${b.block_hash ? b.block_hash.substring(0, 16) : '—'}...</span>
            </div>
            <div class="small text-muted mb-2 font-monospace">Prev Hash: ${b.previous_hash ? b.previous_hash.substring(0, 24) : '0000'}...</div>
            <div class="row g-2 small">
              <div class="col-md-6"><strong>Client Merkle Root:</strong> <span class="font-monospace">${b.client_merkle_root.substring(0, 20)}...</span></div>
              <div class="col-md-6"><strong>Global State Hash:</strong> <span class="font-monospace">${b.global_model_hash.substring(0, 20)}...</span></div>
            </div>
            ${b.global_metrics && b.global_metrics.accuracy ? `<div class="small mt-1 text-success">Verified Accuracy: ${(b.global_metrics.accuracy*100).toFixed(2)}% | Loss: ${b.global_metrics.loss.toFixed(4)}</div>` : ''}
          </div>
        `)
        .join('');

      ledgerContainer.innerHTML = `
        <div class="mb-3">${statusBadge} <span class="text-muted small ms-2">${res.chain_length} blocks sealed</span></div>
        <div class="chain-list">${blocksHtml}</div>
      `;
    } catch (err) {
      ledgerContainer.innerHTML = `<div class="alert alert-danger">Ledger load error: ${err}</div>`;
    }
  }

  if (refreshLedgerBtn) {
    refreshLedgerBtn.addEventListener('click', loadLedger);
  }

  // Load ledger on initial view
  loadLedger();
});
