console.log('LIMEN app loaded');

document.addEventListener('DOMContentLoaded', () => {
  const form = document.getElementById('federatedForm');
  const resultDiv = document.getElementById('result');
  if (!form) return;
  form.addEventListener('submit', async (e) => {
    e.preventDefault();
    resultDiv.innerHTML = '<p class="text-muted">Running federated round…</p>';
    const data = {
      num_clients: parseInt(form.num_clients.value),
      epochs: parseInt(form.epochs.value),
      batch_size: parseInt(form.batch_size.value),
      lr: parseFloat(form.lr.value),
      aggregation_method: form.aggregation_method.value,
    };
    try {
      const resp = await fetch('/federated-round', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(data),
      });
      const json = await resp.json();
      if (json.error) {
        resultDiv.innerHTML = `<div class="alert alert-danger">Error: ${json.error}</div>`;
      } else {
        const clientRows = json.client_metrics
          .map(m => `<li>Client ${m.client}: loss=${m.loss?.toFixed(4) ?? '—'}, acc=${(m.accuracy*100)?.toFixed(2) ?? '—'}%</li>`)
          .join('');
        resultDiv.innerHTML = `
          <h5>Aggregation: ${json.aggregation}</h5>
          <ul>${clientRows}</ul>
          <p>Global loss: ${json.global_metrics.loss.toFixed(4)}</p>
          <p>Global accuracy: ${(json.global_metrics.accuracy*100).toFixed(2)}%</p>
        `;
      }
    } catch (err) {
      resultDiv.innerHTML = `<div class="alert alert-danger">Fetch failed: ${err}</div>`;
    }
  });
});
