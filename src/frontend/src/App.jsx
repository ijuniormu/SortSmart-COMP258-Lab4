import React, { useEffect, useState } from 'react';

const LABELS = ['cardboard', 'glass', 'metal', 'paper', 'plastic', 'trash'];
const DEMO = import.meta.env.VITE_DEMO_MODE !== 'false';
const BASE = import.meta.env.VITE_API_BASE_URL || 'http://127.0.0.1:8000';
const MAX_BYTES = 5 * 1024 * 1024;
const MEMBERS = ['Michael Del Rosario', 'Sadaf Darwish', 'Akinola Adebayo', 'Irhagi Junior Muderhwa', 'Amirreza Naseri Dalfard'];

function parsePrediction(payload) {
  const label = String(payload?.class ?? payload?.label ?? '').toLowerCase();
  if (!LABELS.includes(label)) throw new Error('The server returned an unknown material class.');
  const raw = payload?.probabilities;
  let probabilities;
  if (Array.isArray(raw) && raw.length === LABELS.length) {
    probabilities = Object.fromEntries(LABELS.map((name, i) => [name, Number(raw[i])]));
  } else if (raw && typeof raw === 'object') {
    probabilities = Object.fromEntries(LABELS.map(name => [name, Number(raw[name])]));
  } else {
    throw new Error('The server did not return six class probabilities.');
  }
  if (Object.values(probabilities).some(v => !Number.isFinite(v) || v < 0 || v > 1)) {
    throw new Error('The server returned invalid probabilities.');
  }
  const confidence = Number(payload?.confidence ?? probabilities[label]);
  if (!Number.isFinite(confidence) || confidence < 0 || confidence > 1) {
    throw new Error('The server returned invalid confidence.');
  }
  return { label, confidence, probabilities };
}

export default function App() {
  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState('');
  const [result, setResult] = useState(null);
  const [guidance, setGuidance] = useState('');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const [guidanceError, setGuidanceError] = useState('');

  useEffect(() => {
    if (!file) { setPreview(''); return; }
    const url = URL.createObjectURL(file);
    setPreview(url);
    return () => URL.revokeObjectURL(url);
  }, [file]);

  function chooseFile(event) {
    const selected = event.target.files?.[0] ?? null;
    setFile(null); setResult(null); setGuidance(''); setError(''); setGuidanceError('');
    if (!selected) return;
    if (!['image/jpeg', 'image/png'].includes(selected.type)) {
      setError('Please choose a JPG or PNG image.'); event.target.value = ''; return;
    }
    if (selected.size > MAX_BYTES) {
      setError('Image must be 5 MB or smaller.'); event.target.value = ''; return;
    }
    setFile(selected);
  }

  async function classify() {
    if (!file || busy) return;
    setBusy(true); setError(''); setGuidanceError(''); setResult(null); setGuidance('');
    try {
      let data;
      if (DEMO) {
        await new Promise(resolve => setTimeout(resolve, 500));
        data = { class: 'plastic', confidence: 0.82, probabilities: { cardboard: 0.03, glass: 0.02, metal: 0.02, paper: 0.04, plastic: 0.82, trash: 0.07 } };
      } else {
        const form = new FormData(); form.append('file', file);
        const response = await fetch(`${BASE}/predict`, { method: 'POST', body: form });
        if (!response.ok) throw new Error(`Prediction service error (${response.status}).`);
        data = await response.json();
      }
      const prediction = parsePrediction(data);
      setResult(prediction);
      if (DEMO) {
        setGuidance('Demo guidance only: Check whether the item is clean and accepted locally. Empty and rinse containers when appropriate. Check your local municipal guidance.');
      } else {
        try {
          const response = await fetch(`${BASE}/explain`, {
            method: 'POST', headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ class: prediction.label, confidence: prediction.confidence })
          });
          if (!response.ok) throw new Error(`Guidance service error (${response.status}).`);
          const explanation = await response.json();
          if (typeof explanation.guidance !== 'string' || !explanation.guidance.trim()) throw new Error('Guidance response was empty.');
          setGuidance(explanation.guidance);
        } catch (err) {
          setGuidanceError(`${err.message} General guidance is temporarily unavailable. Check your local municipal guidance.`);
        }
      }
    } catch (err) { setError(err.message || 'Something went wrong. Please try again.'); }
    finally { setBusy(false); }
  }

  return <div className="app">
    <header className="hero"><div className="eyebrow">COMP258 Neural Networks · Group 5</div><h1>SortSmart <span aria-hidden="true">♻</span></h1><p>Household waste material classifier & disposal assistant</p><p className="intro">Upload one photo to see a predicted material and general disposal guidance.</p></header>
    <main>
      {DEMO && <div className="notice" role="status"><strong>Demo mode:</strong> All images return a fixed sample prediction. This is not real neural-network classification. Switch to the team backend before final submission.</div>}
      <section className="panel" aria-labelledby="upload-title"><div className="step">01 · Upload</div><h2 id="upload-title">Choose an item photo</h2><p>Accepted formats: JPG or PNG · Maximum size: 5 MB</p><label htmlFor="image-input" className="field-label">Item image</label><input id="image-input" type="file" accept="image/jpeg,image/png" onChange={chooseFile} disabled={busy}/>
        {preview ? <div className="preview"><img src={preview} alt="Preview of the item you selected"/><span>{file.name}</span></div> : <div className="empty">Your selected photo will appear here.</div>}
        <button onClick={classify} disabled={!file || busy}>{busy ? 'Classifying…' : 'Classify item'}</button>
        {error && <p className="error" role="alert">{error}</p>}
      </section>
      <section className="panel" aria-labelledby="prediction-title"><div className="step">02 · Prediction</div><h2 id="prediction-title">Material classification</h2>
        {!result ? <p className="muted" role="status">No prediction yet. Upload an image and select Classify item.</p> : <><div className="result"><div><span className="field-label">Predicted material</span><strong className="material">{result.label}</strong></div><div><span className="field-label">Confidence</span><strong className="material">{(result.confidence * 100).toFixed(1)}%</strong></div></div>
          {result.confidence < 0.6 && <p className="warning" role="status">Low confidence: this prediction may be incorrect. Please verify the item manually.</p>}
          <h3>All six class probabilities</h3><div className="bars">{LABELS.map(name => <div className="bar-row" key={name}><span>{name}</span><div className="track" role="progressbar" aria-label={`${name} probability`} aria-valuenow={Math.round(result.probabilities[name] * 100)} aria-valuemin="0" aria-valuemax="100"><div className="fill" style={{width: `${result.probabilities[name] * 100}%`}}/></div><span>{(result.probabilities[name] * 100).toFixed(1)}%</span></div>)}</div>
        </>}
      </section>
      <section className="panel" aria-labelledby="guidance-title"><div className="step">03 · Guidance</div><h2 id="guidance-title">AI-generated general guidance</h2><p className="muted">This guidance is separate from the neural-network prediction. It may be incorrect and does not replace local recycling rules.</p>
        {guidance ? <p className="guidance" aria-live="polite">{guidance}</p> : <p className="muted">Guidance will appear after a successful classification.</p>}
        {guidanceError && <p className="warning" role="status">{guidanceError}</p>}
        <p className="disclaimer">Do not rely on this tool to identify hazardous waste. Check your local municipal guidance.</p>
      </section>
    </main>
    <footer><strong>SortSmart · COMP258 · Group 5</strong><p>Team: {MEMBERS.join(' · ')}</p><p>Frontend & Accessibility Engineer: Sadaf Darwish (Member 4)</p></footer>
  </div>;
}
