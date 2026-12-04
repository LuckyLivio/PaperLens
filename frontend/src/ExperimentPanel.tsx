import { useEffect, useState } from 'react';
import { api, errorMessage } from './api.ts';
import type { EvaluationSummary, Evaluations } from './types.ts';

function Results({ summary, metric }: { summary: EvaluationSummary; metric: string }) {
  return <>
    <p className="benchmark-size">{summary.documents} papers · {summary.questions.toLocaleString()} questions</p>
    {summary.development && <p className="benchmark-size">
      PDF development · {summary.development.documents} papers · {summary.development.questions.toLocaleString()} questions
    </p>}
    <table className="benchmark-table">
      <thead><tr><th scope="col">Method</th><th scope="col">{metric}</th></tr></thead>
      <tbody>{summary.rows.map(row => <tr key={row.id}><th scope="row">{row.method}</th><td>{row.mrr.toFixed(4)}</td></tr>)}</tbody>
    </table>
  </>;
}

export function ExperimentPanel() {
  const [results, setResults] = useState<Evaluations>();
  const [error, setError] = useState('');
  useEffect(() => {
    const controller = new AbortController();
    api.evaluations(controller.signal).then(setResults).catch(reason => {
      if (!controller.signal.aborted) setError(errorMessage(reason));
    });
    return () => controller.abort();
  }, []);
  const baseline = results?.qasper?.rows.find(row => row.id === 'qwen')?.mrr;
  const uniform = results?.qasper?.rows.find(row => row.id === 'selected_random_only')?.mrr;
  return <section className="content-section experiments">
    <h1>Evaluation</h1>
    {error && <p className="notice error" role="alert">{error}</p>}
    {!results && !error && <p className="muted" role="status">Loading local experiment reports…</p>}
    {results && <>
      <section aria-label="QASPER structured text evaluation">
        <h2>Phase 07 · QASPER structured text</h2>
        {results.qasper ? <>
          <Results summary={results.qasper} metric="MRR" />
          {baseline !== undefined && baseline > 0 && uniform !== undefined && (
            <p className="benchmark-note">V2-B uniform relative MRR gain over Qwen on this benchmark · {((uniform / baseline - 1) * 100).toFixed(2)}%</p>
          )}
        </> : <p className="muted">The local Phase 07 report is unavailable.</p>}
      </section>
      <section aria-label="Real PDF holdout evaluation">
        <h2>Phase 08 · Real PDF holdout</h2>
        {results.pdf ? <>
          <Results summary={results.pdf} metric="MRR@30" />
          {results.pdf.contrasts?.map(row => (
            <p className="benchmark-note" key={row.label}>
              {row.label} · Δ {row.delta > 0 ? '+' : ''}{row.delta.toFixed(4)} · paper-clustered 95% CI
              {' '}[{row.ci95.map(value => value.toFixed(4)).join(', ')}]
              {row.ci95[0] <= 0 && row.ci95[1] >= 0 && ' · interval includes zero'}
            </p>
          ))}
          <p className="benchmark-note">This benchmark measures the PDF parsing and retrieval pipeline. QASPER source papers may have appeared in earlier ranking experiments.</p>
        </> : <p className="muted">The frozen PDF benchmark report is unavailable.</p>}
      </section>
    </>}
  </section>;
}
