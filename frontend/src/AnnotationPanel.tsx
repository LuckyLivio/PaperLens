import { useCallback, useEffect, useRef, useState } from 'react';
import type { DocumentSummary, Location, Rect, SearchMethod } from './types.ts';
import { usesReconstructedInput } from './workspace.ts';
import './annotation.css';

export type AnnotationRegion = { page_index: number; bbox: Rect };

type Evidence = AnnotationRegion & { coordinate_space: string; quote: string };
type Note = {
  id: string;
  revision: number;
  question: string;
  evidence: Evidence[];
};
type Evaluation = {
  annotation_id: string;
  question: string;
  method: string;
  limit: number;
  evidence_count: number;
  matched_evidence_count: number;
  retrieved_evidence_count: number;
  reconstruction?: boolean;
  first_hit_rank: number | null;
  recall_at_k: number;
  rr_at_k: number;
  timing_ms?: number;
  evidence: (Evidence & { candidate_ids: string[]; rank: number | null })[];
  results?: { paragraph_id: string; text: string; score: number; sources: Location[] }[];
};

type Props = {
  document?: DocumentSummary;
  methods: SearchMethod[];
  method: string;
  reconstruction: boolean;
  assembly: boolean;
  region?: AnnotationRegion;
  onRequestSelection: () => void;
  onLocate: (locations: Location[]) => void;
  evidenceSources?: Location[];
};

async function request<T>(path: string, options?: RequestInit, body?: unknown): Promise<T> {
  const response = await fetch(path, body === undefined ? options : {
    ...options,
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  });
  if (!response.ok) {
    const data = await response.json().catch(() => null);
    const detail = data?.detail;
    const firstValidationError = Array.isArray(detail) ? detail[0]?.msg : undefined;
    throw new Error(typeof detail === 'string' ? detail : firstValidationError ?? 'Could not complete the local annotation request.');
  }
  return response.status === 204 ? undefined as T : response.json();
}

function message(reason: unknown) {
  return reason instanceof Error ? reason.message : 'Could not complete the local annotation request.';
}

export function AnnotationPanel(props: Props) {
  if (!props.document || props.document.state !== 'ready') {
    return <section className="content-section">
      <h1>Annotations</h1>
      <p className="muted">Open a parsed PDF to save reading questions and source evidence.</p>
    </section>;
  }
  return <DocumentAnnotations key={props.document.id} {...props} docId={props.document.id} />;
}

function DocumentAnnotations({ docId, methods, method, reconstruction, assembly, region, onRequestSelection,
                               onLocate, evidenceSources }: Props & { docId: string }) {
  const endpoint = '/api/documents/' + encodeURIComponent(docId) + '/annotations';
  const [notes, setNotes] = useState<Note[]>([]);
  const [editing, setEditing] = useState<Note>();
  const [question, setQuestion] = useState('');
  const [evidence, setEvidence] = useState<Evidence[]>([]);
  const [preview, setPreview] = useState<Evidence>();
  const [isPreviewing, setIsPreviewing] = useState(false);
  const [error, setError] = useState('');
  const [notice, setNotice] = useState('');
  const [busy, setBusy] = useState(false);
  const [evaluating, setEvaluating] = useState(false);
  const [ranking, setRanking] = useState(method);
  const [evaluation, setEvaluation] = useState<Evaluation>();
  const previewSequence = useRef(0);
  const selectedMethod = methods.find(option => option.id === ranking && option.available)?.id
    ?? methods.find(option => option.available)?.id ?? '';
  const fromReader = evidenceSources?.find(source => source.bbox);
  const post = { method: 'POST' };

  useEffect(() => {
    const controller = new AbortController();
    request<{ annotations: Note[] }>(endpoint, { signal: controller.signal })
      .then(data => setNotes(data.annotations))
      .catch(reason => { if (!controller.signal.aborted) setError(message(reason)); });
    return () => controller.abort();
  }, [endpoint]);

  const readRegion = useCallback(async (chosen: AnnotationRegion, signal?: AbortSignal) => {
    const revision = ++previewSequence.current;
    setIsPreviewing(true);
    setPreview(undefined);
    setError('');
    setNotice('');
    try {
      const extracted = await request<Evidence>(endpoint + '/preview', { method: 'POST', signal }, chosen);
      if (!signal?.aborted && revision === previewSequence.current) setPreview(extracted);
    } catch (reason) {
      if (!signal?.aborted && revision === previewSequence.current) setError(message(reason));
    } finally {
      if (!signal?.aborted && revision === previewSequence.current) setIsPreviewing(false);
    }
  }, [endpoint]);

  useEffect(() => {
    if (!region) return;
    const controller = new AbortController();
    void readRegion(region, controller.signal);
    return () => controller.abort();
  }, [region, readRegion]);

  function draft(note?: Note) {
    setEditing(note);
    setQuestion(note?.question ?? '');
    setEvidence(note?.evidence ?? []);
    setPreview(undefined);
    setNotice('');
    setError('');
    setEvaluation(undefined);
  }

  function locateEvidence(item: Evidence, key: number) {
    onLocate([{ ...item, block_id: 'annotation-source-' + key }]);
  }

  async function save() {
    setBusy(true);
    setError('');
    setNotice('');
    try {
      const note = await request<Note>(endpoint, post, {
        annotation_id: editing?.id,
        revision: editing?.revision,
        question,
        evidence: evidence.map(({ page_index, bbox, quote }) => ({ page_index, bbox, quote })),
      });
      setNotes(current => [note, ...current.filter(row => row.id !== note.id)]);
      draft(note);
      setNotice('Saved locally.');
    } catch (reason) {
      setError(message(reason));
    } finally {
      setBusy(false);
    }
  }

  async function remove(note: Note) {
    if (!window.confirm('Delete this local annotation?')) return;
    setBusy(true);
    setNotice('');
    setError('');
    try {
      await request(endpoint + '/' + note.id, { method: 'DELETE' });
      setNotes(current => current.filter(row => row.id !== note.id));
      if (editing?.id === note.id) draft();
      if (evaluation?.annotation_id === note.id) setEvaluation(undefined);
      setNotice('Annotation deleted.');
    } catch (reason) {
      setError(message(reason));
    } finally {
      setBusy(false);
    }
  }

  async function evaluate(note: Note) {
    setBusy(true);
    setEvaluating(true);
    setNotice('');
    setError('');
    setEvaluation(undefined);
    try {
      const measured = await request<Evaluation>(endpoint + '/' + note.id + '/evaluate', post, {
        method: selectedMethod, reconstruction, assembly, limit: 10,
      });
      setEvaluation(measured);
    } catch (reason) {
      setError(message(reason));
    } finally {
      setBusy(false);
      setEvaluating(false);
    }
  }

  return <section className="content-section human-annotations">
    <h1>Annotations</h1>
    <p className="muted">Save your reading questions and checked PDF evidence in this local library.</p>
    <label htmlFor="annotation-question">Reading question</label>
    <textarea id="annotation-question" value={question} maxLength={512} rows={3}
      onChange={event => setQuestion(event.target.value)} />
    <div className="annotation-actions">
      <button type="button" className="button compact" onClick={onRequestSelection}>
        Select evidence on PDF
      </button>
      {fromReader?.bbox && <button type="button" className="button compact"
        onClick={() => { if (fromReader.bbox) void readRegion({ page_index: fromReader.page_index, bbox: fromReader.bbox }); }}>
        Use highlighted region
      </button>}
    </div>
    {isPreviewing && <p className="muted small" role="status">Reading the selected PDF text…</p>}
    {preview && <div className="annotation-preview">
      <label htmlFor="annotation-preview">Selected text · Page {preview.page_index + 1}</label>
      <textarea id="annotation-preview" value={preview.quote} rows={4} maxLength={16000}
        onChange={event => setPreview({ ...preview, quote: event.target.value })} />
      <button type="button" className="button compact" disabled={!preview.quote.trim() || evidence.length >= 12}
        onClick={() => { setEvidence(current => [...current, preview]); setPreview(undefined); }}>
        Add evidence
      </button>
    </div>}
    {evidence.map((item, index) => <div className="annotation-source" key={index}>
      <div className="annotation-actions">
        <button type="button" className="text-button" onClick={() => locateEvidence(item, index)}>
          Page {item.page_index + 1}
        </button>
        <button type="button" className="text-button" aria-label={'Remove evidence ' + (index + 1)}
          onClick={() => setEvidence(rows => rows.filter((_, i) => i !== index))}>
          Remove
        </button>
      </div>
      <textarea aria-label={'Evidence quote ' + (index + 1)} value={item.quote} rows={3} maxLength={16000}
        onChange={event => setEvidence(rows => rows.map((row, i) => i === index ? { ...row, quote: event.target.value } : row))} />
    </div>)}
    <div className="annotation-actions">
      <button type="button" className="button primary" disabled={busy || !question.trim() || !evidence.length
        || evidence.some(item => !item.quote.trim())} onClick={() => { void save(); }}>
        Save annotation
      </button>
      {editing && <button type="button" className="button compact" disabled={busy} onClick={() => draft()}>
        New annotation
      </button>}
    </div>
    {error && <p className="notice error" role="alert">{error}</p>}
    {notice && <p className="muted small" role="status">{notice}</p>}
    {notes.length > 0 && <section className="saved-annotations" aria-label="Saved annotations">
      <h2>Saved annotations</h2>
      <label htmlFor="annotation-method">Evaluation method</label>
      <select id="annotation-method" value={selectedMethod} onChange={event => setRanking(event.target.value)} disabled={busy}>
        {methods.filter(option => option.available).map(option => <option key={option.id} value={option.id}>{option.label}</option>)}
      </select>
      <p className="muted small">{assembly || reconstruction || usesReconstructedInput(selectedMethod) ? 'Reconstructed' : 'Original'} PDF candidates{assembly && ' · Linked evidence'}</p>
      {evaluating && <p className="muted small" role="status">Running local retrieval…</p>}
      {notes.map(note => <article className="annotation-note" key={note.id}>
        <h3>{note.question}</h3>
        <div className="annotation-actions">
          <button type="button" className="button compact" disabled={busy || !selectedMethod}
            onClick={() => { void evaluate(note); }}>Evaluate retrieval</button>
          <button type="button" className="text-button" disabled={busy} onClick={() => draft(note)}>Edit</button>
          <button type="button" className="text-button" disabled={busy} onClick={() => { void remove(note); }}>Delete</button>
        </div>
      </article>)}
    </section>}
    {evaluation && <section className="annotation-evaluation" aria-label="Manual retrieval evaluation">
      <h2>Manual retrieval evaluation</h2>
      <p>{evaluation.question}</p>
      <p>{methods.find(option => option.id === evaluation.method)?.label ?? evaluation.method}
        {typeof evaluation.timing_ms === 'number' && ' · ' + evaluation.timing_ms.toFixed(1) + ' ms'}</p>
      <dl>
        <dt>First hit rank</dt><dd>{evaluation.first_hit_rank ?? 'No hit'}</dd>
        <dt>Evidence found in top {evaluation.limit}</dt>
        <dd>{evaluation.retrieved_evidence_count} / {evaluation.evidence_count}</dd>
        <dt>Recall@{evaluation.limit}</dt><dd>{evaluation.recall_at_k.toFixed(3)}</dd>
        <dt>Reciprocal rank@{evaluation.limit}</dt><dd>{evaluation.rr_at_k.toFixed(3)}</dd>
      </dl>
      {evaluation.matched_evidence_count < evaluation.evidence_count && <p className="muted small">
        {evaluation.evidence_count - evaluation.matched_evidence_count} selected regions could not be matched to a parsed candidate.
      </p>}
      {evaluation.evidence.map((item, index) => <div className="annotation-evidence-eval" key={index}>
        <button type="button" className="text-button" onClick={() => locateEvidence(item, index)}>Page {item.page_index + 1}</button>
        <span>{item.rank !== null ? 'Rank ' + item.rank : item.candidate_ids.length ? 'Outside top ' + evaluation.limit : 'No parsed match'}</span>
      </div>)}
      {Boolean(evaluation.results?.length) && <details className="annotation-results">
        <summary>Ranked passages</summary>
        <ol>{evaluation.results?.map(item => <li key={item.paragraph_id}>
          <p>{item.text}</p>
          <button type="button" className="text-button" disabled={!item.sources.length} onClick={() => onLocate(item.sources)}>
            Locate ranked passage
          </button>
        </li>)}</ol>
      </details>}
    </section>}
  </section>;
}
