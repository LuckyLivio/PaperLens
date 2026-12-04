import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  ArrowRight, ArrowUpRight, AudioLines, BookOpen, ChevronRight, Download, FileText,
  ListTree, LoaderCircle, RefreshCw, Search, Upload,
} from 'lucide-react';
import { api, errorMessage } from './api.ts';
import { FormulaList, TableList } from './ExtractedContent.tsx';
import { ExperimentPanel } from './ExperimentPanel.tsx';
import { PdfViewer } from './PdfViewer.tsx';
import type { DocumentDetail, DocumentSummary, Health, Location, SearchResponse } from './types.ts';

const stateLabels = { ready: 'Ready', queued: 'Queued', parsing: 'Parsing', failed: 'Failed' };
const selectionKey = 'paperlens.lastDocument';
const pdfMethod = 'paperrank-v2-pdf';
type Tab = 'evidence' | 'formulas' | 'tables' | 'experiments';

function StatusPill({ state }: { state: DocumentSummary['state'] }) {
  return <span className={`status-pill ${state}`}>
    {state === 'parsing' ? <LoaderCircle size={11} className="spinner" /> : <i />}
    {stateLabels[state]}
  </span>;
}

export function App() {
  const [health, setHealth] = useState<Health>();
  const [connectionError, setConnectionError] = useState('');
  const [documents, setDocuments] = useState<DocumentSummary[]>([]);
  const [selectedId, setSelectedId] = useState(() => window.localStorage.getItem(selectionKey) ?? '');
  const [detail, setDetail] = useState<DocumentDetail>();
  const [uploading, setUploading] = useState(false);
  const [uploadError, setUploadError] = useState('');
  const [detailError, setDetailError] = useState('');
  const [page, setPage] = useState(0);
  const [tab, setTab] = useState<Tab>('evidence');
  const [query, setQuery] = useState('');
  const [method, setMethod] = useState('');
  const [reconstruct, setReconstruct] = useState(false);
  const [searching, setSearching] = useState(false);
  const [searchError, setSearchError] = useState('');
  const [result, setResult] = useState<SearchResponse>();
  const [rankingView, setRankingView] = useState<'v2' | 'qwen'>('v2');
  const [selectedEvidence, setSelectedEvidence] = useState('');
  const [highlights, setHighlights] = useState<Location[]>([]);
  const [exportStatus, setExportStatus] = useState('');
  const inputRef = useRef<HTMLInputElement>(null);
  const searchController = useRef<AbortController | undefined>(undefined);
  const latestListRequest = useRef(0);

  const selected = documents.find(item => item.id === selectedId);
  const loaded = detail?.id === selectedId ? detail : undefined;
  const parsing = documents.some(item => item.state === 'queued' || item.state === 'parsing');
  const formulas = loaded?.blocks?.filter(block => block.type === 'formula' || block.type === 'equation' || Boolean(block.latex)) ?? [];
  const tables = loaded?.blocks?.filter(block => block.type === 'table') ?? [];

  const sections = useMemo(() => {
    const items = new Map<string, { name: string; sources: Location[] }>();
    for (const paragraph of loaded?.paragraphs ?? []) {
      if (!items.has(paragraph.section_id) && paragraph.sources.length) {
        items.set(paragraph.section_id, {
          name: paragraph.section_path?.at(-1) || 'Unsectioned text',
          sources: paragraph.sources,
        });
      }
    }
    return [...items.entries()];
  }, [loaded]);

  const refreshDocuments = useCallback(async () => {
    const revision = ++latestListRequest.current;
    try {
      const entries = await api.documents();
      if (revision !== latestListRequest.current) return;
      setDocuments(entries);
      setSelectedId(current => entries.some(item => item.id === current) ? current : entries[0]?.id ?? '');
      setConnectionError('');
    } catch (error) {
      if (revision === latestListRequest.current) setConnectionError(errorMessage(error));
    }
  }, []);

  const connect = useCallback(async () => {
    try {
      const modelHealth = await api.health();
      setHealth(modelHealth);
      setMethod(current => modelHealth.methods.some(item => item.id === current && item.available)
        ? current
        : modelHealth.methods.find(item => item.id === modelHealth.default_method && item.available)?.id
          ?? modelHealth.methods.find(item => item.available)?.id
          ?? '');
      await refreshDocuments();
    } catch (error) {
      setConnectionError(errorMessage(error));
    }
  }, [refreshDocuments]);

  useEffect(() => { void connect(); }, [connect]);
  useEffect(() => {
    if (!parsing) return;
    let stopped = false;
    let timer = 0;
    const poll = async () => {
      await refreshDocuments();
      if (!stopped) timer = window.setTimeout(poll, 1250);
    };
    timer = window.setTimeout(poll, 1250);
    return () => {
      stopped = true;
      window.clearTimeout(timer);
    };
  }, [parsing, refreshDocuments]);

  useEffect(() => {
    if (!selectedId) return;
    window.localStorage.setItem(selectionKey, selectedId);
    const controller = new AbortController();
    setDetailError('');
    api.detail(selectedId, controller.signal).then(setDetail).catch(error => {
      if (!controller.signal.aborted) setDetailError(errorMessage(error));
    });
    return () => controller.abort();
  }, [selectedId, selected?.state]);

  useEffect(() => {
    searchController.current?.abort();
    setPage(0);
    setTab('evidence');
    setDetail(undefined);
    setResult(undefined);
    setQuery('');
    setSelectedEvidence('');
    setHighlights([]);
    setSearching(false);
    setSearchError('');
    setExportStatus('');
  }, [selectedId]);

  function synchronizeDocument(item: DocumentSummary) {
    latestListRequest.current++;
    setDocuments(current => [item, ...current.filter(existing => existing.id !== item.id)]);
    setSelectedId(item.id);
  }

  async function upload(file: File) {
    if (uploading) return;
    setUploadError('');
    if (!/\.pdf$/i.test(file.name)) {
      setUploadError('Choose a PDF file.');
      return;
    }
    setUploading(true);
    try {
      synchronizeDocument(await api.upload(file));
    } catch (error) {
      setUploadError(errorMessage(error));
    } finally {
      setUploading(false);
    }
  }

  async function retry() {
    if (!selected) return;
    setDetailError('');
    try {
      synchronizeDocument(await api.retry(selected.id));
    } catch (error) {
      setDetailError(errorMessage(error));
    }
  }

  function locate(sources: Location[], key?: string) {
    if (!sources.length) return;
    setPage(sources[0].page_index);
    setHighlights([...sources]);
    setSelectedEvidence(key ?? '');
  }

  async function search() {
    if (!selected || selected.state !== 'ready' || searching || !query.trim() || !method) return;
    const controller = new AbortController();
    searchController.current = controller;
    setSearching(true);
    setSearchError('');
    setExportStatus('');
    setSelectedEvidence('');
    setHighlights([]);
    setResult(undefined);
    setRankingView('v2');
    try {
      const response = await api.search(selected.id, query.trim(), method, reconstruct || method === pdfMethod, controller.signal);
      if (!controller.signal.aborted) setResult(response);
    } catch (error) {
      if (!controller.signal.aborted) setSearchError(errorMessage(error));
    } finally {
      if (!controller.signal.aborted) setSearching(false);
    }
  }

  async function exportEvidence(format: 'md' | 'json') {
    if (!selected || !result) return;
    setExportStatus('Exporting…');
    try {
      await api.exportEvidence(selected.id, format, {
        ...result,
        method: showingQwen ? 'qwen' : result.method,
        results: visibleResults,
      });
      setExportStatus('Evidence exported');
    } catch (error) {
      setExportStatus(errorMessage(error));
    }
  }

  const chooseFile = () => inputRef.current?.click();
  const model = result?.model ?? health?.model;
  const parser = selected?.parser ?? loaded?.parser;
  const parserName = [parser?.name, parser?.version].filter(Boolean).join(' ');
  const showingQwen = Boolean(result?.qwen_results && rankingView === 'qwen');
  const visibleResults = (showingQwen ? result?.qwen_results : result?.results) ?? [];
  const displayedMethod = showingQwen ? 'qwen' : result?.method;
  const activeMethodLabel = health?.methods.find(item => item.id === displayedMethod)?.label ?? displayedMethod;
  const v2View = result?.method === 'paperrank-v2-uniform' ? 'PaperRank V2 uniform'
    : result?.method === pdfMethod ? 'PaperRank V2 PDF' : 'PaperRank V2';
  const canSearch = selected?.state === 'ready' && Boolean(method);

  return <div className="app-shell">
    <header className="topbar">
      <div className="brand"><span className="brand-emblem"><BookOpen size={19} strokeWidth={1.9} /></span><span>PaperLens</span></div>
      <div className="topbar-divider" />
      <span className="workspace-label">Evidence workbench</span>
      <span className={`local-indicator${connectionError ? ' disconnected' : ''}`}><i />{connectionError ? 'Local server unavailable' : health ? 'Local workspace' : 'Connecting locally'}</span>
    </header>

    <div className="workspace">
      <aside className="library" aria-label="Library"
        onDragOver={event => { if (event.dataTransfer.types.includes('Files')) event.preventDefault(); }}
        onDrop={event => {
          event.preventDefault();
          const file = event.dataTransfer.files[0];
          if (file) void upload(file);
        }}>
        <div className="library-head">
          <h2>Library</h2>
          <span className="count">{documents.length}</span>
        </div>
        <input type="file" accept=".pdf,application/pdf" aria-label="Select PDF file" ref={inputRef}
          className="visually-hidden" onChange={event => {
            const file = event.target.files?.[0];
            if (file) void upload(file);
            event.target.value = '';
          }} />
        <button className="button upload-library" onClick={chooseFile} disabled={uploading}>
          {uploading ? <LoaderCircle size={15} className="spinner" /> : <Upload size={15} />} {uploading ? 'Importing…' : 'Import PDF'}
        </button>
        {uploadError && <p className="notice error" role="alert">{uploadError}</p>}
        {!documents.length && <p className="library-placeholder">Imported papers appear here.</p>}
        <nav className="document-list" aria-label="Imported papers">
          {documents.map(item => <button className={`document-entry${item.id === selectedId ? ' active' : ''}`}
            key={item.id} title={item.name} aria-current={item.id === selectedId ? true : undefined} onClick={() => setSelectedId(item.id)}>
            <FileText size={17} />
            <span className="document-entry-main"><b>{item.name}</b><StatusPill state={item.state} /></span>
            <ChevronRight size={14} className="entry-caret" />
          </button>)}
        </nav>
        {selected?.state === 'ready' && !!sections.length && (
          <div className="outline">
            <h2><ListTree size={15} /> Outline</h2>
            <nav aria-label="Paper outline">
              {sections.map(([id, section]) => <button key={id} title={section.name} onClick={() => locate(section.sources)}>
                <span>{section.name}</span><span>{section.sources[0].page_index + 1}</span>
              </button>)}
            </nav>
          </div>
        )}
        {connectionError && <div className="library-error">
          <p className="notice error" role="alert">{connectionError}</p>
          <button className="button compact" onClick={() => { void connect(); }}><RefreshCw size={13} /> Reconnect</button>
        </div>}
        {parserName && <div className="parser-info">
          <b>{parserName}</b>
          <span>{[parser?.tier, parser?.backend, parser?.device].filter(Boolean).join(' · ')}</span>
          {typeof parser?.seconds === 'number' && <span>{parser.seconds.toFixed(1)} s{typeof parser.pages === 'number' ? ` · ${parser.pages} pages` : ''}</span>}
        </div>}
      </aside>

      <main className="reader" aria-label="PDF reader">
        <PdfViewer document={selected} page={page} onPage={setPage} highlights={highlights} onUpload={chooseFile} uploading={uploading} />
      </main>

      <aside className="inspection" aria-label="Research tools">
        <div className="inspection-tabs" aria-label="Research tools">
          <button aria-pressed={tab === 'evidence'} onClick={() => setTab('evidence')}>Evidence</button>
          <button aria-pressed={tab === 'formulas'} onClick={() => setTab('formulas')}>Formulas{formulas.length > 0 && <span>{formulas.length}</span>}</button>
          <button aria-pressed={tab === 'tables'} onClick={() => setTab('tables')}>Tables{tables.length > 0 && <span>{tables.length}</span>}</button>
          <button aria-pressed={tab === 'experiments'} onClick={() => setTab('experiments')}>Experiments</button>
        </div>
        <div className="inspection-scroll">
          {detailError && <p className="notice error" role="alert">{detailError}</p>}
          {selected?.state === 'failed' && <section className="parse-state">
            <h3>Parsing failed</h3>
            <p className="notice error" role="alert">{selected.error ?? loaded?.error ?? 'The parser returned an error.'}</p>
            <button className="button" onClick={retry}><RefreshCw size={14} /> Retry parsing</button>
          </section>}
          {(selected?.state === 'queued' || selected?.state === 'parsing') && <section className="parse-state" role="status">
            <StatusPill state={selected.state} />
            <p>{selected.state === 'queued' ? 'Waiting for the local parser.' : 'Extracting content with the local parser.'}</p>
          </section>}
          {tab === 'evidence' && <>
            <div className="search-section">
              <h1>Find evidence</h1>
              <p>Ask a question about this paper and open the matching passages in the PDF.</p>
              <form onSubmit={event => { event.preventDefault(); void search(); }}>
                <label htmlFor="question">Question</label>
                <textarea id="question" value={query} maxLength={500} rows={3} placeholder="What datasets were used in the experiments?"
                  disabled={!canSearch || searching} onChange={event => setQuery(event.target.value)} />
                <label htmlFor="method">Ranking method</label>
                <div className="search-actions">
                  <select id="method" value={method} disabled={!health?.methods.length || searching}
                    onChange={event => setMethod(event.target.value)}>
                    {!method && <option value="">Unavailable</option>}
                    {health?.methods.map(option => <option key={option.id} value={option.id} disabled={!option.available}>{option.label}</option>)}
                  </select>
                  <button className="button primary" type="submit" disabled={!canSearch || !query.trim() || searching}>
                    {searching ? <LoaderCircle className="spinner" size={15} /> : <Search size={15} />} {searching ? 'Searching…' : 'Search'}
                  </button>
                </div>
                <label className="reconstruction-option">
                  <input type="checkbox" checked={reconstruct || method === pdfMethod}
                    disabled={!canSearch || searching || method === pdfMethod}
                    onChange={event => { setReconstruct(event.target.checked); setResult(undefined); setHighlights([]); }} />
                  <span>Reconstruct PDF paragraphs</span>
                </label>
              </form>
              {!method && selected?.state === 'ready' && <p className="notice">No ranking method is available.</p>}
              {searchError && <p className="notice error" role="alert">{searchError}</p>}
            </div>
            {result && <section className="evidence-section">
              <div className="results-heading"><h2>{visibleResults.length} {visibleResults.length === 1 ? 'passage' : 'passages'}</h2><span>{activeMethodLabel}</span></div>
              <p className="results-question">{result.query}</p>
              {result.reconstruction && (
                <p className="candidate-profile" data-testid="candidate-profile">
                  {result.reconstruction.mode === 'raw' ? 'Original PDF segments' :
                    result.reconstruction.mode === 'context' ? 'Reconstructed passages with context' : 'Reconstructed passages'}
                  {' · '}{result.reconstruction.candidate_count} candidates
                  {result.reconstruction.mode !== 'raw' && ` · ${result.reconstruction.raw_count} original`}
                </p>
              )}
              {result.qwen_results && <div className="rank-views" role="group" aria-label="Compare rankings">
                <button className="button compact" aria-pressed={!showingQwen} onClick={() => setRankingView('v2')}>{v2View}</button>
                <button className="button compact" aria-pressed={showingQwen} onClick={() => setRankingView('qwen')}>Qwen baseline</button>
              </div>}
              {visibleResults.map((passage, index) => {
                const sourcePages = [...new Set(passage.sources.map(source => source.page_index + 1))];
                const comparison = passage.comparison;
                return <div key={passage.paragraph_id} className="evidence-item">
                  <button className={`evidence-card${selectedEvidence === passage.paragraph_id ? ' active' : ''}`}
                  aria-pressed={selectedEvidence === passage.paragraph_id} onClick={() => locate(passage.sources, passage.paragraph_id)}
                  disabled={!sourcePages.length} data-testid="evidence-result" data-paragraph-id={passage.paragraph_id}>
                  <span className="evidence-meta">
                    <span className="result-index">{String(index + 1).padStart(2, '0')}</span>
                    <b>{passage.section_path?.join(' › ') || 'Paper text'}</b>
                    <span className="ranking-score" title={showingQwen ? 'Qwen cosine' : 'Final ranking score'}>{passage.score.toFixed(3)}</span>
                  </span>
                  {comparison && <span className="rank-comparison" data-testid="ranking-comparison">
                    <span>Qwen #{comparison.qwen_rank} → V2 #{comparison.v2_rank}</span>
                    <span>Cosine {comparison.qwen_cosine.toFixed(5)} · Residual {comparison.residual >= 0 ? '+' : ''}{comparison.residual.toFixed(5)}
                      {showingQwen ? ` · V2 final ${(comparison.qwen_cosine + comparison.residual).toFixed(5)}`
                        : ` · Final ${passage.score.toFixed(5)}`}
                    </span>
                  </span>}
                  <span className="evidence-text">{passage.text}</span>
                  <span className="evidence-source">{sourcePages.length ? <>{sourcePages.length > 1 ? 'Pages' : 'Page'} {sourcePages.join(', ')} <ArrowUpRight size={13} /></> : 'Source unavailable'}</span>
                  </button>
                  {sourcePages.length > 1 && <div className="source-page-links" aria-label="Source pages">
                    {sourcePages.map(sourcePage =>
                      <button type="button" key={sourcePage} className="text-button"
                        onClick={() => {
                          setHighlights([...passage.sources]);
                          setPage(sourcePage - 1);
                          setSelectedEvidence(passage.paragraph_id);
                        }}>Page {sourcePage} <ArrowUpRight size={11} /></button>
                    )}
                  </div>}
                  {Boolean(passage.original_parts?.length) && (
                    <details className="original-fragments">
                      <summary>Original PDF fragments ({passage.original_parts!.length})</summary>
                      {Boolean(passage.reconstruction_rules?.length) && (
                        <p className="fragment-rules">{passage.reconstruction_rules!.map(rule => rule.replaceAll('_', ' ')).join(' · ')}</p>
                      )}
                      {passage.original_parts!.map((part, i) => (
                        <div className="original-fragment" key={`${part.block_id}-${i}`}>
                          {part.source && <button type="button" className="text-button"
                            onClick={() => { if (part.source) locate([part.source], passage.paragraph_id); }}>
                            Page {part.source.page_index + 1} <ArrowUpRight size={11} />
                          </button>}
                          <p>{part.text}</p>
                        </div>
                      ))}
                    </details>
                  )}
                </div>;
              })}
              {visibleResults.length ? <div className="export-actions">
                <button className="button compact" onClick={() => { void exportEvidence('md'); }}><Download size={14} /> Markdown</button>
                <button className="button compact" onClick={() => { void exportEvidence('json'); }}><Download size={14} /> JSON</button>
              </div> : <p className="muted small">No passages were returned for this question.</p>}
              {exportStatus && <p className="muted small" role="status">{exportStatus}</p>}
            </section>}
            {!result && !searching && <div className="evidence-empty">
              <div className="panel-empty-icon"><AudioLines size={24} strokeWidth={1.4} /></div>
              <p>{selected ? 'Search to see ranked passages and page references.' : 'Import a paper to start searching.'}</p>
              {!selected && <button className="text-button" onClick={chooseFile}>Select a PDF <ArrowRight size={13} /></button>}
            </div>}
            {model !== undefined && model !== null && <details className="model-details">
              <summary>Model details</summary><pre>{typeof model === 'string' ? model : JSON.stringify(model, null, 2)}</pre>
            </details>}
          </>}
          {tab === 'formulas' && <section className="content-section">
            <h1>Formulas</h1>
            {selected?.state === 'ready' && loaded
              ? <FormulaList formulas={formulas} onLocate={locate} />
              : <p className="muted">Formula extraction appears after a paper is parsed.</p>}
          </section>}
          {tab === 'tables' && <section className="content-section">
            <h1>Tables</h1>
            {selected?.state === 'ready' && loaded
              ? <TableList key={selectedId} documentId={selectedId} tables={tables} onLocate={locate} />
              : <p className="muted">Extracted tables appear after a paper is parsed.</p>}
          </section>}
          {tab === 'experiments' && <ExperimentPanel />}
        </div>
      </aside>
    </div>
  </div>;
}
