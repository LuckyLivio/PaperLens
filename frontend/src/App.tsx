import { useCallback, useEffect, useMemo, useRef, useState, type CSSProperties } from 'react';
import {
  ArrowRight, ArrowUpRight, AudioLines, BookOpen, Download, FlaskConical, History,
  LoaderCircle, Moon, PanelLeft, PanelRight, RefreshCw, Search, Settings2, Sun,
} from 'lucide-react';
import { api, errorMessage } from './api.ts';
import { AnswerPanel, MarkedPassage } from './AnswerPanel.tsx';
import { AnnotationPanel, type AnnotationRegion } from './AnnotationPanel.tsx';
import { FormulaList, RenderedFormula, TableList } from './ExtractedContent.tsx';
import { LibraryPanel, StatusPill } from './LibraryPanel.tsx';
import { LinkedEvidence } from './LinkedEvidence.tsx';
import { ModelLaboratory } from './ModelLaboratory.tsx';
import { PdfViewer } from './PdfViewer.tsx';
import { PaneHandle } from './WorkbenchChrome.tsx';
import { bounded, defaultPreferences, methodGroup, methodLabel, methodOptionLabel, preferenceKey, readPreferences, usesReconstructedInput } from './workspace.ts';
import type { DocumentDetail, DocumentSummary, Health, Location, SampleInfo, SearchResponse } from './types.ts';

const selectionKey = 'paperlens.lastDocument';
const historyKey = 'paperlens.search-history.v1';
type Tab = 'evidence' | 'formulas' | 'tables' | 'annotations';
type QueryHistory = { query: string; method: string; reconstruction: boolean; assembly?: boolean; assemblyPreferenceVersion?: number };

function readHistory(): QueryHistory[] {
  try {
    const value: unknown = JSON.parse(window.localStorage.getItem(historyKey) ?? '[]');
    if (!Array.isArray(value)) return [];
    return value.filter((item): item is QueryHistory => typeof item?.query === 'string'
      && typeof item?.method === 'string' && typeof item?.reconstruction === 'boolean').slice(0, 20)
      .map(item => ({...item, assembly: item.assemblyPreferenceVersion === 1 && item.assembly === true}));
  } catch {
    return [];
  }
}

export function App() {
  const [preferences, setPreferences] = useState(readPreferences);
  const [health, setHealth] = useState<Health>();
  const [sample, setSample] = useState<SampleInfo>();
  const [notification, setNotification] = useState('');
  const [libraryAction, setLibraryAction] = useState(false);
  const [connectionError, setConnectionError] = useState('');
  const [documents, setDocuments] = useState<DocumentSummary[]>([]);
  const [selectedId, setSelectedId] = useState(() => window.localStorage.getItem(selectionKey) ?? '');
  const [detail, setDetail] = useState<DocumentDetail>();
  const [uploading, setUploading] = useState(false);
  const [uploadError, setUploadError] = useState('');
  const [detailError, setDetailError] = useState('');
  const [page, setPage] = useState(0);
  const [tab, setTab] = useState<Tab>('evidence');
  const [workspaceView, setWorkspaceView] = useState<'reader' | 'laboratory'>(window.location.hash === '#lab' ? 'laboratory' : 'reader');
  const [compactView, setCompactView] = useState<'library' | 'reader' | 'tools'>('reader');
  const [windowWidth, setWindowWidth] = useState(window.innerWidth);
  const [selectingRegion, setSelectingRegion] = useState(false);
  const [annotationRegion, setAnnotationRegion] = useState<AnnotationRegion>();
  const [query, setQuery] = useState('');
  const [method, setMethod] = useState(preferences.method);
  const [reconstruct, setReconstruct] = useState(preferences.reconstruction);
  const [assembly, setAssembly] = useState(preferences.assembly);
  const [advanced, setAdvanced] = useState(false);
  const [queryHistory, setQueryHistory] = useState(readHistory);
  const [showHistory, setShowHistory] = useState(false);
  const [compareMode, setCompareMode] = useState(preferences.compare);
  const [comparisonResults, setComparisonResults] = useState<SearchResponse[]>([]);
  const [comparisonNotice, setComparisonNotice] = useState('');
  const [comparisonProgress, setComparisonProgress] = useState('');
  const [searching, setSearching] = useState(false);
  const [searchError, setSearchError] = useState('');
  const [result, setResult] = useState<SearchResponse>();
  const [rankingView, setRankingView] = useState('main');
  const [visibleCount, setVisibleCount] = useState(5);
  const [selectedEvidence, setSelectedEvidence] = useState('');
  const [highlights, setHighlights] = useState<Location[]>([]);
  const [exportStatus, setExportStatus] = useState('');
  const inputRef = useRef<HTMLInputElement>(null);
  const searchController = useRef<AbortController | undefined>(undefined);
  const inspectionScroll = useRef<HTMLDivElement>(null);
  const latestListRequest = useRef(0);

  const clearSearch = useCallback(() => {
    searchController.current?.abort();
    setSearching(false);
    setResult(undefined);
    setSelectedEvidence('');
    setHighlights([]);
    setSearchError('');
    setExportStatus('');
    setComparisonResults([]);
    setComparisonNotice('');
    setComparisonProgress('');
    setRankingView('main');
  }, []);

  const selected = documents.find(item => item.id === selectedId);
  const loaded = detail?.id === selectedId ? detail : undefined;
  const parsing = documents.some(item => item.state === 'queued' || item.state === 'parsing');
  const formulas = loaded?.blocks?.filter(block => block.type === 'formula' || block.type === 'equation' || Boolean(block.latex)) ?? [];
  const tables = loaded?.blocks?.filter(block => block.type === 'table') ?? [];

  useEffect(() => {
    document.documentElement.dataset.theme = preferences.theme;
    window.localStorage.setItem(preferenceKey, JSON.stringify({...preferences, method, reconstruction: reconstruct, assembly, assemblyPreferenceVersion: 1, compare: compareMode}));
  }, [preferences, method, reconstruct, assembly, compareMode]);
  useEffect(() => {
    window.localStorage.setItem(historyKey, JSON.stringify(queryHistory));
  }, [queryHistory]);
  useEffect(() => {
    const resize = () => setWindowWidth(window.innerWidth);
    window.addEventListener('resize', resize);
    return () => window.removeEventListener('resize', resize);
  }, []);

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
    api.sample().then(setSample).catch(() => undefined);
  }, []);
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
    if (!selectedId) {
      window.localStorage.removeItem(selectionKey);
      return;
    }
    const controller = new AbortController();
    setDetailError('');
    api.detail(selectedId, controller.signal).then(doc => {
      if (!controller.signal.aborted) setDetail(doc);
    }).catch(error => {
      if (!controller.signal.aborted) setDetailError(errorMessage(error));
    });
    return () => controller.abort();
  }, [selectedId, selected?.state]);

  useEffect(() => {
    clearSearch();
    if (selectedId) {
      window.localStorage.setItem(selectionKey, selectedId);
      setPreferences(current => ({...current, recent: [selectedId, ...current.recent.filter(id => id !== selectedId)].slice(0, 12)}));
      api.opened(selectedId).then(opened => {
        setDocuments(current => current.map(item => item.id === selectedId
          ? {...item, last_opened_at: opened.last_opened_at} : item));
      }).catch(() => undefined);
    }
    setPage(0);
    setTab('evidence');
    setDetail(undefined);
    setQuery('');
    setAnnotationRegion(undefined);
    setSelectingRegion(false);
    return () => searchController.current?.abort();
  }, [selectedId, clearSearch]);

  function synchronizeDocument(item: DocumentSummary) {
    latestListRequest.current++;
    setDocuments(current => [item, ...current.filter(existing => existing.id !== item.id)]);
    setSelectedId(item.id);
    setCompactView('reader');
  }

  async function upload(file: File) {
    if (uploading) return;
    setUploadError('');
    setNotification('');
    if (!/\.pdf$/i.test(file.name)) {
      setUploadError('Choose a PDF file.');
      return;
    }
    setUploading(true);
    try {
      const uploaded = await api.upload(file);
      synchronizeDocument(uploaded);
      if (uploaded.cache_hit) setNotification('Opened using the local cache.');
    } catch (error) {
      setUploadError(errorMessage(error));
    } finally {
      setUploading(false);
    }
  }

  async function retry() {
    if (!selected || libraryAction) return;
    setLibraryAction(true);
    setUploadError('');
    try {
      synchronizeDocument(await api.retry(selected.id));
    } catch (error) {
      setUploadError(errorMessage(error));
    } finally {
      setLibraryAction(false);
    }
  }

  async function loadSample() {
    setLibraryAction(true);
    setUploadError('');
    setNotification('');
    try {
      const loadedSample = await api.loadSample();
      synchronizeDocument(loadedSample);
      setNotification(loadedSample.cache_hit ? 'Opened the cached public sample.' : 'Opened the public sample.');
    } catch (error) {
      setUploadError(errorMessage(error));
    } finally {
      setLibraryAction(false);
    }
  }

  async function rename(id: string, name: string) {
    setLibraryAction(true);
    setUploadError('');
    setNotification('');
    try {
      const renamed = await api.rename(id, name);
      latestListRequest.current++;
      setDocuments(current => current.map(item => item.id === id ? renamed : item));
      setNotification('Document name updated.');
      return true;
    } catch (error) {
      setUploadError(errorMessage(error));
      return false;
    } finally {
      setLibraryAction(false);
    }
  }

  async function remove(id: string) {
    setLibraryAction(true);
    setUploadError('');
    setNotification('');
    try {
      await api.remove(id);
      setDocuments(current => current.filter(item => item.id !== id));
      setPreferences(current => ({...current, recent: current.recent.filter(item => item !== id)}));
      setSelectedId(current => current === id ? '' : current);
      await refreshDocuments();
      setNotification('Paper removed from the library.');
      return true;
    } catch (error) {
      setUploadError(errorMessage(error));
      return false;
    } finally {
      setLibraryAction(false);
    }
  }

  function locate(sources: Location[], key?: string, pageIndex?: number) {
    if (!sources.length) return;
    setPage(pageIndex ?? sources[0].page_index);
    setHighlights([...sources]);
    setSelectedEvidence(key ?? '');
    setCompactView('reader');
  }

  async function search() {
    if (!selected || selected.state !== 'ready' || searching || !query.trim() || !method) return;
    searchController.current?.abort();
    const controller = new AbortController();
    searchController.current = controller;
    setSearching(true);
    setSearchError('');
    setExportStatus('');
    setSelectedEvidence('');
    setHighlights([]);
    setResult(undefined);
    setShowHistory(false);
    setRankingView('main');
    setVisibleCount(5);
    setComparisonResults([]);
    setComparisonNotice('');
    const question = query.trim();
    const useReconstructed = assembly || reconstruct || usesReconstructedInput(method);
    const entry = { query: question, method, reconstruction: useReconstructed, assembly, assemblyPreferenceVersion: 1 };
    setQueryHistory(current => [entry, ...current.filter(item => item.query !== question || item.method !== method
      || item.reconstruction !== useReconstructed || Boolean(item.assembly) !== assembly)].slice(0, 20));
    try {
      const response = await api.search(selected.id, question, method, useReconstructed, assembly, controller.signal);
      if (controller.signal.aborted) return;
      setResult(response);
      if (compareMode && advanced) {
        const contenders = (health?.methods ?? [])
          .filter(item => item.available && item.id !== method && !(item.id === 'qwen' && response.qwen_results))
          .map(item => item.id);
        const failures: string[] = [];
        for (const candidate of contenders) {
          setComparisonProgress(`Running ${methodLabel(candidate)}…`);
          try {
            const compared = await api.search(selected.id, question, candidate, useReconstructed, assembly, controller.signal);
            if (controller.signal.aborted) return;
            setComparisonResults(current => [...current, compared]);
          } catch {
            if (controller.signal.aborted) return;
            failures.push(methodLabel(candidate));
          }
        }
        if (failures.length) setComparisonNotice(`Unavailable for this query: ${failures.join(', ')}`);
      }
    } catch (error) {
      if (!controller.signal.aborted) setSearchError(errorMessage(error));
    } finally {
      if (!controller.signal.aborted) {
        setSearching(false);
        setComparisonProgress('');
      }
    }
  }

  async function exportEvidence(format: 'md' | 'json') {
    if (!selected || !result) return;
    setExportStatus('Exporting…');
    try {
      await api.exportEvidence(selected.id, format, {
        ...displayedResult!,
        method: displayedMethod!,
        results: visibleResults,
      });
      setExportStatus('Evidence exported');
    } catch (error) {
      setExportStatus(errorMessage(error));
    }
  }

  function resetPreferences() {
    clearSearch();
    setPreferences(defaultPreferences);
    setMethod(health?.default_method ?? '');
    setReconstruct(false);
    setAssembly(false);
    setAdvanced(false);
    setCompareMode(false);
    setQueryHistory([]);
    setQuery('');
  }

  const chooseFile = () => inputRef.current?.click();
  const displayedResult = comparisonResults.find(item => item.method === rankingView) ?? result;
  const model = displayedResult?.model ?? health?.model;
  const localEmbeddingNotice = typeof health?.model === 'object' && health.model !== null
    && 'embedding_notice' in health.model && typeof health.model.embedding_notice === 'string'
    ? health.model.embedding_notice : '';
  const showingQwen = Boolean(result?.qwen_results && rankingView === 'qwen');
  const hybridNotice = typeof health?.model === 'object' && health.model !== null
    && 'hybrid_notice' in health.model && typeof health.model.hybrid_notice === 'string'
    ? health.model.hybrid_notice : '';
  const rankedResults = (showingQwen ? result?.qwen_results : displayedResult?.results) ?? [];
  const visibleResults = rankedResults.slice(0, visibleCount);
  const answer = showingQwen ? undefined : displayedResult?.answer;
  useEffect(() => {
    // A long question or expanded settings can push the new answer below the
    // visible pane. Keep the editor in reach when the answer already fits.
    const pane = inspectionScroll.current;
    const panel = pane?.querySelector('.answer-panel');
    if (!pane || !panel) return;
    const bounds = pane.getBoundingClientRect();
    const start = panel.getBoundingClientRect().top - bounds.top - 8;
    const bottom = (panel.querySelector('.answer-list') ?? panel).getBoundingClientRect().bottom;
    if (start < 0 || bottom > bounds.bottom - 12) {
      pane.scrollTop += Math.min(start, Math.max(0, bottom - bounds.bottom + 12));
    }
  }, [displayedResult, showingQwen]);
  function changeRankingView(view: string) {
    setRankingView(view);
    setSelectedEvidence('');
    setHighlights([]);
    setVisibleCount(5);
    setExportStatus('');
  }
  const displayedMethod = showingQwen ? 'qwen' : displayedResult?.method;
  const activeMethodLabel = displayedMethod ? methodOptionLabel(displayedMethod, displayedMethod === health?.default_method,
    health?.methods.find(item => item.id === displayedMethod)?.label) : '';
  const canSearch = selected?.state === 'ready' && Boolean(method);
  const quickMethod = health?.default_method;
  function chooseReadingMode(next: string) {
    clearSearch();
    setMethod(next);
    setCompareMode(false);
  }
  const leftMax = Math.max(184, Math.min(380, windowWidth - 450 - Math.min(preferences.rightWidth, Math.round(windowWidth * .32))));
  const leftWidth = bounded(preferences.leftWidth, 184, leftMax);
  const rightMax = Math.max(304, Math.min(680, windowWidth - leftWidth - 450));
  const rightWidth = bounded(preferences.rightWidth, 304, rightMax);
  const paneStyles = {'--library-width': `${leftWidth}px`, '--inspection-width': `${rightWidth}px`} as CSSProperties;
  const methodGroups = ['Baselines', 'Learned ranking', 'PDF policy', 'Joint reranking · experimental'].map(group =>
    [group, health?.methods.filter(option => methodGroup(option.id) === group) ?? []] as const);

  // Merge live details for installations that still serve the basic document list shape.
  const librarySelected = selected && {
    ...selected,
    parser: selected.parser ?? loaded?.parser,
    page_count: selected.page_count ?? loaded?.pages?.length,
    formula_count: selected.formula_count ?? (loaded?.blocks ? formulas.length : null),
    table_count: selected.table_count ?? (loaded?.blocks ? tables.length : null),
  };

  return <div className="app-shell">
    <header className="topbar">
      <div className="brand"><span className="brand-emblem"><BookOpen size={19} strokeWidth={1.9} /></span><span>PaperLens</span></div>
      <nav className="workspace-nav" aria-label="Workspace">
        {health?.research && <button onClick={() => window.location.assign('/research/')}><ArrowUpRight size={15} /> <span>Research</span></button>}
        <button aria-pressed={workspaceView === 'reader'} onClick={() => setWorkspaceView('reader')}><BookOpen size={15} /> <span>Workbench</span></button>
        <button aria-pressed={workspaceView === 'laboratory'} onClick={() => setWorkspaceView('laboratory')}><FlaskConical size={15} /> <span>Model laboratory</span></button>
      </nav>
      <span className={`local-indicator${connectionError ? ' disconnected' : ''}`}><i />{connectionError ? 'Local server unavailable' : health ? 'Local workspace' : 'Connecting locally'}</span>
      <button className="icon-button theme-toggle" aria-label={preferences.theme === 'light' ? 'Use dark theme' : 'Use light theme'}
        title={preferences.theme === 'light' ? 'Use dark theme' : 'Use light theme'}
        onClick={() => setPreferences(current => ({ ...current, theme: current.theme === 'light' ? 'dark' : 'light' }))}>
        {preferences.theme === 'light' ? <Moon size={17} /> : <Sun size={17} />}
      </button>
      <details className="workspace-settings"><summary className="icon-button" aria-label="Workspace settings" title="Workspace settings"><Settings2 size={17} /></summary>
        <button className="button compact" onClick={event => {
          resetPreferences();
          event.currentTarget.closest('details')?.removeAttribute('open');
        }}>Reset workspace preferences</button>
      </details>
    </header>

    <nav className="compact-nav" aria-label="Workbench panes" hidden={workspaceView !== 'reader'}>
      <button aria-pressed={compactView === 'library'} onClick={() => setCompactView('library')}><PanelLeft size={15} /> Library</button>
      <button aria-pressed={compactView === 'reader'} onClick={() => setCompactView('reader')}><BookOpen size={15} /> Reader</button>
      <button aria-pressed={compactView === 'tools'} onClick={() => setCompactView('tools')}><PanelRight size={15} /> Research tools</button>
    </nav>

    {workspaceView === 'laboratory' && <main className="laboratory-workspace"><ModelLaboratory onOpenDemo={sample?.available
      ? () => { setWorkspaceView('reader'); void loadSample(); } : undefined} /></main>}
    <div className="workspace" style={paneStyles} data-active-pane={compactView} hidden={workspaceView !== 'reader'}>
      <LibraryPanel documents={documents} selected={librarySelected} recent={preferences.recent}
        sample={sample} sections={sections} blocks={loaded?.blocks ?? []} uploading={uploading} uploadError={uploadError}
        notification={notification} connectionError={connectionError} actionPending={libraryAction}
        inputRef={inputRef} onUpload={file => {void upload(file);}}
        onSelect={id => { setSelectedId(id); setCompactView('reader'); setNotification(''); }}
        onSample={() => {void loadSample();}} onRename={rename} onRemove={remove}
        onRetry={() => {void retry();}} onReconnect={() => {void connect();}} onLocate={locate} />

      <PaneHandle side="left" width={leftWidth} max={leftMax}
        onResize={width => setPreferences(current => ({ ...current, leftWidth: width }))} />

      <main className="reader" aria-label="PDF reader">
        <PdfViewer document={selected} page={page} onPage={setPage} highlights={highlights} blocks={loaded?.blocks ?? []}
          showBoxes={preferences.showBoxes} onToggleBoxes={() => setPreferences(current => ({ ...current, showBoxes: !current.showBoxes }))}
          onUpload={chooseFile} uploading={uploading} selectingRegion={selectingRegion}
          onCancelSelection={() => { setSelectingRegion(false); setCompactView('tools'); }}
          onRegionSelected={region => { setAnnotationRegion(region); setSelectingRegion(false); setCompactView('tools'); }} />
      </main>

      <PaneHandle side="right" width={rightWidth} max={rightMax}
        onResize={width => setPreferences(current => ({ ...current, rightWidth: width }))} />

      <aside className="inspection" aria-label="Research tools">
        <div className="inspection-tabs" aria-label="Research tools">
          <button aria-pressed={tab === 'evidence'} onClick={() => setTab('evidence')}>Evidence</button>
          <button aria-pressed={tab === 'formulas'} onClick={() => setTab('formulas')}>Formulas{formulas.length > 0 && <span>{formulas.length}</span>}</button>
          <button aria-pressed={tab === 'tables'} onClick={() => setTab('tables')}>Tables{tables.length > 0 && <span>{tables.length}</span>}</button>
          <button aria-pressed={tab === 'annotations'} onClick={() => setTab('annotations')}>Annotations</button>
        </div>
        <div className="inspection-scroll" ref={inspectionScroll}>
          {detailError && <p className="notice error" role="alert">{detailError}</p>}
          {selected?.state === 'failed' && <section className="parse-state">
            <h3>Parsing failed</h3>
            <p className="notice error" role="alert">{selected.error ?? loaded?.error ?? 'The parser returned an error.'}</p>
            <button className="button" disabled={libraryAction} onClick={retry}><RefreshCw size={14} /> Retry parsing</button>
          </section>}
          {(selected?.state === 'queued' || selected?.state === 'parsing') && <section className="parse-state" role="status">
            <StatusPill state={selected.state} />
            <p>{selected.state === 'queued' ? 'Waiting for the local parser.' : 'Extracting content with the local parser.'}</p>
          </section>}
          {tab === 'evidence' && <>
            <div className="search-section">
              <div className="section-heading"><h1>Find evidence</h1>
                <button className="icon-button" title="Search history" aria-label="Search history" aria-pressed={showHistory}
                  onClick={() => setShowHistory(value => !value)}><History size={17} /></button>
              </div>
              {showHistory && <div className="query-history">
                <div className="results-heading"><b>Recent questions</b>
                  {!!queryHistory.length && <button className="text-button" onClick={() => setQueryHistory([])}>Clear</button>}
                </div>
                {!queryHistory.length && <p>No recent searches.</p>}
                {queryHistory.map((entry, index) => <button key={`${entry.method}-${index}`}
                  onClick={() => {
                    clearSearch();
                    setQuery(entry.query);
                    if (health?.methods.some(item => item.id === entry.method && item.available)) setMethod(entry.method);
                    setReconstruct(entry.reconstruction);
                    setAssembly(entry.assembly === true);
                    setShowHistory(false);
                  }}>
                  <span>{entry.query}</span><small>{methodLabel(entry.method)}{entry.assembly && ' · Linked evidence'}</small>
                </button>)}
              </div>}
              <form onSubmit={event => { event.preventDefault(); void search(); }}>
                <textarea id="question" aria-label="Question" value={query} maxLength={500} rows={2} placeholder="Ask a question about this paper…"
                  disabled={!canSearch} onChange={event => { clearSearch(); setQuery(event.target.value); }}
                  onKeyDown={event => {
                    if (event.key === 'Enter' && !event.nativeEvent.isComposing && (event.ctrlKey || event.metaKey)) {
                      event.preventDefault();
                      void search();
                    }
                  }} />
                <div className="reading-actions">
                  <div role="group" aria-label="Reading mode" className="reading-modes">
                    <button type="button" aria-pressed={method === quickMethod}
                      disabled={!health?.methods.some(item => item.id === quickMethod && item.available)}
                      title="Search with the stable local ranking model" onClick={() => quickMethod && chooseReadingMode(quickMethod)}>Quick</button>
                    <button type="button" aria-pressed={method === 'paperrank-hybrid'}
                      disabled={!health?.methods.some(item => item.id === 'paperrank-hybrid' && item.available)}
                      title="Rerank candidate evidence using the local cross-encoder" onClick={() => chooseReadingMode('paperrank-hybrid')}>Precision</button>
                  </div>
                  <button className="button primary" type="submit" disabled={!canSearch || !query.trim() || searching}>
                    {searching ? <LoaderCircle className="spinner" size={15} /> : <Search size={15} />} {searching ? 'Searching…' : 'Search'}
                  </button>
                </div>
                {method && <small className="muted" data-testid="reading-config">
                  {methodOptionLabel(method, method === health?.default_method, health?.methods.find(item => item.id === method)?.label)}
                  {assembly ? ' · Linked evidence on' : ' · Linked evidence off'}
                </small>}
                <button type="button" className="text-button analysis-toggle" aria-expanded={advanced} aria-controls="ranking-settings"
                  onClick={() => { setAdvanced(value => !value); setRankingView('main'); }}>
                  <Settings2 size={13} /> Advanced analysis
                </button>
                <div id="ranking-settings" className="ranking-settings" hidden={!advanced}>
                  <label className="reconstruction-option">
                    <input type="checkbox" checked={assembly} disabled={!canSearch}
                      onChange={event => { clearSearch(); setAssembly(event.target.checked); }} />
                    <span>Assemble linked evidence <small>(experimental)</small></span>
                  </label>
                  <label htmlFor="method">Ranking method</label>
                  <select id="method" value={method} disabled={!health?.methods.length}
                    onChange={event => { clearSearch(); setMethod(event.target.value); }}>
                    {!method && <option value="">Unavailable</option>}
                    {methodGroups.map(([group, options]) => options.length > 0 && <optgroup key={group} label={group}>
                      {options.map(option => <option key={option.id} value={option.id} disabled={!option.available}>
                        {methodOptionLabel(option.id, option.id === health?.default_method, option.label)}
                      </option>)}
                    </optgroup>)}
                  </select>
                  <label className="reconstruction-option">
                    <input type="checkbox" checked={assembly || reconstruct || usesReconstructedInput(method)}
                      disabled={!canSearch || assembly || usesReconstructedInput(method)}
                      onChange={event => { clearSearch(); setReconstruct(event.target.checked); }} />
                    <span>Reconstruct PDF paragraphs</span>
                  </label>
                  <label className="reconstruction-option">
                    <input type="checkbox" checked={compareMode} disabled={!canSearch || searching}
                      onChange={event => setCompareMode(event.target.checked)} />
                    <span>Compare available models</span>
                  </label>
                </div>
              </form>
              {comparisonProgress && <p className="small muted" role="status">{comparisonProgress}</p>}
              {comparisonNotice && <p className="notice">{comparisonNotice}</p>}
              {localEmbeddingNotice && <p className="notice">{localEmbeddingNotice}</p>}
              {hybridNotice && <p className="small muted">{hybridNotice}</p>}
              {!method && selected?.state === 'ready' && <p className="notice">No ranking method is available.</p>}
              {searchError && <p className="notice error" role="alert">{searchError}</p>}
            </div>
            {result && !showingQwen && <AnswerPanel key={`${selectedId}-${displayedMethod}-${result.query}`}
              answer={answer} passages={rankedResults} documentName={selected?.name ?? ''} onLocate={locate} />}
            {result && <section className="evidence-section">
              <div className="results-heading"><h2>{visibleResults.length} of {rankedResults.length} passages</h2><span>{activeMethodLabel}</span></div>
              {advanced && displayedResult?.reconstruction && (
                <p className="candidate-profile" data-testid="candidate-profile">
                  {displayedResult.reconstruction.mode === 'raw' ? 'Original PDF segments' :
                    displayedResult.reconstruction.mode === 'context' ? 'Reconstructed passages with context' : 'Reconstructed passages'}
                  {' · '}{displayedResult.reconstruction.candidate_count} candidates
                  {displayedResult.shortlist_count != null && ` · ${displayedResult.shortlist_count} jointly scored`}
                  {displayedResult.reconstruction.mode !== 'raw' && ` · ${displayedResult.reconstruction.raw_count} original`}
                  {displayedResult.reconstruction.assembly && displayedResult.reconstruction.assembly !== 'off'
                    && ` · Linked evidence ${displayedResult.reconstruction.assembly.replaceAll('_', ' ')}`}
                  {displayedResult.cache_hit === true && ' · Cached result'}
                </p>
              )}
              {advanced && (result.qwen_results || comparisonResults.length > 0) && <div className="rank-views" role="group" aria-label="Compare rankings">
                <button className="button compact" aria-pressed={rankingView === 'main'} onClick={() => changeRankingView('main')}>{methodLabel(result.method)}</button>
                {result.qwen_results && <button className="button compact" aria-pressed={showingQwen} onClick={() => changeRankingView('qwen')}>Qwen baseline</button>}
                {comparisonResults.map(item => <button className="button compact" key={item.method}
                  aria-pressed={rankingView === item.method} onClick={() => changeRankingView(item.method)}>{methodLabel(item.method)}</button>)}
              </div>}
              {advanced && comparisonResults.some(item => item.reconstruction?.mode !== result.reconstruction?.mode)
                && <p className="small muted comparison-note">Some methods use different candidate profiles. See the profile above each ranking.</p>}
              {visibleResults.map((passage, index) => {
                const sourcePages = [...new Set(passage.sources.map(source => source.page_index + 1))];
                const comparison = passage.comparison;
                const blockCount = passage.original_parts?.length ?? passage.sources.length;
                return <div key={passage.paragraph_id} className="evidence-item">
                  <button className={`evidence-card${selectedEvidence === passage.paragraph_id ? ' active' : ''}`}
                  aria-pressed={selectedEvidence === passage.paragraph_id} onClick={() => locate(passage.sources, passage.paragraph_id)}
                  disabled={!sourcePages.length} data-testid="evidence-result" data-paragraph-id={passage.paragraph_id}>
                  <span className="evidence-meta">
                    <span className="result-index">{String(index + 1).padStart(2, '0')}</span>
                    <b>{passage.section_path?.join(' › ') || 'Paper text'}</b>
                    {advanced && <span className="ranking-score" title={showingQwen ? 'Qwen cosine' : 'Final ranking score'}>{passage.score.toFixed(3)}</span>}
                  </span>
                  {advanced && comparison && <span className="rank-comparison" data-testid="ranking-comparison">
                    <span>Qwen #{comparison.qwen_rank} → V2 #{comparison.v2_rank}</span>
                    <span>Cosine {comparison.qwen_cosine.toFixed(5)} · Residual {comparison.residual >= 0 ? '+' : ''}{comparison.residual.toFixed(5)}
                      {showingQwen ? ` · V2 final ${(comparison.qwen_cosine + comparison.residual).toFixed(5)}`
                        : ` · Final ${passage.score.toFixed(5)}`}
                    </span>
                  </span>}
                  {advanced && passage.retrieval && <span className="rank-comparison" data-testid="hybrid-trace">
                    <span>BM25 #{passage.retrieval.bm25_rank} · {displayedMethod === 'paperrank-hybrid' ? 'PaperRank V2-B' : 'Qwen'} #{passage.retrieval.semantic_rank}</span>
                    <span>Fusion #{passage.retrieval.fusion_rank} → Final #{passage.retrieval.final_rank} · Yes−no logit {passage.retrieval.reranker_score.toFixed(3)}</span>
                  </span>}
                  <span className="evidence-text"><MarkedPassage text={passage.text}
                    items={answer?.items.filter(item => item.paragraph_id === passage.paragraph_id) ?? []} /></span>
                  <span className="evidence-source">{sourcePages.length ? <>{sourcePages.length > 1 ? 'Pages' : 'Page'} {sourcePages.join(', ')} <ArrowUpRight size={13} /></> : 'Source unavailable'}
                    {Boolean(passage.assembly_group_id) && <small> · {blockCount} source {blockCount === 1 ? 'block' : 'blocks'}</small>}
                  </span>
                  </button>
                  {sourcePages.length > 1 && <div className="source-page-links" aria-label="Source pages">
                    {sourcePages.map(sourcePage =>
                      <button type="button" key={sourcePage} className="text-button"
                        onClick={() => locate(passage.sources, passage.paragraph_id, sourcePage - 1)}>Page {sourcePage} <ArrowUpRight size={11} /></button>
                    )}
                  </div>}
                  {passage.assembly_group_id && (passage.assembly_part_count ?? 0) > 1 && displayedResult?.reconstruction &&
                    <LinkedEvidence key={`${selectedId}-${displayedResult.reconstruction.mode}-${passage.assembly_group_id}`}
                      documentId={selectedId} groupId={passage.assembly_group_id} count={passage.assembly_part_count!}
                      profile={displayedResult.reconstruction.mode} passageId={passage.paragraph_id}
                      onLocate={(sources, pageIndex) => locate(sources, passage.paragraph_id, pageIndex)} />}
                  {Boolean(passage.original_parts?.length) && (
                    <details className="original-fragments">
                      <summary>Original PDF fragments ({passage.original_parts!.length})</summary>
                      {advanced && <p className="fragment-rules">{[...(passage.reconstruction_rules ?? []), ...(passage.assembly_rules ?? [])]
                        .map(rule => rule.replaceAll('_', ' ')).join(' · ')}</p>}
                      {passage.original_parts!.map((part, i) => (
                        <div className="original-fragment" key={`${part.block_id}-${i}`}>
                          {part.source && <button type="button" className="text-button"
                            onClick={() => { if (part.source) locate([part.source], passage.paragraph_id); }}>
                            {part.role && <span className="fragment-role">{part.role.replaceAll('_', ' ')} · </span>}
                            Page {part.source.page_index + 1} <ArrowUpRight size={11} />
                          </button>}
                          <p>{part.text}</p>
                          {(part.role === 'formula' || part.role === 'equation') && <RenderedFormula latex={part.text} />}
                        </div>
                      ))}
                    </details>
                  )}
                </div>;
              })}
              {visibleCount < rankedResults.length && <button type="button" className="button compact"
                onClick={() => { setVisibleCount(count => count + 5); setExportStatus(''); }}>Show more evidence</button>}
              {visibleResults.length ? <div className="export-actions">
                <small>Export {visibleResults.length} shown</small>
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
            {advanced && (displayedResult?.serving || model != null) && <SearchDetails result={displayedResult} model={model} sharedQwen={showingQwen} />}
          </>}
          {tab === 'formulas' && <section className="content-section">
            <h1>Formulas</h1>
            {selected?.state === 'ready' && loaded
              ? <FormulaList key={selectedId} formulas={formulas} blocks={loaded.blocks ?? []} onLocate={locate} />
              : <p className="muted">Formula extraction appears after a paper is parsed.</p>}
          </section>}
          {tab === 'tables' && <section className="content-section">
            <h1>Tables</h1>
            {selected?.state === 'ready' && loaded
              ? <TableList key={selectedId} documentId={selectedId} tables={tables} onLocate={locate} />
              : <p className="muted">Extracted tables appear after a paper is parsed.</p>}
          </section>}
          {tab === 'annotations' && <AnnotationPanel key={selectedId} document={selected} methods={health?.methods ?? []}
            method={method} reconstruction={reconstruct || usesReconstructedInput(method)} assembly={assembly} region={annotationRegion}
            onRequestSelection={() => { setAnnotationRegion(undefined); setSelectingRegion(true); setCompactView('reader'); }}
            onLocate={locate} evidenceSources={highlights.filter(source => source.bbox)} />}
        </div>
      </aside>
    </div>
  </div>;
}

function SearchDetails({ result, model, sharedQwen }: { result?: SearchResponse; model: unknown; sharedQwen: boolean }) {
  const milliseconds = (value?: number) => value == null ? undefined : `${value.toFixed(2)} ms`;
  const serving = result?.serving;
  const populated = typeof result?.cache_hit === 'boolean' || serving;
  const values: [string, string | number | undefined | null][] = [
    [sharedQwen ? 'Shared request method' : 'Method', serving?.method && methodOptionLabel(serving.method, false)],
    ['Checkpoint', serving?.checkpoint],
    ['Checkpoint SHA-256', serving?.weights_sha256],
    ['Embedding revision', serving?.embedding_revision],
    ['Feature pipeline', serving?.feature_pipeline],
    ['Joint reranker revision', serving?.reranker?.revision],
    ['Candidate budget', serving?.budget],
    ['Reranking instruction', serving?.instruction],
    ['Candidate profile', serving?.candidate_profile],
    ['Parser profile', serving?.parser_profile],
    ['Features', serving?.feature_count],
    ['Residual α', serving?.residual_alpha],
    ['Result cache', typeof result?.cache_hit === 'boolean' ? (result.cache_hit ? 'Hit' : 'Miss') : undefined],
    ['Request time', milliseconds(typeof result?.timing_ms === 'number' ? result.timing_ms : undefined)],
    ['Retrieval and reranking', milliseconds(result?.stages_ms?.retrieval)],
    ['Answer extraction', milliseconds(result?.stages_ms?.answer)],
    ['Cache lookup', milliseconds(result?.stages_ms?.cache_lookup)],
  ];
  return <details className="model-details">
    <summary>Model details</summary>
    {populated && <dl className="serving-details" data-testid="serving-details">
      {values.filter(([, value]) => value != null).map(([label, value]) =>
        <div key={label}><dt>{label}</dt><dd>{value}</dd></div>)}
    </dl>}
    {serving?.network && <details><summary>Network configuration</summary><pre>{JSON.stringify(serving.network, null, 2)}</pre></details>}
    {model != null && <details><summary>Model metadata</summary><pre>{typeof model === 'string' ? model : JSON.stringify(model, null, 2)}</pre></details>}
  </details>;
}
