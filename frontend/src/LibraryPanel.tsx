import { useRef, useState, type ChangeEvent } from 'react';
import {
  ArrowUpRight, BookOpen, ChevronRight, FileText, FolderOpen, Layers, ListTree, LoaderCircle,
  PencilLine, RefreshCw, Search, Trash2, Upload,
} from 'lucide-react';
import type { DocumentBlock, DocumentSummary, Location, SampleInfo } from './types.ts';

const stateLabels = { ready: 'Ready', queued: 'Queued', parsing: 'Parsing', failed: 'Failed' };
type Section = [id: string, content: {name: string; sources: Location[]}];
const category = {
  text: 'Text',
  heading: 'Headings',
  formula: 'Formulas',
  table: 'Tables',
  figure: 'Figures',
} as const;

function contentType(block: DocumentBlock): keyof typeof category | undefined {
  if (block.type === 'image' || block.type === 'chart') return 'figure';
  if (block.type === 'equation') return 'formula';
  if (block.type === 'text' || block.type === 'list' || block.type === 'ref_text') return 'text';
  if (block.type === 'heading' || block.type === 'formula' || block.type === 'table') return block.type;
  return undefined;
}

function contentLabel(block: DocumentBlock) {
  const caption = Array.isArray(block.caption) ? block.caption.join(' ') : block.caption;
  return caption || block.text || block.latex || category[contentType(block)!];
}

export function StatusPill({ state }: { state: DocumentSummary['state'] }) {
  return <span className={`status-pill ${state}`}>
    {state === 'parsing' ? <LoaderCircle size={11} className="spinner" /> : <i />}
    {stateLabels[state]}
  </span>;
}

type Props = {
  documents: DocumentSummary[];
  selected?: DocumentSummary;
  sample?: SampleInfo;
  sections: Section[];
  blocks: DocumentBlock[];
  recent: string[];
  uploading: boolean;
  uploadError: string;
  connectionError: string;
  notification: string;
  actionPending: boolean;
  inputRef: React.RefObject<HTMLInputElement | null>;
  onUpload: (file: File) => void;
  onSelect: (id: string) => void;
  onSample: () => void;
  onRename: (id: string, name: string) => Promise<boolean>;
  onRemove: (id: string) => Promise<boolean>;
  onRetry: () => void;
  onReconnect: () => void;
  onLocate: (locations: Location[]) => void;
};

export function LibraryPanel({
  documents, selected, sample, sections, blocks, recent, uploading, uploadError, connectionError,
  notification, actionPending, inputRef, onUpload, onSelect, onSample, onRename,
  onRemove, onRetry, onReconnect, onLocate,
}: Props) {
  const [filter, setFilter] = useState('');
  const [scope, setScope] = useState<'all' | 'recent' | DocumentSummary['state']>('all');
  const [browse, setBrowse] = useState(false);
  const [elementType, setElementType] = useState<keyof typeof category>('text');
  const [dragging, setDragging] = useState(false);
  const dragDepth = useRef(0);
  const query = filter.trim().toLowerCase();
  const recentIndex = recent.reduce((index, id, position) => index.set(id, position), new Map<string, number>());
  const visible = documents.filter(item => item.name.toLowerCase().includes(query)
    && (scope === 'all' || (scope === 'recent' ? recentIndex.has(item.id) || item.last_opened_at : item.state === scope)));
  if (scope === 'recent') visible.sort((left, right) =>
    (recentIndex.get(left.id) ?? Number.MAX_SAFE_INTEGER) - (recentIndex.get(right.id) ?? Number.MAX_SAFE_INTEGER)
    || (right.last_opened_at ?? '').localeCompare(left.last_opened_at ?? ''));
  const elements = browse ? blocks.filter(block => contentType(block) === elementType) : [];

  function changeFile(event: ChangeEvent<HTMLInputElement>) {
    const file = event.target.files?.[0];
    if (file) onUpload(file);
    event.target.value = '';
  }

  return <aside className="library" id="library-panel" aria-label="Library">
    <div className="library-head">
      <h2><FolderOpen size={17} /> Library</h2>
      <span className="count">{documents.length}</span>
    </div>
    <input type="file" accept=".pdf,application/pdf" aria-label="Select PDF file" ref={inputRef}
      className="visually-hidden" onChange={changeFile} />
    <div className={`import-zone${dragging ? ' drag-active' : ''}`}
      onDragEnter={event => {
        if (!event.dataTransfer.types.includes('Files')) return;
        event.preventDefault();
        dragDepth.current++;
        setDragging(true);
      }}
      onDragOver={event => {
        if (event.dataTransfer.types.includes('Files')) {
          event.preventDefault();
          event.dataTransfer.dropEffect = 'copy';
        }
      }}
      onDragLeave={() => {
        dragDepth.current = Math.max(0, dragDepth.current - 1);
        if (!dragDepth.current) setDragging(false);
      }}
      onDrop={event => {
        event.preventDefault();
        dragDepth.current = 0;
        setDragging(false);
        const file = event.dataTransfer.files[0];
        if (file) onUpload(file);
      }}>
      <button className="button upload-library" onClick={() => inputRef.current?.click()} disabled={uploading}>
        {uploading ? <LoaderCircle size={15} className="spinner" /> : <Upload size={15} />} {uploading ? 'Importing…' : 'Import PDF'}
      </button>
      <span>Drop a PDF here</span>
    </div>
    {sample?.available && <button className="text-button sample-action" onClick={onSample} disabled={actionPending || uploading}
      title={sample.source_url ?? undefined}><BookOpen size={14} /> Open public sample <ArrowUpRight size={12} /></button>}
    {uploadError && <p className="notice error" role="alert">{uploadError}</p>}
    {notification && <p className="small library-feedback" role="status">{notification}</p>}
    {!!documents.length && <div className="library-filters">
      <label className="search-field"><Search size={14} /><input aria-label="Filter papers" placeholder="Filter papers" value={filter} onChange={event => setFilter(event.target.value)} /></label>
      <select aria-label="Library status" value={scope} onChange={event => setScope(event.target.value as typeof scope)}>
        <option value="all">All papers</option>
        <option value="recent">Recently opened</option>
        {Object.entries(stateLabels).map(([status, label]) =>
          <option value={status} key={status}>{label} ({documents.filter(item => item.state === status).length})</option>)}
      </select>
    </div>}
    {!visible.length && <p className="library-placeholder">{documents.length ? 'No matching papers.' : 'Imported papers appear here.'}</p>}
    <nav className="document-list" aria-label="Imported papers">
      {visible.map(item => <button className={`document-entry${item.id === selected?.id ? ' active' : ''}`}
        key={item.id} title={item.name} aria-current={item.id === selected?.id ? true : undefined} onClick={() => onSelect(item.id)}>
        <FileText size={17} />
        <span className="document-entry-main">
          <b>{item.name}</b>
          <span className="document-flags"><StatusPill state={item.state} />{item.sample && <small>Sample</small>}</span>
        </span>
        <ChevronRight size={14} className="entry-caret" />
      </button>)}
    </nav>
    {selected && <DocumentActions key={selected.id} selected={selected} pending={actionPending}
      onRename={onRename} onRemove={onRemove} onRetry={onRetry} />}
    {selected?.state === 'ready' && (sections.length > 0 || blocks.length > 0) && <div className="outline">
      <div className="outline-heading">
        <h2>{browse ? <Layers size={15} /> : <ListTree size={15} />} {browse ? 'Elements' : 'Outline'}</h2>
        <button className="text-button" type="button" onClick={() => setBrowse(value => !value)}>{browse ? 'Show outline' : 'Browse elements'}</button>
      </div>
      {browse ? <>
        <select aria-label="Document element type" value={elementType} onChange={event => setElementType(event.target.value as typeof elementType)}>
          {Object.entries(category).map(([key, label]) => <option value={key} key={key}>
            {label} ({blocks.filter(block => contentType(block) === key).length})
          </option>)}
        </select>
        <nav aria-label="Document elements">
          {elements.map(block => <button key={block.block_id} title={contentLabel(block)} onClick={() => onLocate([block.location])}>
            <span>{contentLabel(block)}</span><span>{block.location.page_index + 1}</span>
          </button>)}
          {!elements.length && <p className="library-placeholder">No elements of this type.</p>}
        </nav>
      </> : <nav aria-label="Paper outline">
        {sections.map(([id, section]) => <button key={id} title={section.name} onClick={() => onLocate(section.sources)}>
          <span>{section.name}</span><span>{section.sources[0].page_index + 1}</span>
        </button>)}
      </nav>}
    </div>}
    {connectionError && <div className="library-error">
      <p className="notice error" role="alert">{connectionError}</p>
      <button className="button compact" onClick={onReconnect}><RefreshCw size={13} /> Reconnect</button>
    </div>}
    {selected?.parser?.name && <ParserDetails document={selected} />}
  </aside>;
}

function ParserDetails({document}: {document: DocumentSummary}) {
  const parser = document.parser!;
  const seconds = document.elapsed_seconds ?? parser.seconds;
  const count = document.page_count ?? (Array.isArray(parser.pages) ? parser.pages.length : parser.pages);
  const counts = [
    [count, 'pages'], [document.formula_count, 'formulas'],
    [document.table_count, 'tables'], [document.image_count, 'images'],
  ].filter(([value]) => typeof value === 'number').map(([value, label]) => `${value} ${label}`);
  return <div className="parser-info">
    <b>{[parser.name, parser.version].filter(Boolean).join(' ')} {document.cached && <small>· Cached</small>}</b>
    <span>{[parser.tier, parser.device, typeof seconds === 'number' && `${seconds.toFixed(1)} s`].filter(Boolean).join(' · ')}</span>
    {!!counts.length && <span>{counts.join(' · ')}</span>}
  </div>;
}

function DocumentActions({ selected, pending, onRename, onRemove, onRetry }: Pick<Props, 'onRename' | 'onRemove' | 'onRetry'> & {
  selected: DocumentSummary;
  pending: boolean;
}) {
  const [action, setAction] = useState<'rename' | 'remove'>();
  const [name, setName] = useState(selected.name);
  const canRemove = selected.state !== 'parsing' && selected.state !== 'queued';
  return <div className="selected-actions">
    {!action && <div className="table-actions">
      {selected.state === 'failed' && <button className="button compact" disabled={pending} onClick={onRetry}><RefreshCw size={13} /> Retry</button>}
      <button className="button compact" disabled={pending} onClick={() => {setName(selected.name);setAction('rename');}}><PencilLine size={13} /> Rename</button>
      <button className="button compact" disabled={pending || !canRemove} onClick={() => setAction('remove')}><Trash2 size={13} /> Remove</button>
    </div>}
    {action === 'rename' && <form onSubmit={async event => {
      event.preventDefault();
      if (await onRename(selected.id, name.trim())) setAction(undefined);
    }}>
      <label className="small" htmlFor="rename-paper">Document name</label>
      <input id="rename-paper" autoFocus value={name} maxLength={200} required onChange={event => setName(event.target.value)} />
      <div className="table-actions">
        <button className="button compact primary" type="submit" disabled={!name.trim() || pending}>Save name</button>
        <button className="button compact" type="button" onClick={() => setAction(undefined)}>Cancel</button>
      </div>
    </form>}
    {action === 'remove' && <div>
      <p className="small">Remove this entry from the library? Its local cache can be reused on import.</p>
      <div className="table-actions">
        <button className="button compact" disabled={pending} onClick={async () => {
          if (await onRemove(selected.id)) setAction(undefined);
        }}>Remove paper</button>
        <button className="button compact" onClick={() => setAction(undefined)}>Cancel</button>
      </div>
    </div>}
  </div>;
}
