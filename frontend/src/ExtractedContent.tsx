import { useEffect, useMemo, useRef, useState } from 'react';
import { ArrowUpRight, BarChart3, Copy, Download, PencilLine, Search, Table2 } from 'lucide-react';
import katex from 'katex';
import { api, errorMessage } from './api.ts';
import { chartColumns, differenceValues, flattenTable, parseManualRows } from './tableData.ts';
import type { DocumentBlock, Location, TableCell } from './types.ts';

type Locate = (locations: Location[], key?: string) => void;
const EMPTY_ROWS: TableCell[][] = [];

function LocationButton({ block, onLocate }: { block: DocumentBlock; onLocate: Locate }) {
  return <button className="text-button" onClick={() => onLocate([block.location], block.block_id)}>
    Page {block.location.page_index + 1} <ArrowUpRight size={13} />
  </button>;
}

function formulaCategory(formula: DocumentBlock) {
  if (formula.source_type === 'equation_inline') return 'Inline';
  if (formula.source_type === 'equation' || formula.type === 'equation') return 'Display';
  return 'Unspecified';
}

export function FormulaList({ formulas, blocks, onLocate }: { formulas: DocumentBlock[]; blocks: DocumentBlock[]; onLocate: Locate }) {
  const [query, setQuery] = useState('');
  const [category, setCategory] = useState('');
  const byId = useMemo(() => new Map(blocks.map((block, index) => [block.block_id, {block, index}])), [blocks]);
  if (!formulas.length) return <PanelEmpty icon="formula" message="No formulas were extracted from this paper." />;
  const search = query.trim().toLowerCase();
  const visible = formulas.flatMap(formula => {
    const kind = formulaCategory(formula);
    if (category && kind !== category) return [];
    const source = formula.source_block_id ? byId.get(formula.source_block_id)?.block : undefined;
    const ordinal = byId.get(formula.block_id)?.index ?? 0;
    const neighbor = [blocks[ordinal - 1], blocks[ordinal + 1]]
      .find(block => block?.location.page_index === formula.location.page_index && block.type.includes('text') && block.text);
    const context = source?.text || neighbor?.text;
    const haystack = [formula.latex, formula.text, ...formula.section_path, context].filter(Boolean).join(' ').toLowerCase();
    return search && !haystack.includes(search) ? [] : [{formula, kind, source, context}];
  });
  return <>
    <div className="extraction-filters">
      <label className="search-field"><Search size={14} /><input aria-label="Search formulas" placeholder="Search LaTeX or context"
        value={query} onChange={event => setQuery(event.target.value)} /></label>
      <select aria-label="Formula category" value={category} onChange={event => setCategory(event.target.value)}>
        <option value="">All categories</option>
        {[...new Set(formulas.map(formulaCategory))].map(kind => <option key={kind} value={kind}>{kind}</option>)}
      </select>
    </div>
    <div className="extract-list">
      {visible.map(({formula, kind, source, context}) =>
        <FormulaCard key={formula.block_id} formula={formula} kind={kind} source={source} context={context} onLocate={onLocate} />)}
      {!visible.length && <PanelEmpty icon="formula" message="No formulas match this filter." />}
    </div>
  </>;
}

function FormulaCard({ formula, kind, context, source, onLocate }: {
  formula: DocumentBlock;
  kind: string;
  context?: string;
  source?: DocumentBlock;
  onLocate: Locate;
}) {
  const [copyStatus, setCopyStatus] = useState('');
  const latex = formula.latex || formula.text || '';
  return <article className="extract-card">
    <div className="extract-head">
      <div className="formula-head"><span className="small muted">{kind}</span><LocationButton block={formula} onLocate={onLocate} /></div>
      <button className="text-button" disabled={!latex} onClick={async () => {
        try {
          await navigator.clipboard.writeText(latex);
          setCopyStatus('Copied LaTeX');
        } catch {
          setCopyStatus('Clipboard unavailable');
        }
      }}><Copy size={13} /> Copy LaTeX</button>
    </div>
    <RenderedFormula latex={latex} />
    {(context || formula.section_path?.length > 0) && <details className="formula-context">
      <summary>Source context</summary>
      {!!formula.section_path.length && <p className="small muted">{formula.section_path.join(' › ')}</p>}
      {context && <p>{context}</p>}
      {source?.location.bbox && <button className="text-button" onClick={() => onLocate([source.location], source.block_id)}>
        Locate containing block <ArrowUpRight size={12} />
      </button>}
    </details>}
    {copyStatus && <p className="muted small" role="status">{copyStatus}</p>}
  </article>;
}

export function RenderedFormula({ latex }: { latex: string }) {
  const host = useRef<HTMLDivElement>(null);
  const [failed, setFailed] = useState(false);
  useEffect(() => {
    if (!host.current || !latex) return;
    const node = host.current;
    const formula = latex.trim().replace(/^\$\$([\s\S]*)\$\$$|^\\\[([\s\S]*)\\\]$|^\$([^$]*)\$$/, '$1$2$3');
    try {
      katex.render(formula, node, {
        displayMode: true,
        trust: false,
        throwOnError: true,
        maxExpand: 300,
        maxSize: 12,
      });
      setFailed(false);
    } catch {
      node.replaceChildren();
      setFailed(true);
    }
    return () => node.replaceChildren();
  }, [latex]);

  return <>
    <div className="formula-render" ref={host} hidden={failed || !latex} />
    {failed && <pre className="raw-formula">{latex}</pre>}
    {!latex && <p className="muted small">LaTeX is unavailable. Open the source page to read the formula.</p>}
  </>;
}

export function TableList({ documentId, tables, onLocate }: { documentId: string; tables: DocumentBlock[]; onLocate: Locate }) {
  if (!tables.length) return <PanelEmpty icon="table" message="No tables were extracted from this paper." />;
  return <div className="extract-list">
    {tables.map((table, index) => <TableCard key={table.block_id} documentId={documentId} table={table} index={index} onLocate={onLocate} />)}
  </div>;
}

function TableCard({ documentId, table, index, onLocate }: { documentId: string; table: DocumentBlock; index: number; onLocate: Locate }) {
  const rows = table.table_rows ?? EMPTY_ROWS;
  const sourceRows = useMemo(() => flattenTable(rows), [rows]);
  const [edited, setEdited] = useState<string[][]>();
  const [editing, setEditing] = useState(false);
  const [chartColumn, setChartColumn] = useState('');
  const [categoryColumn, setCategoryColumn] = useState('auto');
  const [comparisonColumn, setComparisonColumn] = useState('');
  const [chartType, setChartType] = useState<'bar' | 'line'>('bar');
  const [viewOriginal, setViewOriginal] = useState(false);
  const [downloadState, setDownloadState] = useState('');
  const [manualEntry, setManualEntry] = useState(false);
  const [manualText, setManualText] = useState('');
  const [manualError, setManualError] = useState('');
  const currentRows = (viewOriginal ? undefined : edited) ?? sourceRows;
  const columns = useMemo(() => chartColumns(currentRows), [currentRows]);
  const selected = columns.find(column => String(column.column) === chartColumn);
  const comparable = columns.filter(column => selected?.column !== column.column && selected?.unit === column.unit);
  const compare = comparable.find(column => String(column.column) === comparisonColumn);
  const difference = selected && compare ? differenceValues(selected.values, compare.values) : undefined;
  const labels = categoryColumn === 'row' || (categoryColumn === 'auto' && selected?.column === 0) ? []
    : currentRows.slice(1).map(row => row[categoryColumn === 'auto' ? 0 : Number(categoryColumn)]);
  const caption = Array.isArray(table.caption) ? table.caption.join(' ') : table.caption;

  function editValue(rowIndex: number, columnIndex: number, value: string) {
    setEdited(currentRows.map((row, index) => index === rowIndex
      ? row.map((text, column) => column === columnIndex ? value : text)
      : row));
  }

  async function download() {
    setDownloadState('Exporting CSV…');
    try {
      await api.exportTable(documentId, table.block_id, viewOriginal ? undefined : edited);
      setDownloadState('CSV exported');
    } catch (error) {
      setDownloadState(errorMessage(error));
    }
  }

  function applyManualRows() {
    try {
      setEdited(parseManualRows(manualText));
      setViewOriginal(false);
      setManualEntry(false);
      setManualError('');
      setChartColumn('');
    } catch (error) {
      setManualError(errorMessage(error));
    }
  }

  return <article className="extract-card table-card">
    <div className="extract-head">
      <b>Table {index + 1}</b>
      <LocationButton block={table} onLocate={onLocate} />
    </div>
    {caption && <p className="table-caption">{caption}</p>}
    {!rows.length && !edited && (
      <p className="muted small">Open the source page to inspect the table. You can transcribe its cells for a chart or CSV.</p>
    )}
    {!rows.length && (
      <div className="manual-table">
        {!manualEntry && <button className="button compact" onClick={() => setManualEntry(true)}>
          <PencilLine size={13} /> {edited ? 'Replace entered cells' : 'Enter cells manually'}
        </button>}
        {manualEntry && <form onSubmit={event => { event.preventDefault(); applyManualRows(); }}>
          <label htmlFor={`manual-${table.block_id}`}>Cells transcribed from the PDF</label>
          <textarea id={`manual-${table.block_id}`} value={manualText} rows={4} onChange={event => setManualText(event.target.value)} maxLength={200_000} />
          <p className="muted small">Use tabs between cells and a new line for each row. Place the column headers first.</p>
          {manualError && <p className="notice error" role="alert">{manualError}</p>}
          <div className="table-actions">
            <button className="button compact" type="submit">Preview cells</button>
            <button className="button compact" type="button" onClick={() => { setManualEntry(false); setManualError(''); }}>Cancel</button>
          </div>
        </form>}
      </div>
    )}
    {!!currentRows.length && <>
      <div className="table-mode">
        <span className="muted small">{!edited || viewOriginal ? 'Extracted cells' : rows.length ? 'Edited cells' : 'Manually transcribed cells'}</span>
        {edited && rows.length > 0 && !editing && <button className="text-button" onClick={() => setViewOriginal(value => !value)}>
          {viewOriginal ? 'View edited cells' : 'View extracted cells'}
        </button>}
      </div>
      <div className="table-scroll">
        <table aria-label={`Extracted table ${index + 1}`}><tbody>
          {editing || (edited && !viewOriginal)
            ? currentRows.map((row, rowIndex) => <tr key={rowIndex}>{row.map((cell, columnIndex) =>
              <td key={columnIndex}>
                {editing ? <input aria-label={`Row ${rowIndex + 1}, column ${columnIndex + 1}`} value={cell}
                  onChange={event => editValue(rowIndex, columnIndex, event.target.value)} /> : cell}
              </td>,
            )}</tr>)
            : rows.map((row, rowIndex) => <tr key={rowIndex}>{row.map((cell, columnIndex) => {
              const Cell = cell.header ? 'th' : 'td';
              return <Cell key={columnIndex} rowSpan={cell.rowspan} colSpan={cell.colspan}>{cell.text}</Cell>;
            })}</tr>)}
        </tbody></table>
      </div>
      <div className="table-actions">
        <button className="button compact" onClick={() => {setViewOriginal(false);setEditing(value => !value);}}>
          <PencilLine size={13} /> {editing ? 'Done editing' : 'Edit cells'}
        </button>
        {!!edited && <button className="button compact" onClick={() => { setEdited(undefined); setEditing(false); setViewOriginal(false); }}>
          {rows.length ? 'Restore source' : 'Clear entered cells'}
        </button>}
        <button className="button compact" onClick={download}><Download size={13} /> CSV</button>
      </div>
      {downloadState && <p className="muted small" role="status">{downloadState}</p>}
      <div className="chart-maker">
        <label className="chart-control">
          <BarChart3 size={15} /> Chart column
          <select aria-label="Chart column" value={selected ? chartColumn : ''} onChange={event => {
            setChartColumn(event.target.value);
            setComparisonColumn('');
          }} disabled={!columns.length}>
            <option value="">{columns.length ? 'Choose a metric' : 'No consistent numeric column'}</option>
            {columns.map(column => <option key={column.column} value={column.column}>{column.header}{column.unit ? ` (${column.unit})` : ''}</option>)}
          </select>
        </label>
        {selected && <div className="chart-options">
          <label>Category column<select aria-label="Category column" value={categoryColumn}
            onChange={event => setCategoryColumn(event.target.value)}>
            <option value="auto">Automatic</option>
            <option value="row">Row numbers</option>
            {currentRows[0].map((header, column) => <option key={column} value={column}>{header || `Column ${column + 1}`}</option>)}
          </select></label>
          <label>Chart type<select aria-label="Chart type" value={chartType} onChange={event => setChartType(event.target.value === 'line' ? 'line' : 'bar')}>
            <option value="bar">Bars</option><option value="line">Line</option>
          </select></label>
          <label>Subtract column<select aria-label="Subtract column" value={compare ? comparisonColumn : ''}
            onChange={event => setComparisonColumn(event.target.value)}>
            <option value="">{comparable.length ? 'None' : 'No matching units'}</option>
            {comparable.map(column => <option key={column.column} value={column.column}>{column.header}</option>)}
          </select></label>
        </div>}
      </div>
      {selected && <ColumnChart name={compare ? `${selected.header} − ${compare.header}` : selected.header}
        unit={difference && selected.unit === '%' ? 'pp' : selected.unit}
        values={difference ?? selected.values} labels={labels} chartType={chartType} />}
    </>}
  </article>;
}

function ColumnChart({ name, unit, values, labels, chartType }: {
  name: string; unit: string; values: (number | null)[]; labels: string[]; chartType: 'bar' | 'line';
}) {
  const domain = values.filter(value => value !== null);
  const scale = Math.max(Number.MIN_VALUE, ...domain.map(Math.abs));
  const lower = Math.min(0, ...domain.map(value => value / scale));
  const upper = Math.max(0, ...domain.map(value => value / scale));
  const span = upper - lower || 1;
  const origin = -lower * 100 / span;
  return <figure className="column-chart" aria-label={`${chartType === 'bar' ? 'Bar' : 'Line'} chart for ${name}`}>
    <figcaption>{name}{unit && ` · ${unit}`}</figcaption>
    {!domain.length && <p className="small muted">No paired values to plot.</p>}
    {chartType === 'line' && !!domain.length && <LinePlot values={values} labels={labels} scale={scale} lower={lower} upper={upper} />}
    {values.map((value, index) => {
      const start = value === null ? 0 : (value / scale - lower) * 100 / span;
      const formatted = value === null ? 'Missing' : `${Number(value.toPrecision(8))}${unit ? ` ${unit}` : ''}`;
      return <div className={`chart-row${chartType === 'line' ? ' line-values' : ''}`} key={index}>
        <span title={labels[index]}>{labels[index] || `Row ${index + 2}`}</span>
        {chartType === 'bar' && <div className="chart-track" aria-hidden="true">
          <i className="chart-zero" style={{ left: `${origin}%` }} />
          {value !== null && <i className="chart-bar" style={{ left: `${Math.min(start, origin)}%`, width: `${Math.abs(start - origin)}%` }} />}
        </div>}
        <span>{formatted}</span>
      </div>;
    })}
  </figure>;
}

function LinePlot({values, labels, scale, lower, upper}: {
  values: (number | null)[]; labels: string[]; scale: number; lower: number; upper: number;
}) {
  const canvas = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const target = canvas.current;
    if (!target) return;
    const draw = () => {
      const {width, height} = target.getBoundingClientRect();
      if (width < 40 || height < 40) return;
      const ratio = Math.min(window.devicePixelRatio || 1, 2);
      target.width = Math.ceil(width * ratio);
      target.height = Math.ceil(height * ratio);
      const context = target.getContext('2d');
      if (!context) return;
      context.scale(ratio, ratio);
      const style = getComputedStyle(target);
      const left = 35;
      const right = width - 8;
      const top = 9;
      const bottom = height - 22;
      const y = (number: number) => bottom - (number - lower) / (upper - lower || 1) * (bottom - top);
      const x = (index: number) => values.length < 2 ? (right + left) / 2 : left + (right - left) * index / (values.length - 1);
      const zero = y(0);
      context.strokeStyle = style.getPropertyValue('--control-line').trim();
      context.beginPath();
      context.moveTo(left, top);
      context.lineTo(left, bottom);
      context.moveTo(left, zero);
      context.lineTo(right, zero);
      context.stroke();
      context.fillStyle = style.getPropertyValue('--muted').trim();
      context.font = '10px system-ui, sans-serif';
      for (const tick of new Set([lower, 0, upper])) {
        context.fillText(Number((tick * scale).toPrecision(3)).toString(), 1, Math.max(top, y(tick)));
      }
      const indices = values.length > 1 ? [0, values.length - 1] : [0];
      for (const index of indices) {
        context.textAlign = index > 0 ? 'right' : 'left';
        context.fillText((labels[index] || `Row ${index + 2}`).slice(0, 13), x(index), height - 5);
      }
      const accent = style.getPropertyValue('--accent').trim();
      context.strokeStyle = accent;
      context.lineWidth = 2;
      context.beginPath();
      let connected = false;
      values.forEach((value, index) => {
        if (value === null) {
          connected = false;
        } else if (connected) {
          context.lineTo(x(index), y(value / scale));
        } else {
          context.moveTo(x(index), y(value / scale));
          connected = true;
        }
      });
      context.stroke();
      context.fillStyle = accent;
      values.forEach((value, index) => {
        if (value === null) return;
        context.beginPath();
        context.arc(x(index), y(value / scale), 2.2, 0, Math.PI * 2);
        context.fill();
      });
    };
    const observer = new ResizeObserver(draw);
    const theme = new MutationObserver(draw);
    observer.observe(target);
    theme.observe(document.documentElement, {attributes: true, attributeFilter: ['data-theme']});
    draw();
    return () => { observer.disconnect(); theme.disconnect(); };
  }, [values, labels, scale, lower, upper]);
  return <canvas ref={canvas} className="line-plot" aria-hidden="true" />;
}

export function PanelEmpty({ icon, message }: { icon: 'formula' | 'table'; message: string }) {
  return <div className="panel-empty">
    <div className="panel-empty-icon">{icon === 'table' ? <Table2 size={23} /> : <span aria-hidden="true">∑</span>}</div>
    <p>{message}</p>
  </div>;
}
