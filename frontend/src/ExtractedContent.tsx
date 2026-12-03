import { useEffect, useMemo, useRef, useState } from 'react';
import { ArrowUpRight, BarChart3, Copy, Download, PencilLine, Table2 } from 'lucide-react';
import katex from 'katex';
import { api, errorMessage } from './api.ts';
import { chartColumns, flattenTable, parseManualRows } from './tableData.ts';
import type { DocumentBlock, Location, TableCell } from './types.ts';

type Locate = (locations: Location[], key?: string) => void;
const EMPTY_ROWS: TableCell[][] = [];

function LocationButton({ block, onLocate }: { block: DocumentBlock; onLocate: Locate }) {
  return <button className="text-button" onClick={() => onLocate([block.location], block.block_id)}>
    Page {block.location.page_index + 1} <ArrowUpRight size={13} />
  </button>;
}

export function FormulaList({ formulas, onLocate }: { formulas: DocumentBlock[]; onLocate: Locate }) {
  if (!formulas.length) return <PanelEmpty icon="formula" message="No formulas were extracted from this paper." />;
  return <div className="extract-list">
    {formulas.map(formula => <FormulaCard key={formula.block_id} formula={formula} onLocate={onLocate} />)}
  </div>;
}

function FormulaCard({ formula, onLocate }: { formula: DocumentBlock; onLocate: Locate }) {
  const [copyStatus, setCopyStatus] = useState('');
  const latex = formula.latex || formula.text || '';
  return <article className="extract-card">
    <div className="extract-head">
      <LocationButton block={formula} onLocate={onLocate} />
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
    {copyStatus && <p className="muted small" role="status">{copyStatus}</p>}
  </article>;
}

function RenderedFormula({ latex }: { latex: string }) {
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
  const [downloadState, setDownloadState] = useState('');
  const [manualEntry, setManualEntry] = useState(false);
  const [manualText, setManualText] = useState('');
  const [manualError, setManualError] = useState('');
  const currentRows = edited ?? sourceRows;
  const columns = useMemo(() => chartColumns(currentRows), [currentRows]);
  const selected = columns.find(column => String(column.column) === chartColumn);
  const caption = Array.isArray(table.caption) ? table.caption.join(' ') : table.caption;

  function editValue(rowIndex: number, columnIndex: number, value: string) {
    setEdited(currentRows.map((row, index) => index === rowIndex
      ? row.map((text, column) => column === columnIndex ? value : text)
      : row));
  }

  async function download() {
    setDownloadState('Exporting CSV…');
    try {
      await api.exportTable(documentId, table.block_id, edited);
      setDownloadState('CSV exported');
    } catch (error) {
      setDownloadState(errorMessage(error));
    }
  }

  function applyManualRows() {
    try {
      setEdited(parseManualRows(manualText));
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
      {edited && <p className="muted small">{rows.length ? 'Edited cells' : 'Manually transcribed cells'}</p>}
      <div className="table-scroll">
        <table aria-label={`Extracted table ${index + 1}`}><tbody>
          {editing || edited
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
        <button className="button compact" onClick={() => setEditing(value => !value)}>
          <PencilLine size={13} /> {editing ? 'Done editing' : 'Edit cells'}
        </button>
        {!!edited && <button className="button compact" onClick={() => { setEdited(undefined); setEditing(false); }}>
          {rows.length ? 'Restore source' : 'Clear entered cells'}
        </button>}
        <button className="button compact" onClick={download}><Download size={13} /> CSV</button>
      </div>
      {downloadState && <p className="muted small" role="status">{downloadState}</p>}
      <label className="chart-control">
        <BarChart3 size={15} /> Chart column
        <select aria-label="Chart column" value={selected ? chartColumn : ''} onChange={event => setChartColumn(event.target.value)} disabled={!columns.length}>
          <option value="">{columns.length ? 'Choose…' : 'No consistent numeric column'}</option>
          {columns.map(column => <option key={column.column} value={column.column}>{column.header}{column.unit ? ` (${column.unit})` : ''}</option>)}
        </select>
      </label>
      {selected && <ColumnChart name={selected.header} unit={selected.unit} values={selected.values}
        labels={selected.column === 0 ? [] : currentRows.slice(1).map(row => row[0])} />}
    </>}
  </article>;
}

function ColumnChart({ name, unit, values, labels }: {
  name: string; unit: string; values: (number | null)[]; labels: string[];
}) {
  const domain = values.filter(value => value !== null);
  const lower = Math.min(0, ...domain);
  const upper = Math.max(0, ...domain);
  const span = upper - lower || 1;
  const origin = -lower * 100 / span;
  return <figure className="column-chart" aria-label={`Bar chart for ${name}`}>
    <figcaption>{name}{unit && ` · ${unit}`}</figcaption>
    {values.map((value, index) => {
      const start = value === null ? 0 : (value - lower) * 100 / span;
      const formatted = value === null ? 'Missing' : `${value}${unit ? ` ${unit}` : ''}`;
      return <div className="chart-row" key={index}>
        <span title={labels[index]}>{labels[index] || `Row ${index + 2}`}</span>
        <div className="chart-track" aria-hidden="true">
          <i className="chart-zero" style={{ left: `${origin}%` }} />
          {value !== null && <i className="chart-bar" style={{ left: `${Math.min(start, origin)}%`, width: `${Math.abs(start - origin)}%` }} />}
        </div>
        <span>{formatted}</span>
      </div>;
    })}
  </figure>;
}

export function PanelEmpty({ icon, message }: { icon: 'formula' | 'table'; message: string }) {
  return <div className="panel-empty">
    <div className="panel-empty-icon">{icon === 'table' ? <Table2 size={23} /> : <span aria-hidden="true">∑</span>}</div>
    <p>{message}</p>
  </div>;
}
