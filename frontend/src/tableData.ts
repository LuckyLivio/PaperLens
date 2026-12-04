import type { TableCell } from './types.ts';

const MAX_TABLE_COLUMNS = 100;
const MISSING = new Set(['', '-', '–', '—', 'n/a', 'na', '∅']);

export function flattenTable(rows: TableCell[][]): string[][] {
  const grid: (string | undefined)[][] = rows.map(() => []);
  rows.forEach((row, rowIndex) => {
    let column = 0;
    for (const cell of row) {
      while (grid[rowIndex][column] !== undefined) column++;
      const width = Math.min(cell.colspan, MAX_TABLE_COLUMNS - column);
      if (width <= 0) break;
      const height = Math.min(cell.rowspan, rows.length - rowIndex);
      for (let y = 0; y < height; y++) {
        for (let x = 0; x < width; x++) {
          grid[rowIndex + y][column + x] = x === 0 && y === 0 ? cell.text : '';
        }
      }
      column += width;
    }
  });
  const width = Math.max(0, ...grid.map(row => row.length));
  return grid.map(row => Array.from({ length: width }, (_, column) => row[column] ?? ''));
}

export function parseManualRows(text: string) {
  const normalized = text.replace(/\r\n?/g, '\n').replace(/\n$/, '');
  const rows = normalized.split('\n').map(line => line.split('\t'));
  if (rows.length > 512 || rows.some(row => row.length > 128 || row.some(cell => cell.length > 8192))) {
    throw new Error('Use up to 512 rows, 128 columns, and 8,192 characters per cell.');
  }
  if (!rows.some(row => row.some(cell => cell.trim()))) {
    throw new Error('Enter at least one cell from the PDF.');
  }
  const width = Math.max(...rows.map(row => row.length));
  return rows.map(row => Array.from({ length: width }, (_, column) => row[column] ?? ''));
}

type NumericCell = { kind: 'number'; value: number; unit: string }
  | { kind: 'missing' }
  | { kind: 'invalid' };

export function parseNumericCell(raw: string): NumericCell {
  const text = raw.trim().replaceAll('−', '-');
  if (MISSING.has(text.toLowerCase())) return { kind: 'missing' };
  const match = /^([+-]?(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+)(?:[eE][+-]?\d+)?)\s*(%|[µμ°A-Za-z][µμ°A-Za-z\d/⁻²³^+-]*)?$/.exec(text);
  if (!match) return { kind: 'invalid' };
  const value = Number(match[1].replaceAll(',', ''));
  if (!Number.isFinite(value)) return { kind: 'invalid' };
  return { kind: 'number', value, unit: match[2]?.replaceAll('μ', 'µ') ?? '' };
}

export function chartColumns(rows: string[][]) {
  if (rows.length < 2) return [];
  return rows[0].flatMap((header, column) => {
    const values = rows.slice(1).map(row => parseNumericCell(row[column] ?? ''));
    const numbers = values.filter(value => value.kind === 'number');
    const units = new Set(numbers.map(value => value.unit));
    if (!numbers.length || units.size !== 1 || values.some(value => value.kind === 'invalid')) {
      return [];
    }
    return [{
      column,
      header: header || `Column ${column + 1}`,
      unit: numbers[0].unit,
      values: values.map(value => value.kind === 'number' ? value.value : null),
    }];
  });
}

export function differenceValues(left: (number | null)[], right: (number | null)[]) {
  return left.map((base, index) => {
    const other = right[index];
    if (base === null || other == null) return null;
    const difference = base - other;
    return Number.isFinite(difference) ? difference : null;
  });
}
