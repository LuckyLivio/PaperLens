import { deepEqual, equal, ok, throws } from 'node:assert/strict';
import { test } from 'node:test';
import { rotatedRect } from '../src/location.ts';
import { quoteRange } from '../src/answerText.ts';
import { chartColumns, differenceValues, flattenTable, parseManualRows, parseNumericCell } from '../src/tableData.ts';
import { preferenceKey, readPreferences } from '../src/workspace.ts';

test('the cited occurrence includes the original units, condition and negation after a supplementary character', () => {
  const quote = 'If 𝛼 exceeds 0.7 ms, the trial does not converge.';
  const prefix = `𝛽: ${quote}\nSecond run: `;
  const text = prefix + quote;
  const start = Array.from(prefix).length;
  const end = start + Array.from(quote).length;
  const range = quoteRange(text, {start, end, quote});
  deepEqual(range, {start: prefix.length, end: text.length});
  equal(text.slice(range.start, range.end), quote);
  equal(quoteRange(text, {start, end, quote: quote.replace('not ', '')}), null);
});

test('unverifiable or invalid offsets do not produce a highlight', () => {
  const text = 'One result followed by another.';
  for (const [start,end,quote] of [[1,4,'One'],[0,100,text],[0,0,''],[-1,3,'One'],[.5,3,'One']]) {
    equal(quoteRange(text, {start, end, quote}), null);
  }
});

test('linked evidence requires a current explicit choice while other saved preferences survive migration', t => {
  const doc = 'a'.repeat(64);
  const saved = { theme: 'dark', method: 'paperrank-hybrid', recent: [doc], assembly: true };
  const previous = Object.getOwnPropertyDescriptor(globalThis, 'window');
  Object.defineProperty(globalThis, 'window', { configurable: true, value: {
    localStorage: { getItem(key) { equal(key, preferenceKey); return JSON.stringify(saved); } },
  } });
  t.after(() => {
    if (previous) Object.defineProperty(globalThis, 'window', previous);
    else delete globalThis.window;
  });
  const migrated = readPreferences();
  equal(migrated.assembly, false);
  equal(migrated.theme, 'dark');
  equal(migrated.method, 'paperrank-hybrid');
  deepEqual(migrated.recent, [doc]);
  saved.assemblyPreferenceVersion = 1;
  equal(readPreferences().assembly, true);
  saved.assembly = false;
  equal(readPreferences().assembly, false);
});

const location = {
  block_id: 'fixture',
  page_index: 2,
  bbox: [0.125, 0.25, 0.5, 0.625],
  coordinate_space: 'pdf-rotated-normalized-top-left',
};

test('evidence rectangles track quarter-turn user rotation of the original viewport', () => {
  deepEqual(rotatedRect(location, 0), [0.125, 0.25, 0.5, 0.625]);
  deepEqual(rotatedRect(location, 90), [0.375, 0.125, 0.75, 0.5]);
  deepEqual(rotatedRect(location, 180), [0.5, 0.375, 0.875, 0.75]);
  deepEqual(rotatedRect(location, -90), [0.25, 0.5, 0.625, 0.875]);
});

test('page-only or unknown locations have no fabricated rectangle', () => {
  equal(rotatedRect({ ...location, bbox: null }, 0), null);
  equal(rotatedRect({ ...location, coordinate_space: 'unverified' }, 0), null);
  equal(rotatedRect({ ...location, bbox: [0.4, 0.6, 0.1, 0.7] }, 0), null);
  equal(rotatedRect(location, 45), null);
});

test('flattening a merged table leaves covered cells empty and keeps columns aligned', () => {
  const cell = (text, rowspan = 1, colspan = 1) => ({ text, rowspan, colspan, header: false });
  deepEqual(flattenTable([
    [cell('Model', 2), cell('Metrics', 1, 2)],
    [cell('Recall'), cell('Precision')],
    [cell('a'), cell('72%'), cell('80%')],
  ]), [
    ['Model', 'Metrics', ''],
    ['', 'Recall', 'Precision'],
    ['a', '72%', '80%'],
  ]);
});

test('chart input preserves missing cells and requires a consistent unit', () => {
  deepEqual(parseNumericCell('−1.2e3 ms'), { kind: 'number', value: -1200, unit: 'ms' });
  deepEqual(parseNumericCell('1,240.5'), { kind: 'number', value: 1240.5, unit: '' });
  deepEqual(parseNumericCell('–'), { kind: 'missing' });
  deepEqual(parseNumericCell('90% ± 2%'), { kind: 'invalid' });
  deepEqual(parseNumericCell('1,2'), { kind: 'invalid' });
  const columns = chartColumns([
    ['Model', 'Accuracy', 'Time'],
    ['A', '85%', '2 ms'],
    ['B', '—', '2 s'],
  ]);
  equal(columns.length, 1);
  ok(columns[0]);
  deepEqual(columns[0].values, [85, null]);
  equal(columns[0].unit, '%');
});

test('manual table entry preserves units and empty cells for verification', () => {
  const rows = parseManualRows('Model\tLatency\r\nA\t29 ms\r\nB\t\r\nC\r\n');
  deepEqual(rows, [['Model', 'Latency'], ['A', '29 ms'], ['B', ''], ['C', '']]);
  deepEqual(chartColumns(rows)[0].values, [29, null, null]);
  throws(() => parseManualRows('\t\n\n'), /at least one cell/);
  throws(() => parseManualRows('x\t'.repeat(128)), /128 columns/);
});

test('numeric column differences keep missing pairs missing and preserve signs', () => {
  deepEqual(differenceValues([10, 8, 3, null, 0], [7, 11, null, 2]), [3, -3, null, null, null]);
  deepEqual(differenceValues([Number.MAX_VALUE], [-Number.MAX_VALUE]), [null]);
});
