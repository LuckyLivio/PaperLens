import { strict as assert } from 'node:assert';
import { readFile, writeFile } from 'node:fs/promises';
import { resolve } from 'node:path';

const directory = resolve(import.meta.dirname, '../../artifacts/final/browser');
const read = async path => JSON.parse(await readFile(resolve(directory, path), 'utf8'));
const suites = [
  'bleu/steps.json', 'rouge/steps.json', 'depth-preview/live-steps.json', 'old-hybrid/steps.json',
  'extra/workbench-final12/steps.json', 'extra/lab-final12/steps.json', 'extra/annotations-final12/steps.json',
  'extra/upload-final12/upload-steps.json',
  ...['import', 'search', 'restart'].map(mode => `extra/cold-final12/cold-${mode}-steps.json`),
];
const faultCases = ['pending', 'missing', 'persistent', 'transient'].map(mode => `preview-faults/${mode}-steps.json`);
async function summarize(file) {
  const data = await read(file);
  const errors = data.console_errors ?? data.browser_errors ?? data.errors;
  const external = data.external_requests ?? data.external;
  assert.ok(data.steps.length > 0, file);
  assert.ok(data.steps.every(step => step.status === 'pass'), file);
  assert.deepEqual(errors, [], file);
  assert.deepEqual(external, [], file);
  return {file, checks: data.steps.length};
}
const historical = await Promise.all(suites.map(summarize));
const previewFaults = await Promise.all(faultCases.map(summarize));
const linked = await read('linked/depth-q3-after-checks.json');
const table = await read('linked/depth-linked-table.json');
const reading = await read('reading-final/checks.json');
assert.equal(linked.geometry.length, 4);
assert.equal(linked.linked_list_items.length, 3);
assert.ok(table.locations.length > 1);
assert.deepEqual(linked.console_errors, []);
assert.deepEqual(table.console_errors, []);
assert.equal(reading.status, 'pass');
assert.deepEqual(reading.errors, []);
assert.deepEqual(reading.external_requests, []);
assert.equal(reading.queries.length, 3);
assert.ok(reading.queries.every(q => q.initial_visible === 5 && q.ranked === 30 && q.search_requests === 1));
const total = arr => arr.reduce((count, suite) => count + suite.checks, 0);
const report = {
  generated_utc: new Date().toISOString(), official_service: 'http://127.0.0.1:8765',
  historical_suites: historical, historical_steps_passed: total(historical),
  preview_fault_injection_suites: previewFaults, preview_fault_injection_steps_passed: total(previewFaults),
  additional_reading_checks: {
    'linked/depth-q3-after-checks.json': {list_items: linked.linked_list_items.length, highlighted_regions: linked.geometry.length},
    'linked/depth-linked-table.json': {located_parts: table.locations.length},
    'reading-final/checks.json': reading.queries.map(q => ({
      query: q.query, candidates: q.ranked, initially_visible: q.initial_visible, exported: q.exported,
      requests: q.search_requests, counts_rank: q.counts_rank, relation_rank: q.relation_rank, list_rank: q.list_rank, located: q.located,
    })),
  },
  limitations: [
    'Depth Anything V2 is a known development document. These browser checks do not estimate independent retrieval quality.',
    'Preview-fault scenarios deliberately inject statuses in the browser. Other suites use the actual local service.',
    'The initial reading/checks.json run observed unavailable Precision while its development selection file was being replaced. reading-final/checks.json records the deployed selection.',
    'The annotation suite used a temporary library; its labels do not count as student collection.',
  ],
};
await writeFile(resolve(directory, 'acceptance.json'), JSON.stringify(report, null, 2) + '\n');
console.log(`Passed ${total(historical)} historical steps, ${total(previewFaults)} preview-fault steps, three query checks and two linked-evidence workflows.`);
