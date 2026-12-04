import { createHash } from 'node:crypto';
import { access, mkdir, readFile, writeFile } from 'node:fs/promises';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { chromium, expect } from '@playwright/test';

const root = resolve(dirname(fileURLToPath(import.meta.url)), '../..');
const origin = new URL(process.env.PAPERLENS_E2E_URL || 'http://127.0.0.1:8770');
const pdf = process.env.PAPERLENS_E2E_PDF;
const run = process.env.PAPERLENS_E2E_PHASE08_TAG;
if (origin.hostname !== '127.0.0.1' || origin.protocol !== 'http:' || !pdf || !run || !/^[A-Za-z0-9-]+$/.test(run)) {
  throw new Error('Run this browser fixture with scripts/v3_workbench_acceptance.ps1 -Suite annotations.');
}

const output = resolve(process.env.PAPERLENS_E2E_OUT || join(root, 'artifacts', 'release', 'after', run));
const record = join(output, 'steps.json');
if (await access(record).then(() => true, () => false)) throw new Error('Use a fresh browser evidence tag.');
const temporary = resolve(process.env.PAPERLENS_BROWSER_TEMP || join(root, '.browser-temp'));
await Promise.all([mkdir(output, { recursive: true }), mkdir(temporary, { recursive: true })]);
Object.assign(process.env, { TEMP: temporary, TMP: temporary, TMPDIR: temporary });

const sha = createHash('sha256').update(await readFile(pdf)).digest('hex');
const question = 'What factor introduces a penalty for a translation that is too short?';
const editedQuestion = 'Which factor penalizes a short candidate translation in BLEU?';
const selectedQuote = 'we introduce a multiplicative brevity penalty factor';
const wait = { timeout: 25_000 };
const log = { scope: 'public_bleu_functional_fixture_only', counts_as_student_collection: false, pdf_sha256: sha,
  steps: [], external_requests: [], browser_errors: [], started_utc: new Date().toISOString() };
let browser;
let page;

async function step(name, action) {
  const started = performance.now();
  try {
    const result = await action();
    log.steps.push({ name, status: 'pass', seconds: (performance.now() - started) / 1000, result });
    console.log(`PASS ${name}`);
    return result;
  } catch (error) {
    log.steps.push({ name, status: 'fail', seconds: (performance.now() - started) / 1000, error: String(error) });
    throw error;
  }
}

const endpoint = '/api/documents/' + sha + '/annotations';
const responseWith = (path, method) => page.waitForResponse(response =>
  new URL(response.url()).pathname === path && response.request().method() === method, wait);
const parsed = async response => {
  expect(response.ok(), await response.text()).toBeTruthy();
  return response.json();
};
const readerReady = async () => {
  await expect(page.getByTestId('pdf-page').locator('canvas')).toBeVisible(wait);
  await expect(page.locator('.pdf-scroll')).toHaveAttribute('aria-busy', 'false', wait);
};

try {
  const channel = process.env.PAPERLENS_BROWSER_CHANNEL || 'msedge';
  browser = await chromium.launch({ channel, headless: true });
  log.browser = { channel, version: browser.version() };
  const context = await browser.newContext({ viewport: { width: 1920, height: 1080 }, serviceWorkers: 'block' });
  await context.route('**/*', route => {
    const url = new URL(route.request().url());
    if (url.origin === origin.origin || ['data:', 'blob:'].includes(url.protocol)) return route.continue();
    log.external_requests.push(url.origin);
    return route.abort();
  });
  page = await context.newPage();
  page.on('pageerror', error => log.browser_errors.push(String(error)));
  page.on('console', message => { if (message.type() === 'error') log.browser_errors.push(message.text()); });

  await step('Upload the public PDF through the workbench in an empty isolated library', async () => {
    await page.goto(origin.href);
    const before = await parsed(await context.request.get(new URL('/api/documents', origin).href));
    expect(before.documents).toHaveLength(0);
    const pending = responseWith('/api/documents', 'POST');
    await page.getByLabel('Select PDF file').setInputFiles(pdf);
    expect((await parsed(await pending)).id).toBe(sha);
    await expect(page.locator('.document-entry.active')).toContainText('Ready', wait);
    await readerReady();
    const document = await parsed(await context.request.get(new URL('/api/documents/' + sha, origin).href));
    return { parser: document.parser.name, parser_tier: document.parser.tier };
  });

  const anchor = await step('Select real text and normalize the pointer rectangle from a rotated PDF viewer', async () => {
    await page.getByRole('button', { name: 'Annotations', exact: true }).click();
    await page.getByLabel('Reading question', { exact: true }).fill(question);
    const pageNumber = page.getByLabel('Page number', { exact: true });
    await pageNumber.fill('5');
    await pageNumber.press('Enter');
    await page.getByRole('button', { name: 'Fit page', exact: true }).click();
    await page.getByRole('button', { name: 'Rotate clockwise', exact: true }).click();
    await readerReady();
    await page.getByRole('button', { name: 'Select evidence on PDF', exact: true }).click();
    const paper = page.locator('[data-testid="pdf-page"].selecting-region');
    await expect(paper).toHaveAttribute('data-page', '5', wait);
    await paper.scrollIntoViewIfNeeded();
    const display = await paper.boundingBox();
    const intended = [.106, .432, .494, .644];
    const [l, t, r, b] = intended;
    const pending = responseWith(endpoint + '/preview', 'POST');
    await page.mouse.move(display.x + (1 - b) * display.width, display.y + l * display.height);
    await page.mouse.down();
    await page.mouse.move(display.x + (1 - t) * display.width, display.y + r * display.height, { steps: 5 });
    await page.mouse.up();
    const physical = await parsed(await pending);
    expect(physical.page_index).toBe(4);
    expect(physical.coordinate_space).toBe('pdf-rotated-normalized-top-left');
    physical.bbox.forEach((value, index) => expect(value).toBeCloseTo(intended[index], 2));
    const preview = page.getByLabel(/Selected text/);
    const quote = physical.quote.replace(/\s+/g, ' ');
    expect(quote).toContain(selectedQuote);
    await preview.fill(selectedQuote);
    await page.getByRole('button', { name: 'Add evidence', exact: true }).click();
    await expect(page.getByLabel('Evidence quote 1')).toHaveValue(selectedQuote);
    for (let index = 0; index < 3; index++) await page.getByRole('button', { name: 'Rotate clockwise', exact: true }).click();
    await readerReady();
    return { page: physical.page_index + 1, box: physical.bbox };
  });

  const id = await step('Persist the verified excerpt locally and restore it after page reload', async () => {
    const savedResponse = responseWith(endpoint, 'POST');
    await page.getByRole('button', { name: 'Save annotation', exact: true }).click();
    const note = await parsed(await savedResponse);
    expect(note.question).toBe(question);
    expect(note.evidence[0].quote).toBe(selectedQuote);
    expect(note.revision).toBe(1);
    await expect(page.getByText('Saved locally.', { exact: true })).toBeVisible(wait);
    await page.reload();
    await expect(page.locator('.document-entry.active')).toContainText('Ready', wait);
    await page.getByRole('button', { name: 'Annotations', exact: true }).click();
    await expect(page.getByRole('heading', { name: question, exact: true })).toBeVisible(wait);
    return note.id;
  });

  await step('Edit the question and locate the checked evidence in the original PDF', async () => {
    await page.getByRole('button', { name: 'Edit', exact: true }).click();
    await expect(page.getByLabel('Evidence quote 1')).toHaveValue(selectedQuote);
    await page.getByLabel('Reading question').fill(editedQuestion);
    const pending = responseWith(endpoint, 'POST');
    await page.getByRole('button', { name: 'Save annotation', exact: true }).click();
    const note = await parsed(await pending);
    expect(note.id).toBe(id);
    expect(note.revision).toBe(2);
    await page.getByRole('button', { name: 'Page 5', exact: true }).click();
    await readerReady();
    const highlight = page.getByTestId('pdf-highlight');
    await expect(highlight).toBeVisible(wait);
    await expect(page.getByTestId('pdf-page')).toHaveAttribute('data-page', String(anchor.page));
    await expect(highlight).toHaveAttribute('data-block-id', 'annotation-source-0');
    await page.screenshot({ path: join(output, 'source-annotation.png'), animations: 'disabled' });
  });

  await step('Evaluate the edited question with real BM25 and show matching candidates and metrics', async () => {
    await page.getByLabel('Evaluation method').selectOption('bm25');
    const pending = responseWith(endpoint + '/' + id + '/evaluate', 'POST');
    await page.getByRole('button', { name: 'Evaluate retrieval', exact: true }).click();
    const result = await parsed(await pending);
    expect(result.method).toBe('bm25');
    expect(result.profile).toBe('raw');
    expect(result.revision).toBe(2);
    expect(result.evidence[0].candidate_ids).toContain('p0004-0008');
    expect(result.matched_evidence_count).toBe(1);
    const measured = page.getByRole('region', { name: 'Manual retrieval evaluation' });
    await expect(measured).toContainText('Reciprocal rank@10', wait);
    await expect(measured).toContainText('BM25', wait);
    await measured.scrollIntoViewIfNeeded();
    await page.screenshot({ path: join(output, 'manual-evaluation.png'), animations: 'disabled' });
    return { method: result.method, profile: result.profile, first_hit_rank: result.first_hit_rank,
      recall_at_10: result.recall_at_k, rr_at_10: result.rr_at_k, latency_ms: result.timing_ms };
  });

  await step('Delete the fixture annotation and verify no private annotation remains in the isolated library', async () => {
    const pending = responseWith(endpoint + '/' + id, 'DELETE');
    page.once('dialog', dialog => dialog.accept());
    await page.getByRole('button', { name: 'Delete', exact: true }).click();
    expect((await pending).status()).toBe(204);
    await expect(page.getByText('Annotation deleted.', { exact: true })).toBeVisible(wait);
    const data = await parsed(await context.request.get(new URL(endpoint, origin).href));
    expect(data.annotations).toEqual([]);
  });
  expect(log.external_requests).toEqual([]);
  expect(log.browser_errors).toEqual([]);
} finally {
  log.finished_utc = new Date().toISOString();
  await writeFile(record, JSON.stringify(log, null, 2) + '\n', { flag: 'wx' });
  await browser?.close();
}
