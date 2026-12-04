import { createHash } from 'node:crypto';
import { mkdir, readFile, writeFile } from 'node:fs/promises';
import { resolve } from 'node:path';
import { chromium, expect } from '@playwright/test';

const origin = new URL(process.env.PAPERLENS_E2E_URL || 'http://127.0.0.1:8771');
const tag = process.env.PAPERLENS_RELEASE_TAG || 'workbench-matrix';
const compareModels = process.env.PAPERLENS_RELEASE_COMPARE === '1';
const localPdf = process.env.PAPERLENS_E2E_PDF;
if (origin.protocol !== 'http:' || origin.hostname !== '127.0.0.1' || !/^[a-zA-Z0-9-]+$/.test(tag) || !localPdf) {
  throw new Error('Use an isolated loopback app, a release tag, and a real local PAPERLENS_E2E_PDF.');
}
const out = resolve(process.env.PAPERLENS_E2E_OUT || resolve(import.meta.dirname, '../../artifacts/release/browser', tag));
const temporary = resolve(process.env.PAPERLENS_BROWSER_TEMP || out, '.browser-runtime');
await Promise.all([mkdir(out, { recursive: true }), mkdir(temporary, { recursive: true })]);
Object.assign(process.env, { TMP: temporary, TEMP: temporary, TMPDIR: temporary });
const bytes = await readFile(localPdf);
const pdfId = createHash('sha256').update(bytes).digest('hex');
const log = { origin: origin.origin, pdf_id: pdfId, steps: [], external_requests: [], console_errors: [] };
const writeLog = () => writeFile(resolve(out, 'steps.json'), JSON.stringify(log, null, 2) + '\n');
const wait = { timeout: 45_000 };
let browser, page;

async function step(name, check) {
  const start = performance.now();
  const row = { name, started_utc: new Date().toISOString() };
  log.steps.push(row);
  try {
    row.details = await check();
    row.status = 'pass';
  } catch (error) {
    row.status = 'fail';
    row.error = error instanceof Error ? error.message : String(error);
    throw error;
  } finally {
    row.seconds = (performance.now() - start) / 1000;
    console.log(`${row.status.toUpperCase()} ${name}`);
    await writeLog();
  }
}

async function shot(name) {
  await page.screenshot({ path: resolve(out, name), animations: 'disabled' });
}

async function pdfReady() {
  await expect(page.locator('.pdf-scroll')).toHaveAttribute('aria-busy', 'false', wait);
  await expect(page.getByTestId('pdf-page').locator('canvas')).toBeVisible(wait);
}

async function fitWidthSettled() {
  await expect.poll(() => page.locator('.pdf-scroll').evaluate(scroller => {
    const paper = scroller.querySelector('.pdf-page');
    const targetWidth = Math.min(1160, Math.max(100, scroller.clientWidth - 44));
    return Boolean(paper && Math.abs(paper.getBoundingClientRect().width - targetWidth) < 2);
  })).toBe(true);
  await pdfReady();
}

try {
  browser = await chromium.launch({ channel: process.env.PAPERLENS_BROWSER_CHANNEL || 'msedge', headless: true });
  log.browser_version = browser.version();
  const context = await browser.newContext({ viewport: { width: 1920, height: 1080 }, serviceWorkers: 'block' });
  await context.route('**/*', route => {
    const target = new URL(route.request().url());
    if (target.origin === origin.origin || ['blob:', 'data:'].includes(target.protocol)) return route.continue();
    log.external_requests.push(target.origin);
    return route.abort();
  });
  page = await context.newPage();
  page.on('pageerror', error => log.console_errors.push(String(error)));
  page.on('console', message => { if (message.type() === 'error') log.console_errors.push(message.text()); });
  await page.goto(origin.href);

  let doc;
  await step('Open an empty library and a genuine cached public sample', async () => {
    await expect(page.getByText('Local workspace', { exact: true })).toBeVisible(wait);
    await page.getByRole('button', { name: 'Advanced analysis' }).click();
    await expect(page.locator('#method option[value="ablated"]')).toContainText('PaperRank V1 ablated (default)');
    await expect(page.locator('#method option[value="paperrank-v2"]')).toContainText('hard-negative experiment');
    await expect(page.locator('#method option[value="paperrank-v2-uniform"]')).toContainText('uniform negatives');
    await expect(page.getByRole('heading', { name: 'Open a paper' })).toBeVisible(wait);
    await shot('empty-light-1920.png');
    const request = page.waitForResponse(response => response.url().endsWith('/api/sample') && response.request().method() === 'POST', wait);
    await page.getByRole('button', { name: 'Open public sample', exact: true }).click();
    const response = await request;
    expect(response.ok(), await response.text()).toBe(true);
    const item = await response.json();
    expect(item.id).toBe(pdfId);
    expect(item.sample).toBe(true);
    expect(item.cached).toBe(true);
    await expect(page.locator('.document-entry.active')).toContainText('Ready', wait);
    await pdfReady();
    const detail = await context.request.get(new URL(`/api/documents/${pdfId}`, origin).href);
    expect(detail.ok()).toBe(true);
    doc = await detail.json();
    expect(doc.page_count).toBe(doc.pages.length);
    expect(doc.formula_count).toBeGreaterThan(0);
    expect(doc.table_count).toBeGreaterThan(0);
    return { pages: doc.page_count, formulas: doc.formula_count, tables: doc.table_count, name: doc.name, parser: doc.parser?.name };
  });

  await step('Filter and reopen a recent document using the library controls', async () => {
    const library = page.getByRole('complementary', { name: 'Library' });
    await page.getByLabel('Filter papers').fill('no matching release fixture');
    await expect(library.getByText('No matching papers.', { exact: true })).toBeVisible();
    await page.getByLabel('Filter papers').fill('');
    await page.getByLabel('Library status').selectOption('recent');
    await expect(page.locator('.document-list .document-entry')).toHaveCount(1);
    await page.locator('.document-list .document-entry').click();
    await page.getByLabel('Library status').selectOption('all');
    await expect.poll(async () => {
      const body = await (await context.request.get(new URL(`/api/documents/${pdfId}`, origin).href)).json();
      return typeof body.last_opened_at;
    }).toBe('string');
  });

  await step('Check desktop pane resizing and real extracted boxes', async () => {
    const handle = page.getByRole('separator', { name: 'Resize library' });
    const thickness = await handle.boundingBox();
    expect(thickness?.width).toBeGreaterThan(0);
    const library = page.getByRole('complementary', { name: 'Library' });
    const before = (await library.boundingBox()).width;
    await page.mouse.move(thickness.x + thickness.width / 2, thickness.y + 70);
    await page.mouse.down();
    await page.mouse.move(thickness.x + thickness.width / 2 + 35, thickness.y + 70, { steps: 5 });
    await page.mouse.up();
    await expect.poll(async () => (await library.boundingBox()).width).toBeCloseTo(before + 35, 0);
    const right = page.getByRole('separator', { name: 'Resize research tools' });
    const rightPane = page.getByRole('complementary', { name: 'Research tools' });
    const beforeRight = (await rightPane.boundingBox()).width;
    await right.focus();
    await page.keyboard.press('ArrowLeft');
    await expect.poll(async () => (await rightPane.boundingBox()).width).toBeCloseTo(beforeRight + 16, 0);
    await page.getByRole('button', { name: 'Show detected boxes' }).click();
    await pdfReady();
    const expected = doc.blocks.filter(block => block.location.page_index === 0 && block.location.bbox !== null).length;
    expect(expected).toBeGreaterThan(0);
    await expect(page.getByTestId('pdf-detected-box')).toHaveCount(expected, wait);
    await shot('detected-boxes.png');
    await page.getByRole('button', { name: 'Show detected boxes' }).click();
    await expect(page.getByTestId('pdf-detected-box')).toHaveCount(0);
    return { visible_page_1_boxes: expected, left_width_delta: 35, right_width_delta: 16 };
  });

  await step('Navigate detected text and figures directly from the sidebar', async () => {
    await page.getByRole('button', { name: 'Browse elements', exact: true }).click();
    const list = page.getByRole('navigation', { name: 'Document elements' });
    const types = page.getByLabel('Document element type');
    await expect(list.getByRole('button').first()).toBeVisible(wait);
    await expect(types).toHaveValue('text');
    const figures = doc.blocks.filter(block => block.type === 'image' || block.type === 'chart');
    expect(figures.length).toBeGreaterThan(0);
    await types.selectOption('figure');
    await expect(list.getByRole('button')).toHaveCount(figures.length);
    await list.getByRole('button').first().click();
    await expect(page.getByLabel('Page number')).toHaveValue(String(figures[0].location.page_index + 1));
    await pdfReady();
    if (figures[0].location.bbox) await expect(page.getByTestId('pdf-highlight')).toHaveCount(1);
    await shot('sidebar-figures.png');
    await page.getByRole('button', { name: 'Show outline', exact: true }).click();
    return { figures: figures.length, first_figure_page: figures[0].location.page_index + 1 };
  });

  if (process.env.PAPERLENS_RELEASE_QUERY) {
    await step('Run a real BM25 search and open one source passage', async () => {
      await page.getByLabel('Ranking method').selectOption('bm25');
      await page.getByLabel('Question', { exact: true }).fill(process.env.PAPERLENS_RELEASE_QUERY);
      const pending = page.waitForResponse(response => response.url().endsWith('/search') && response.request().method() === 'POST', wait);
      await page.getByRole('button', { name: 'Search', exact: true }).click();
      const response = await pending;
      expect(response.ok(), await response.text()).toBe(true);
      const result = await response.json();
      expect(result.method).toBe('bm25');
      const boxed = result.results.findIndex(passage => passage.sources.some(source => source.bbox));
      expect(boxed).toBeGreaterThanOrEqual(0);
      await page.getByTestId('evidence-result').nth(boxed).click();
      await expect(page.getByTestId('pdf-highlight').first()).toBeVisible(wait);
      return { query: result.query, method: result.method, result_ids: result.results.map(passage => passage.paragraph_id) };
    });
  }

  if (compareModels && process.env.PAPERLENS_RELEASE_QUERY) {
    await step('Compare real methods with separate candidate profile descriptions', async () => {
      const methods = new Map([
        ['bm25', 'BM25'], ['qwen', 'Qwen'], ['paperrank', 'PaperRank V1'],
        ['fusion', 'Fixed fusion'], ['ablated', 'Learned lexical/semantic'],
        ['paperrank-v2', 'PaperRank V2'], ['paperrank-v2-uniform', 'PaperRank V2 uniform'], ['paperrank-v2-pdf', 'PaperRank V2 PDF'],
      ]);
      const health = await (await context.request.get(new URL('/api/health', origin).href)).json();
      for (const method of methods.keys()) {
        expect(health.methods.find(item => item.id === method)?.available, method).toBe(true);
      }
      await page.getByLabel('Compare available models', { exact: true }).check();
      const replies = [];
      const capture = response => {
        if (!response.url().endsWith('/search') || response.request().method() !== 'POST') return;
        replies.push((async () => {
          expect(response.ok(), await response.text()).toBe(true);
          return response.json();
        })());
      };
      page.on('response', capture);
      try {
        await page.getByRole('button', { name: 'Search', exact: true }).click();
        const group = page.getByRole('group', { name: 'Compare rankings' });
        const available = health.methods.filter(method => method.available).map(method => method.id);
        await expect(group.getByRole('button')).toHaveCount(available.length, { timeout: 120_000 });
        const ranked = await Promise.all(replies);
        expect(ranked.map(item => item.method)).toEqual(available);
        expect(new Set(ranked.map(item => item.query))).toEqual(new Set([process.env.PAPERLENS_RELEASE_QUERY]));
        const primary = ranked[0].reconstruction;
        expect(ranked[0].cache_hit).toBe(true);
        for (const result of ranked.filter(item => item.method !== 'paperrank-v2-pdf' && !item.method.endsWith('-hybrid'))) {
          expect(result.reconstruction).toEqual(primary);
          expect(result.results.length).toBeGreaterThan(0);
        }
        for (const result of ranked.filter(item => item.method.endsWith('-hybrid'))) {
          expect(result.reconstruction.mode).toBe('reconstructed');
          expect(result.reconstruction.mode).toBe(result.serving.candidate_profile);
          expect(result.results.length).toBeGreaterThan(0);
          expect(result.shortlist_count).toBe(result.serving.budget);
        }
        const policy = ranked.find(item => item.method === 'paperrank-v2-pdf');
        expect(policy.qwen_results.length).toBeGreaterThan(0);
        expect(policy.reconstruction.mode).toBe(policy.model.v2_pdf.profile);
        await group.getByRole('button', { name: 'PaperRank V2 PDF', exact: true }).click();
        const box = policy.results.findIndex(item => item.sources.some(source => source.bbox));
        expect(box).toBeGreaterThanOrEqual(0);
        await page.getByTestId('evidence-result').nth(box).click();
        await expect(page.getByTestId('pdf-highlight').first()).toBeVisible(wait);
        if (policy.reconstruction.mode !== primary.mode) {
          await expect(page.getByText('Some methods use different candidate profiles.', { exact: false })).toBeVisible();
        }
        await shot('model-compare.png');
        await page.locator('.model-details > summary').click();
        const serving = page.getByTestId('serving-details');
        await expect(serving).toContainText(policy.serving.checkpoint);
        await expect(serving).toContainText(policy.serving.weights_sha256);
        await expect(serving).toContainText(policy.serving.parser_profile);
        await serving.scrollIntoViewIfNeeded();
        await shot('serving-details.png');
        await page.locator('.model-details > summary').click();
        await group.getByRole('button', { name: 'BM25', exact: true }).click();
        await expect(page.getByTestId('candidate-profile')).toContainText('Cached result');
        await page.getByLabel('Compare available models', { exact: true }).uncheck();
        return Object.fromEntries(ranked.map(item => [item.method, {
          candidate_profile: item.reconstruction, first_passage: item.results[0].paragraph_id, timing_ms: item.timing_ms,
          serving: item.serving, cache_hit: item.cache_hit,
        }]));
      } finally {
        page.off('response', capture);
      }
    });
  }

  await step('Capture real light and dark workbench states at 1920 and 1366', async () => {
    await page.locator('.inspection-scroll').evaluate(panel => { panel.scrollTop = 0; });
    for (const theme of ['light', 'dark']) {
      if (theme === 'dark') await page.getByRole('button', { name: 'Use dark theme' }).click();
      await expect(page.locator('html')).toHaveAttribute('data-theme', theme);
      for (const [width, height] of [[1920, 1080], [1366, 768]]) {
        await page.setViewportSize({ width, height });
        await fitWidthSettled();
        expect(await page.evaluate(() => document.body.scrollWidth <= innerWidth)).toBe(true);
        await expect(page.getByRole('separator')).toHaveCount(2);
        await shot(`workbench-${theme}-${width}.png`);
      }
    }
    await page.reload();
    await expect(page.locator('html')).toHaveAttribute('data-theme', 'dark', wait);
    await expect(page.locator('.document-entry.active')).toContainText(doc.name, wait);
    if (process.env.PAPERLENS_RELEASE_QUERY) {
      await page.getByRole('button', { name: 'Search history' }).click();
      await expect(page.getByRole('button', { name: new RegExp(process.env.PAPERLENS_RELEASE_QUERY.slice(0, 20)) })).toBeVisible();
    }
  });

  await step('Use a compact viewport and retain access to library, reader and tools', async () => {
    await page.setViewportSize({ width: 390, height: 844 });
    const panes = page.getByRole('navigation', { name: 'Workbench panes' });
    await expect(panes).toBeVisible();
    await panes.getByRole('button', { name: 'Library', exact: true }).click();
    await expect(page.getByLabel('Filter papers')).toBeVisible();
    await panes.getByRole('button', { name: 'Research tools', exact: true }).click();
    await expect(page.getByLabel('Question', { exact: true })).toBeVisible();
    await panes.getByRole('button', { name: 'Reader', exact: true }).click();
    await fitWidthSettled();
    expect(await page.evaluate(() => document.body.scrollWidth <= innerWidth)).toBe(true);
    await shot('compact-dark-390.png');
    await page.setViewportSize({ width: 1366, height: 768 });
  });

  await step('Filter real formula categories and inspect source context', async () => {
    await page.getByRole('button', { name: /^Formulas/ }).click();
    await expect(page.getByLabel('Search formulas')).toBeVisible(wait);
    const category = page.getByLabel('Formula category');
    await category.selectOption({ index: 1 });
    expect(await page.locator('.formula-card, .extract-card').count()).toBeGreaterThan(0);
    const filter = page.getByLabel('Search formulas');
    await filter.fill('no formula should match this test phrase');
    await expect(page.getByText('No formulas match this filter.')).toBeVisible();
    await filter.fill('');
    await category.selectOption('');
    const source = page.locator('.formula-context summary').first();
    await source.click();
    await expect(page.locator('.formula-context[open]')).toBeVisible();
    await shot('formulas-context.png');
  });

  await step('Use actual table metrics, matching units, difference and line chart', async () => {
    await page.getByRole('button', { name: /^Tables/ }).click();
    const card = page.locator('.table-card').filter({ hasText: 'Paired t-statistics' }).first();
    await expect(card).toBeVisible(wait);
    await card.getByRole('button', { name: /^Page / }).click();
    await card.getByLabel('Chart column', { exact: true }).selectOption({ index: 1 });
    await card.getByLabel('Category column', { exact: true }).selectOption('0');
    await card.getByLabel('Subtract column', { exact: true }).selectOption({ index: 1 });
    await card.getByLabel('Chart type', { exact: true }).selectOption('line');
    await expect(card.getByRole('figure', { name: /Line chart for .*−/ })).toBeVisible();
    await expect(card.locator('.line-plot')).toBeVisible();
    await expect(card.locator('.chart-row')).toHaveCount(3);
    await expect(card.locator('.chart-row').first()).toContainText(/-\d/);
    await card.getByRole('figure', { name: /Line chart for .*−/ }).scrollIntoViewIfNeeded();
    await shot('table-line-difference.png');
    await card.getByRole('button', { name: 'Edit cells' }).click();
    const input = card.getByLabel('Row 2, column 1', { exact: true });
    await input.fill(`${await input.inputValue()} (checked)`);
    await card.getByRole('button', { name: 'Done editing' }).click();
    await expect(card.getByText('Edited cells', { exact: true })).toBeVisible();
    await card.getByRole('button', { name: 'View extracted cells' }).click();
    await expect(card.getByText('Extracted cells', { exact: true })).toBeVisible();
  });

  await step('Rename a paper, reimport its bytes by drop and remove its library entry', async () => {
    await page.getByRole('button', { name: 'Rename', exact: true }).click();
    await page.getByLabel('Document name').fill('BLEU release check.pdf');
    await page.getByRole('button', { name: 'Save name' }).click();
    await expect(page.locator('.document-entry.active')).toContainText('BLEU release check.pdf', wait);
    const pending = page.waitForResponse(response => response.url().endsWith('/api/documents') && response.request().method() === 'POST', wait);
    const transfer = await page.evaluateHandle(pdf => {
      const data = new DataTransfer();
      data.items.add(new File([Uint8Array.from(pdf)], 'bleu-acl.pdf', { type: 'application/pdf' }));
      return data;
    }, Array.from(bytes));
    await page.locator('.import-zone').dispatchEvent('dragover', { dataTransfer: transfer });
    await page.locator('.import-zone').dispatchEvent('drop', { dataTransfer: transfer });
    await transfer.dispose();
    const upload = await pending;
    expect(upload.ok(), await upload.text()).toBe(true);
    const reimport = await upload.json();
    expect(reimport.id).toBe(pdfId);
    expect(reimport.cache_hit).toBe(true);
    await page.getByRole('button', { name: 'Remove', exact: true }).click();
    await page.getByRole('button', { name: 'Remove paper', exact: true }).click();
    await expect(page.locator('.document-entry')).toHaveCount(0, wait);
    await page.getByRole('button', { name: 'Open public sample' }).click();
    await expect(page.locator('.document-entry.active')).toContainText('Ready', wait);
  });

  await step('Reset local preferences and confirm no page egress or browser errors', async () => {
    await page.locator('.workspace-settings summary').click();
    await page.getByRole('button', { name: 'Reset workspace preferences' }).click();
    await expect(page.locator('html')).toHaveAttribute('data-theme', 'light');
    expect(log.external_requests).toEqual([]);
    expect(log.console_errors).toEqual([]);
  });
  log.status = 'pass';
} catch (error) {
  log.status = 'fail';
  log.error = error instanceof Error ? error.stack : String(error);
  console.error(log.error);
  if (page) await shot('failure.png').catch(() => undefined);
  process.exitCode = 1;
} finally {
  await writeLog();
  await browser?.close();
}
