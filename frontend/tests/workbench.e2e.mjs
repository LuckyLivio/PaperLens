import { createHash } from 'node:crypto';
import { access, mkdir, readFile, writeFile } from 'node:fs/promises';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { chromium, expect } from '@playwright/test';

const project = resolve(dirname(fileURLToPath(import.meta.url)), '../..');
const origin = new URL(process.env.PAPERLENS_E2E_URL || 'http://127.0.0.1:8765');
const pdf = process.env.PAPERLENS_E2E_PDF;
const question = process.env.PAPERLENS_E2E_QUESTION;
const ranker = process.env.PAPERLENS_E2E_METHOD || 'paperrank';
const uniform = ranker === 'paperrank-v2-uniform';
const isV2 = uniform || ranker === 'paperrank-v2';
const v2Info = uniform ? 'v2_uniform' : 'v2';
const v2Label = uniform ? 'PaperRank V2 uniform' : 'PaperRank V2';
const cacheOnly = process.env.PAPERLENS_E2E_CACHE_CHECK === '1';
const resume = process.env.PAPERLENS_E2E_RESUME === '1';
const rankGate = process.env.PAPERLENS_E2E_RANK_GATE;
const expectedText = (process.env.PAPERLENS_E2E_EXPECT_TEXT || '').split('|').map(text => text.trim()).filter(Boolean);
const phase08Tag = process.env.PAPERLENS_E2E_PHASE08_TAG;
const crossPageTarget = process.env.PAPERLENS_E2E_PHASE08_CROSS_PAGE;
if (origin.hostname !== '127.0.0.1' || origin.protocol !== 'http:' || !pdf || !question) {
  throw new Error('Set PAPERLENS_E2E_PDF and PAPERLENS_E2E_QUESTION for a real PDF at the loopback app.');
}
if (phase08Tag && !/^[a-zA-Z0-9-]+$/.test(phase08Tag)) throw new Error('Invalid Phase 08 output tag.');

const mode = cacheOnly ? 'restart-cache' : resume ? 'resume-upload' : 'fresh-upload';
const output = process.env.PAPERLENS_E2E_OUT ? resolve(process.env.PAPERLENS_E2E_OUT)
  : phase08Tag ? resolve(project, 'artifacts', 'v3', 'browser', phase08Tag) : isV2
  ? resolve(project, 'artifacts', 'v2', 'browser', uniform ? `${mode}-uniform` : mode)
  : resolve(project, 'artifacts', cacheOnly ? 'browser-cache' : resume ? 'browser-resumed' : 'browser');
const temporary = resolve(process.env.PAPERLENS_BROWSER_TEMP || join(project, '.browser-temp'));
await Promise.all([mkdir(output, { recursive: true }), mkdir(temporary, { recursive: true })]);
Object.assign(process.env, { TEMP: temporary, TMP: temporary, TMPDIR: temporary });

const time = () => new Date().toISOString();
const log = { started_at: time(), mode, pdf_sha256: createHash('sha256').update(await readFile(pdf)).digest('hex'), ranker, steps: [], external_requests: [], console_errors: [] };
const wait = { timeout: 120_000 };
const analysisWait = { timeout: Number(process.env.PAPERLENS_E2E_PARSE_TIMEOUT || 540_000) };
let browser;
let page;

async function step(name, callback, recordResult = true) {
  const start = performance.now();
  const started = { name, status: 'running', at: time() };
  log.steps.push(started);
  await saveLog();
  console.log(`[${started.at}] ${name}`);
  try {
    const result = await callback();
    Object.assign(started, { status: 'pass', seconds: (performance.now() - start) / 1000 });
    if (recordResult && result !== undefined) started.result = result;
    return result;
  } catch (error) {
    Object.assign(started, { status: 'fail', seconds: (performance.now() - start) / 1000, error: String(error) });
    throw error;
  } finally {
    await saveLog();
  }
}

function saveLog() {
  return writeFile(join(output, 'steps.json'), JSON.stringify(log, null, 2) + '\n');
}

async function screenshot(name) {
  await page.screenshot({ path: join(output, name), animations: 'disabled' });
}

async function canvasReady() {
  await expect(page.getByTestId('pdf-page').locator('canvas')).toBeVisible(wait);
  await expect(page.locator('.pdf-scroll')).toHaveAttribute('aria-busy', 'false', wait);
  await expect(page.locator('.pdf-scroll [role=alert]')).toHaveCount(0);
}

async function triggerDownload(button, filename) {
  const pending = page.waitForEvent('download', wait);
  await button.click();
  const download = await pending;
  await download.saveAs(join(output, filename));
  const content = await readFile(join(output, filename), 'utf8');
  expect(content.trim().length).toBeGreaterThan(10);
  return content;
}

function boxAtAngle(rect, rotation) {
  const [left, top, right, bottom] = rect;
  return rotation === 90 ? [1 - bottom, left, 1 - top, right] : rect;
}

async function verifyHighlight(source, rotation = 0) {
  const overlay = page.getByTestId('pdf-highlight').filter({
    visible: true,
  }).and(page.locator(`[data-block-id=${JSON.stringify(source.block_id)}]`)).first();
  await expect(overlay).toBeVisible(wait);
  const actual = await overlay.evaluate(element => {
    const box = element.getBoundingClientRect();
    const paper = element.parentElement.getBoundingClientRect();
    return [
      (box.left - paper.left) / paper.width, (box.top - paper.top) / paper.height,
      (box.right - paper.left) / paper.width, (box.bottom - paper.top) / paper.height,
    ];
  });
  boxAtAngle(source.bbox, rotation).forEach((expected, index) => expect(actual[index]).toBeCloseTo(expected, 2));
  return actual;
}

try {
  const channel = process.env.PAPERLENS_BROWSER_CHANNEL || 'msedge';
  browser = await chromium.launch({ channel, headless: true });
  log.browser = { channel, version: browser.version() };
  const context = await browser.newContext({
    viewport: { width: 1920, height: 1080 },
    acceptDownloads: true,
    permissions: ['clipboard-read', 'clipboard-write'],
    serviceWorkers: 'block',
  });
  await context.route('**/*', route => {
    const url = new URL(route.request().url());
    if (url.origin === origin.origin || url.protocol === 'data:' || url.protocol === 'blob:') return route.continue();
    log.external_requests.push(url.origin);
    return route.abort();
  });
  page = await context.newPage();
  page.on('pageerror', error => log.console_errors.push(String(error)));
  page.on('console', message => {
    if (message.type() === 'error') log.console_errors.push(message.text());
  });

  await step('Connect to local workbench', async () => {
    await page.goto(origin.href);
    await expect(page.getByText('Local workspace', { exact: true })).toBeVisible(wait);
    await page.getByRole('button', { name: 'Advanced analysis' }).click();
    await expect(page.locator('#method')).toContainText(/PaperRank/i);
    if (isV2) {
      await expect(page.getByLabel('Ranking method')).toHaveValue('ablated');
    }
  });

  const documentStep = cacheOnly ? 'Recover cached document after restart'
    : resume ? 'Resume the previously uploaded PDF'
    : 'Upload a fresh public PDF and wait for local parsing';
  const doc = await step(documentStep, async () => {
    const list = await (await context.request.get(new URL('/api/documents', origin).href)).json();
    let item = list.documents.find(document => document.id === log.pdf_sha256);
    if (cacheOnly || resume) {
      expect(item, 'The library is missing the previous upload').toBeDefined();
      if (cacheOnly) expect(item.state).toBe('ready');
      await page.locator('.document-list').getByRole('button', { name: new RegExp(escapeRegExp(item.name)) }).click();
    } else {
      expect(item, 'Fresh upload already exists in the library').toBeUndefined();
      const pending = page.waitForResponse(response => response.url().endsWith('/api/documents') && response.request().method() === 'POST', wait);
      await page.getByLabel('Select PDF file').setInputFiles(pdf);
      const response = await pending;
      expect(response.ok(), await response.text()).toBeTruthy();
      item = await response.json();
      expect(item.id).toBe(log.pdf_sha256);
    }
    await expect(page.locator('.document-entry.active')).toContainText(/Ready|Failed/, analysisWait);
    await expect(page.locator('.document-entry.active')).toContainText('Ready');
    const detailUrl = new URL(`/api/documents/${item.id}`, origin).href;
    const detail = await (await context.request.get(detailUrl)).json();
    expect(detail.state).toBe('ready');
    expect(detail.paragraphs.length).toBeGreaterThan(0);
    expect(detail.pages.length).toBeGreaterThan(1);
    log.document = { id: detail.id, pages: detail.pages.length, paragraphs: detail.paragraphs.length, parser: detail.parser };
    return detail;
  }, false);

  await step('Render PDF with visible text and navigate pages', async () => {
    await canvasReady();
    const nonWhite = await page.getByTestId('pdf-page').locator('canvas').evaluate(canvas => {
      const context = canvas.getContext('2d');
      if (!context || !canvas.width || !canvas.height) return false;
      const pixels = context.getImageData(0, 0, canvas.width, canvas.height).data;
      return pixels.some((value, index) => index % 4 === 0 && value < 150);
    });
    expect(nonWhite).toBe(true);
    await page.getByRole('button', { name: 'Next page' }).click();
    await expect(page.getByLabel('Page number', { exact: true })).toHaveValue('2');
    await canvasReady();
    await page.getByRole('button', { name: 'Previous page' }).click();
    await expect(page.getByLabel('Page number', { exact: true })).toHaveValue('1');
    await canvasReady();
  });

  if (rankGate) {
    await step('Wait for formal experiment completion and local PaperRank availability', async () => {
      await expect.poll(async () => {
        if (!(await access(rankGate).then(() => true, () => false))) return false;
        const url = new URL('/api/health', origin).href;
        const health = await (await context.request.get(url)).json();
        return health.methods.some(method => method.id === ranker && method.available);
      }, { timeout: 3_600_000, intervals: [5000] }).toBe(true);
      await page.reload();
      await expect(page.getByText('Local workspace', { exact: true })).toBeVisible(wait);
    });
  }

  const response = await step('Run PaperRank search in the workbench', async () => {
    await page.getByLabel('Ranking method').selectOption(ranker);
    await page.getByLabel('Question', { exact: true }).fill(question);
    const pending = page.waitForResponse(response => response.url().endsWith('/search') && response.request().method() === 'POST', wait);
    await page.getByRole('button', { name: 'Search', exact: true }).click();
    const network = await pending;
    expect(network.ok(), await network.text()).toBeTruthy();
    const result = await network.json();
    expect(result.method).toBe(ranker);
    if (ranker === 'paperrank') {
      expect(result.model?.weights_sha256).toMatch(/^[a-f0-9]{64}$/);
      expect(result.model?.weights_loaded).toContain('paperrank');
    }
    expect(result.results.length).toBeGreaterThan(0);
    await expect(page.getByTestId('evidence-result')).toHaveCount(result.results.length, wait);
    log.search = { query: result.query, method: result.method, timing_ms: result.timing_ms, model: result.model, top_ids: result.results.map(passage => passage.paragraph_id) };
    if (expectedText.length) {
      const matchIndex = result.results.findIndex(passage => expectedText.every(text => passage.text.includes(text)));
      log.search.text_check = {
        phrases: expectedText,
        first_matching_rank: matchIndex < 0 ? null : matchIndex + 1,
      };
    }
    return result;
  }, false);

  if (isV2) {
    await step('Compare Qwen and V2 with shared scores and original sources', async () => {
      const model = response.model?.[v2Info];
      expect(model?.weights_sha256).toMatch(/^[a-f0-9]{64}$/);
      expect(model?.weights_loaded).toBe(true);
      expect(response.qwen_results.length).toBe(response.results.length);
      expect(response.candidate_count).toBe(doc.paragraphs.length);
      for (const hit of response.results) {
        expect(Math.abs(hit.comparison.residual)).toBeLessThanOrEqual(model.alpha + 1e-6);
        expect(hit.comparison.qwen_cosine + hit.comparison.residual).toBeCloseTo(hit.score, 6);
      }
      await page.getByRole('button', { name: 'Qwen baseline', exact: true }).click();
      const first = page.getByTestId('evidence-result').first();
      await expect(first).toHaveAttribute('data-paragraph-id', response.qwen_results[0].paragraph_id);
      await expect(first.getByTestId('ranking-comparison')).toContainText('Qwen #1');
      await expect(first.getByTestId('ranking-comparison')).toContainText('Cosine');
      await expect(first.getByTestId('ranking-comparison')).toContainText('Residual');
      await first.click();
      const source = response.qwen_results[0].sources[0];
      await expect(page.getByLabel('Page number', { exact: true })).toHaveValue(String(source.page_index + 1), wait);
      await canvasReady();
      if (source.bbox) await verifyHighlight(source);
      await screenshot('qwen-baseline.png');
      await page.getByRole('button', { name: v2Label, exact: true }).click();
      await expect(first).toHaveAttribute('data-paragraph-id', response.results[0].paragraph_id);
      return {
        first_qwen: response.qwen_results[0].paragraph_id,
        first_v2: response.results[0].paragraph_id,
        candidate_count: response.candidate_count,
      };
    });
  }

  await step('Click a passage and verify its source overlay through zoom and rotation', async () => {
    const index = response.results.findIndex(passage => passage.sources[0]?.bbox);
    expect(index).toBeGreaterThanOrEqual(0);
    const passage = response.results[index];
    const source = passage.sources[0];
    await page.getByTestId('evidence-result').nth(index).click();
    await expect(page.getByLabel('Page number', { exact: true })).toHaveValue(String(source.page_index + 1), wait);
    await canvasReady();
    const initial = await verifyHighlight(source);
    const paper = page.getByTestId('pdf-page');
    const initialSize = await paper.boundingBox();
    await screenshot('evidence.png');
    await page.getByRole('button', { name: 'Zoom in' }).click();
    await expect(page.getByLabel('Zoom level')).toHaveText('115%');
    await canvasReady();
    await expect.poll(async () => (await paper.boundingBox()).width / initialSize.width).toBeCloseTo(1.15, 2);
    const zoom = await verifyHighlight(source);
    await page.getByRole('button', { name: 'Rotate clockwise' }).click();
    await canvasReady();
    await expect.poll(async () => {
      const rotatedSize = await paper.boundingBox();
      return rotatedSize.height / rotatedSize.width;
    }).toBeCloseTo(initialSize.width / initialSize.height, 2);
    const rotated = await verifyHighlight(source, 90);
    await screenshot('rotated-highlight.png');
    return { paragraph_id: passage.paragraph_id, source, normalized_overlay: { initial, zoom, rotated } };
  });

  for (let quarterTurn = 0; quarterTurn < 3; quarterTurn++) {
    await page.getByRole('button', { name: 'Rotate clockwise' }).click();
  }
  await page.getByRole('button', { name: 'Fit width' }).click();
  await canvasReady();

  if (!cacheOnly) {
    await step('Download Markdown and JSON with original sources', async () => {
      const json = JSON.parse(await triggerDownload(page.getByRole('button', { name: 'JSON', exact: true }), 'evidence.json'));
      const markdown = await triggerDownload(page.getByRole('button', { name: 'Markdown', exact: true }), 'evidence.md');
      expect(JSON.stringify(json)).toContain(response.results[0].paragraph_id);
      expect(markdown).toContain(question);
      if (isV2) {
        expect(json.results[0].comparison).toEqual(response.results[0].comparison);
        expect(markdown).toContain('PaperRank V2');
      }
      return { json: 'evidence.json', markdown: 'evidence.md' };
    });

    await step('Verify extracted formula renders and links to original page', async () => {
      await page.getByRole('button', { name: /^Formulas/ }).click();
      const rendered = page.locator('.extract-card').filter({ has: page.locator('.katex') }).first();
      await expect(rendered).toBeVisible();
      await rendered.getByRole('button', { name: 'Copy LaTeX' }).click();
      await expect(rendered.getByText('Copied LaTeX')).toBeVisible();
      await rendered.getByRole('button', { name: /^Page / }).click();
      await canvasReady();
      await screenshot('formulas.png');
      return { formula_count: await page.locator('.extract-card').count() };
    });

    const tableStep = crossPageTarget ? 'Inspect an extracted table and download CSV'
      : 'Inspect an extracted table, chart its data and download CSV';
    await step(tableStep, async () => {
      await page.getByRole('button', { name: /^Tables/ }).click();
      const locator = crossPageTarget ? page.getByRole('button', { name: 'CSV', exact: true })
        : page.locator('select:enabled');
      const card = page.locator('.table-card').filter({ has: locator }).first();
      await expect(card).toBeVisible();
      await card.getByRole('button', { name: /^Page / }).click();
      await canvasReady();
      const column = card.getByLabel('Chart column', { exact: true });
      const chartable = await column.isEnabled();
      if (chartable) {
        await column.selectOption({ index: 1 });
        await expect(card.getByRole('figure', { name: /^Bar chart/ })).toBeVisible();
      }
      await card.getByRole('button', { name: 'Edit cells', exact: true }).click();
      await expect(card.getByLabel('Row 1, column 1', { exact: true })).toBeVisible();
      await card.getByRole('button', { name: 'Done editing', exact: true }).click();
      const csv = await triggerDownload(card.getByRole('button', { name: 'CSV', exact: true }), 'table.csv');
      await screenshot('table.png');
      return { tables: await page.locator('.table-card').count(), csv_chars: csv.length, chart_rendered: chartable };
    });

    await step('Reimport the same PDF and reuse the ready document', async () => {
      const pending = page.waitForResponse(response => response.url().endsWith('/api/documents') && response.request().method() === 'POST', wait);
      await page.getByLabel('Select PDF file').setInputFiles(pdf);
      const upload = await pending;
      expect(upload.ok()).toBeTruthy();
      const item = await upload.json();
      expect(item.id).toBe(doc.id);
      expect(item.state).toBe('ready');
      const list = await (await context.request.get(new URL('/api/documents', origin).href)).json();
      expect(list.documents.filter(document => document.id === item.id)).toHaveLength(1);
    });
  } else {
    await screenshot('restart-cache.png');
  }

  if (phase08Tag) {
    await step('Switch from original PDF segments to reconstructed passages', async () => {
      await page.getByRole('button', { name: 'Evidence', exact: true }).click();
      await expect(page.getByTestId('candidate-profile')).toContainText('Original PDF segments');
      const option = page.getByLabel('Reconstruct PDF paragraphs', { exact: true });
      await expect(option).not.toBeChecked();
      await option.check();
      await page.getByLabel('Ranking method').selectOption('paperrank-v2-uniform');
      const pending = page.waitForResponse(response => response.url().endsWith('/search') && response.request().method() === 'POST', wait);
      await page.getByRole('button', { name: 'Search', exact: true }).click();
      const search = await pending;
      expect(search.ok(), await search.text()).toBeTruthy();
      const assessment = await search.json();
      expect(assessment.reconstruction.mode).toBe('reconstructed');
      expect(assessment.reconstruction.raw_count).toBe(doc.paragraphs.length);
      expect(assessment.model.v2_uniform.weights_loaded).toBe(true);
      expect(assessment.candidate_count).toBe(assessment.reconstruction.candidate_count);
      expect(assessment.qwen_results.length).toBe(assessment.results.length);
      await expect(page.getByTestId('candidate-profile')).toContainText('Reconstructed passages', wait);
      await expect(page.getByTestId('evidence-result')).toHaveCount(assessment.results.length, wait);
      const original = new Map([
        ...doc.blocks.map(block => [block.block_id, block.location]),
        ...doc.paragraphs.flatMap(paragraph => paragraph.sources.map(source => [source.block_id, source])),
      ]);
      for (const hit of [...assessment.results, ...assessment.qwen_results]) {
        expect(hit.original_parts.length).toBeGreaterThan(0);
        for (const source of hit.sources) expect(source).toEqual(original.get(source.block_id));
      }
      for (const hit of assessment.results) {
        expect(hit.comparison.qwen_cosine + hit.comparison.residual).toBeCloseTo(hit.score, 6);
      }
      const display = page.getByTestId('evidence-result');
      const index = assessment.results.findIndex(hit => crossPageTarget
        ? hit.paragraph_id === crossPageTarget : hit.sources.some(source => source.bbox));
      expect(index).toBeGreaterThanOrEqual(0);
      const matched = assessment.results[index];
      const evidenceButton = display.nth(index);
      await evidenceButton.click();
      await canvasReady();
      const fragments = evidenceButton.locator('..').locator('.original-fragments');
      await fragments.locator('summary').click();
      const part = matched.original_parts.findIndex(item => item.source?.bbox);
      expect(part).toBeGreaterThanOrEqual(0);
      const source = matched.original_parts[part].source;
      await fragments.locator('.original-fragment').nth(part).getByRole('button', { name: /^Page / }).click();
      await expect(page.getByLabel('Page number', { exact: true })).toHaveValue(String(source.page_index + 1), wait);
      await canvasReady();
      await verifyHighlight(source);
      await screenshot('reconstructed.png');
      const pageOverlays = [];
      if (crossPageTarget) {
        const sourcesByPage = new Map(matched.sources.filter(item => item.bbox).map(item => [item.page_index, item]));
        expect(sourcesByPage.size).toBeGreaterThan(1);
        const pageLinks = evidenceButton.locator('..').locator('.source-page-links');
        for (const [pageIndex, location] of sourcesByPage) {
          await pageLinks.getByRole('button', { name: `Page ${pageIndex + 1}`, exact: true }).click();
          await expect(page.getByLabel('Page number', { exact: true })).toHaveValue(String(pageIndex + 1), wait);
          await canvasReady();
          pageOverlays.push({ page_index: pageIndex, source: location, overlay: await verifyHighlight(location) });
          await screenshot(`cross-page-${pageIndex + 1}.png`);
        }
      }
      const exported = JSON.parse(await triggerDownload(page.getByRole('button', { name: 'JSON', exact: true }), 'reconstructed-evidence.json'));
      expect(exported.profile).toBe('reconstructed');
      expect(exported.results[index].sources).toEqual(matched.sources);
      expect(exported.results[index].original_parts).toEqual(matched.original_parts);
      return {
        mode: assessment.reconstruction.mode, model: assessment.method, timing_ms: assessment.timing_ms,
        original_candidates: doc.paragraphs.length, new_candidates: assessment.candidate_count,
        original_parts: matched.original_parts, verified_source: source, page_overlays: pageOverlays,
      };
    });

    await step('Use the frozen PDF policy and inspect separate benchmark results', async () => {
      const health = await (await context.request.get(new URL('/api/health', origin).href)).json();
      expect(health.default_method).toBe('ablated');
      const policy = health.model.v2_pdf;
      expect(policy).toBeDefined();
      await page.getByLabel('Ranking method').selectOption('paperrank-v2-pdf');
      await expect(page.getByLabel('Reconstruct PDF paragraphs', { exact: true })).toBeDisabled();
      const pending = page.waitForResponse(response => response.url().endsWith('/search') && response.request().method() === 'POST', wait);
      await page.getByRole('button', { name: 'Search', exact: true }).click();
      const network = await pending;
      expect(network.ok(), await network.text()).toBeTruthy();
      const selected = await network.json();
      expect(selected.reconstruction.mode).toBe(policy.profile);
      expect(selected.model.v2_pdf.weights_loaded).toBe(true);
      expect(selected.model.v2_pdf.weights_sha256).toBe(policy.weights_sha256);
      for (const hit of selected.results) {
        expect(Math.abs(hit.comparison.residual)).toBeLessThanOrEqual(policy.alpha + 1e-6);
        expect(hit.comparison.qwen_cosine + hit.comparison.residual).toBeCloseTo(hit.score, 6);
      }
      if (!policy.alpha) {
        expect(selected.results.map(hit => hit.paragraph_id)).toEqual(selected.qwen_results.map(hit => hit.paragraph_id));
      }
      await page.getByRole('button', { name: 'Model laboratory', exact: true }).click();
      await expect(page.getByRole('heading', { name: 'QASPER evaluation' })).toBeVisible(wait);
      await expect(page.getByRole('heading', { name: 'Real PDF evaluation' })).toBeVisible(wait);
      const qasper = page.getByRole('region', { name: 'QASPER holdout', exact: true });
      const pdfBenchmark = page.getByRole('region', { name: 'Real PDF holdout', exact: true });
      await expect(qasper.getByRole('table').filter({ hasText: 'MRR' }).first()).toBeVisible();
      await expect(qasper).toContainText('1,113 questions');
      await expect(pdfBenchmark.getByRole('table').filter({ hasText: 'MRR@30' })).toBeVisible();
      await expect(pdfBenchmark).toContainText(/paper-clustered 95% CI/i);
      await screenshot('experiments.png');
      return { model: selected.model.v2_pdf, profile: selected.reconstruction, timing_ms: selected.timing_ms };
    });
  }

  await step('Verify workbench requested no external origin and emitted no browser errors', () => {
    expect(log.external_requests).toEqual([]);
    expect(log.console_errors).toEqual([]);
  });
  log.status = 'pass';
} catch (error) {
  log.status = 'fail';
  log.error = error instanceof Error ? error.stack : String(error);
  console.error(log.error);
  if (page) await screenshot('failure.png').catch(() => undefined);
  process.exitCode = 1;
} finally {
  log.finished_at = time();
  await saveLog();
  await browser?.close();
}

function escapeRegExp(value) {
  return value.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
}
