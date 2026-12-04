import { createHash } from 'node:crypto';
import { mkdir, writeFile } from 'node:fs/promises';
import { resolve } from 'node:path';
import { chromium, expect } from '@playwright/test';

const origin = new URL(process.env.PAPERLENS_E2E_URL || 'http://127.0.0.1:8765');
const mode = process.argv[2] || 'live';
if (origin.protocol !== 'http:' || origin.hostname !== '127.0.0.1'
    || !['live', 'transient', 'pending', 'missing'].includes(mode)) {
  throw new Error('Use a loopback PaperLens service and live, transient, pending, or missing.');
}

// This fixture uses the already uploaded original and its existing parsing output.
// No test uploads, reparses, or modifies the library's PDF or analysis output.
const id = 'b156a023aa9a5e33bda60489962af809a67e748797d4357c790d063739fed2d7';
const fileSize = 47_749_421;
const documentUrl = `${origin.origin}/api/documents/${id}`;
const pdfUrl = `${documentUrl}/pdf`;
const isPdfRequest = url => {
  const target = new URL(url);
  return `${target.origin}${target.pathname}` === pdfUrl;
};
const output = resolve(process.env.PAPERLENS_PREVIEW_E2E_OUT || '../.local/pdf-preview-hotfix');
await mkdir(output, { recursive: true });
const timeout = { timeout: 45_000 };
const log = { mode, pdf_sha256: id, steps: [], pdf_responses: [], browser_errors: [], external_requests: [] };
const screenshot = (page, name) => page.screenshot({path: resolve(output, `${mode}-${name}.png`), animations: 'disabled'});
const browser = await chromium.launch({ channel: process.env.PAPERLENS_BROWSER_CHANNEL || 'msedge', headless: true });
let releaseFault = false;
let injections = 0;

async function step(name, check) {
  const result = { name, status: 'running' };
  log.steps.push(result);
  const start = performance.now();
  try {
    result.details = await check();
    result.status = 'pass';
    console.log(`PASS ${name}`);
  } catch (error) {
    result.status = 'fail';
    result.error = String(error);
    throw error;
  } finally {
    result.ms = Math.round(performance.now() - start);
  }
}

try {
  log.browser = browser.version();
  const context = await browser.newContext({ viewport: { width: 1600, height: 1000 }, serviceWorkers: 'block' });
  await context.route('**/*', async route => {
    const request = route.request();
    const url = new URL(request.url());
    if (url.origin !== origin.origin && !['blob:', 'data:'].includes(url.protocol)) {
      log.external_requests.push(url.origin);
      return route.abort();
    }
    if (isPdfRequest(url) && mode === 'transient' && request.method() === 'GET' && injections === 0) {
      injections += 1;
      return route.fulfill({ status: 204 });
    }
    if (isPdfRequest(url) && ['pending', 'missing'].includes(mode) && request.method() === 'HEAD' && !releaseFault) {
      injections += 1;
      return route.fulfill({
        status: mode === 'pending' ? 409 : 404,
        headers: { 'X-PaperLens-PDF-State': mode, 'Cache-Control': 'no-store' },
      });
    }
    return route.continue();
  });
  const page = await context.newPage();
  page.on('response', response => {
    if (!isPdfRequest(response.url())) return;
    const headers = response.headers();
    log.pdf_responses.push({ method: response.request().method(), query: new URL(response.url()).search,
      range: response.request().headers().range,
      status: response.status(), content_type: headers['content-type'], content_length: headers['content-length'],
      content_range: headers['content-range'], state: headers['x-paperlens-pdf-state'] });
  });
  page.on('pageerror', error => log.browser_errors.push(String(error)));
  page.on('console', message => {
    if (message.type() !== 'error') return;
    const expectedStatus = mode === 'pending' ? 409 : mode === 'missing' ? 404 : null;
    if (expectedStatus && message.location().url && isPdfRequest(message.location().url)
      && message.text().includes(String(expectedStatus))) return;
    log.browser_errors.push(message.text());
  });

  const viewer = page.locator('.pdf-scroll');
  const pdfPage = page.getByTestId('pdf-page');
  const pageNumber = page.getByLabel('Page number');
  const canvas = pdfPage.locator('canvas');
  const pixels = () => canvas.evaluate(element => {
    // Compare the actual drawing without copying the displayed PDF into the test log.
    const miniature = document.createElement('canvas');
    miniature.width = miniature.height = 20;
    const bitmap = miniature.getContext('2d');
    bitmap.drawImage(element, 0, 0, 20, 20);
    let painted = 0;
    let signature = 1;
    for (const value of bitmap.getImageData(0, 0, 20, 20).data) {
      painted += value > 0 ? 1 : 0;
      signature = (signature * 37 + value) >>> 0;
    }
    return { width: element.width, painted, signature };
  });
  async function waitForPage(number) {
    await expect(pageNumber).toHaveValue(String(number), timeout);
    await expect(pdfPage).toHaveAttribute('data-page', String(number), timeout);
    await expect(viewer).toHaveAttribute('aria-busy', 'false', timeout);
    await expect(canvas).toBeVisible(timeout);
    await expect.poll(async () => (await pixels()).painted, timeout).toBeGreaterThan(500);
    await expect(viewer.getByRole('alert')).toHaveCount(0);
  }

  // Inspect the actual saved bytes with the browser HTTP client (independent of the fault routes).
  if (mode === 'live') {
    await step('Match full GET and ranges against the saved PDF SHA-256', async () => {
      const head = await context.request.head(pdfUrl, timeout);
      expect(head.status()).toBe(200);
      expect(head.headers()).toMatchObject({ 'content-type': 'application/pdf',
        'content-length': String(fileSize), 'accept-ranges': 'bytes' });
      expect(head.headers()['cache-control'].split(',').map(token => token.trim()).sort()).toEqual(['no-store', 'private']);
      expect((await head.body()).length).toBe(0);
      const full = await context.request.get(pdfUrl, timeout);
      expect(full.status()).toBe(200);
      expect(full.headers()).toMatchObject({ 'content-type': 'application/pdf',
        'content-length': String(fileSize), 'accept-ranges': 'bytes' });
      expect(full.headers()['cache-control'].split(',').map(token => token.trim()).sort()).toEqual(['no-store', 'private']);
      const bytes = await full.body();
      expect(bytes.length).toBe(fileSize);
      expect(bytes.subarray(0, 8).toString('ascii')).toBe('%PDF-1.5');
      expect(createHash('sha256').update(bytes).digest('hex')).toBe(id);
      const prefix = await context.request.get(pdfUrl, { headers: { Range: 'bytes=0-31' }, ...timeout });
      expect(prefix.status()).toBe(206);
      expect(prefix.headers()).toMatchObject({ 'content-type': 'application/pdf', 'content-length': '32',
        'content-range': `bytes 0-31/${fileSize}` });
      expect(await prefix.body()).toEqual(bytes.subarray(0, 32));
      const suffix = await context.request.get(pdfUrl, { headers: { Range: 'bytes=-32' }, ...timeout });
      expect(suffix.status()).toBe(206);
      expect(suffix.headers()['content-range']).toBe(`bytes ${fileSize - 32}-${fileSize - 1}/${fileSize}`);
      expect(await suffix.body()).toEqual(bytes.subarray(-32));
      const invalid = await context.request.get(pdfUrl, { headers: { Range: `bytes=${fileSize}-` }, ...timeout });
      expect(invalid.status()).toBe(416);
      expect(invalid.headers()['content-range']).toContain(`*/${fileSize}`);
      return { head: head.status(), full: full.status(), bytes: bytes.length, header: '%PDF-1.5',
        prefix: prefix.headers()['content-range'], suffix: suffix.headers()['content-range'], invalid: invalid.status() };
    });
  }

  const detail = await context.request.get(documentUrl, timeout);
  expect(detail.status()).toBe(200);
  const doc = await detail.json();
  expect(doc.id).toBe(id);
  await page.goto(origin.origin);
  await page.locator('.document-entry').filter({ hasText: doc.name }).click(timeout);

  if (mode === 'pending' || mode === 'missing') {
    await step('Show the original-file state without issuing a PDF.js GET', async () => {
      await expect(viewer.getByText(mode === 'pending' ? /Saving the original PDF/i : /Original PDF is missing/i)).toBeVisible(timeout);
      expect(injections).toBeGreaterThan(0);
      expect(log.pdf_responses.filter(row => row.method === 'GET')).toHaveLength(0);
      await screenshot(page, 'file-state');
      releaseFault = true;
      if (mode === 'missing') await viewer.getByRole('button', { name: 'Reload PDF' }).click(timeout);
      await waitForPage(1);
      return { injected_preflight_count: injections };
    });
  }

  await step(mode === 'transient' ? 'Recover from one injected HTTP 204' : 'Render the existing PDF in Edge', async () => {
    await waitForPage(1);
    expect(log.pdf_responses.some(row => row.method === 'HEAD' && row.status === 200)).toBe(true);
    expect(log.pdf_responses.some(row => row.method === 'GET' && row.status === 200)).toBe(true);
    expect(log.pdf_responses.some(row => row.method === 'GET' && row.status === 206 && row.range)).toBe(true);
    if (mode === 'transient') {
      expect(injections).toBe(1);
      const interrupted = log.pdf_responses.findIndex(row => row.method === 'GET' && row.status === 204);
      expect(interrupted).toBeGreaterThanOrEqual(0);
      expect(log.pdf_responses.slice(interrupted + 1).some(row => row.method === 'GET' && row.status === 200 && row.query)).toBe(true);
    }
    await screenshot(page, 'preview');
    return { fault_injection: mode !== 'live', page: 1 };
  });

  if (mode === 'live') {
    await step('Turn the page, zoom, and confirm the existing MinerU result', async () => {
      const firstPage = await pixels();
      const detection = page.getByRole('button', { name: 'Show detected boxes' });
      await detection.click(timeout);
      const detected = page.getByTestId('pdf-detected-box').first();
      await expect(detected).toBeVisible(timeout);
      const detectedId = await detected.getAttribute('data-block-id');
      expect(doc.blocks.some(block => block.block_id === detectedId && block.location?.page_index === 0)).toBe(true);
      await screenshot(page, 'mineru-boxes');
      await detection.click(timeout);
      await page.getByRole('button', {name: 'Next page'}).click(timeout);
      await waitForPage(2);
      await expect.poll(async () => (await pixels()).signature, timeout).not.toBe(firstPage.signature);
      const beforeZoom = await pixels();
      await page.getByRole('button', {name: 'Zoom in'}).click(timeout);
      await expect(page.getByLabel('Zoom level')).toHaveText('115%', timeout);
      await waitForPage(2);
      await expect.poll(async () => (await pixels()).width, timeout).toBeGreaterThan(beforeZoom.width);
      expect(doc).toMatchObject({ state: 'ready', page_count: 30, parser: { name: 'MinerU', tier: 'standard' } });
      expect(doc.paragraphs.length).toBeGreaterThan(0);
      return { page: 2, zoom: '115%', parser: doc.parser.name, tier: doc.parser.tier,
        pages: doc.page_count, paragraphs: doc.paragraphs.length, detected_block_id: detectedId,
        elapsed_seconds: doc.elapsed_seconds };
    });

    if (process.env.PAPERLENS_PREVIEW_SKIP_SEARCH !== '1') {
      await step('Run real default-model search and highlight a located training-data passage', async () => {
        const health = await context.request.get(`${origin.origin}/api/health`).then(r => r.json());
        expect(health.default_method).toBe('ablated');
        await expect(page.getByLabel('Ranking method')).toHaveValue('ablated', timeout);
        const question = 'What images were the final student models trained on in Depth Anything V2?';
        await page.getByLabel('Question', { exact: true }).fill(question);
        const response = page.waitForResponse(r => r.url() === `${documentUrl}/search` && r.request().method() === 'POST', timeout);
        await page.getByRole('button', { name: 'Search', exact: true }).click(timeout);
        const returned = await response;
        expect(returned.status()).toBe(200);
        const result = await returned.json();
        expect(result).toMatchObject({ method: 'ablated', serving: { method: 'ablated', checkpoint: 'ablated.pt' } });
        const row = result.results.find(hit => /pseudo.labeled/i.test(hit.text)
          && /student/i.test(hit.text) && hit.sources[0]?.bbox);
        expect(row, 'Expected a located passage about pseudo-labeled images in the actual top results').toBeTruthy();
        const source = row.sources[0];
        await page.getByTestId('evidence-result').and(page.locator(`[data-paragraph-id="${row.paragraph_id}"]`)).click(timeout);
        await waitForPage(source.page_index + 1);
        await expect(page.getByTestId('pdf-highlight').and(page.locator(`[data-block-id="${source.block_id}"]`))).toBeVisible(timeout);
        await screenshot(page, 'highlight');
        return { method: result.method, checkpoint: result.serving.checkpoint, cache_hit: result.cache_hit,
          elapsed_ms: result.timing_ms, hits: result.results.length,
          rank: result.results.indexOf(row) + 1, paragraph: row.paragraph_id,
          page: source.page_index + 1, block: source.block_id, bbox: source.bbox };
      });
    }
  }

  await step('No unexpected browser errors or external requests', () => {
    expect(log.browser_errors).toEqual([]);
    expect(log.external_requests).toEqual([]);
  });
} finally {
  try {
    await writeFile(resolve(output, `${mode}-steps.json`), `${JSON.stringify(log, null, 2)}\n`);
  } finally {
    await browser.close();
  }
}
