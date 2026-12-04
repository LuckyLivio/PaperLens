import { createHash } from 'node:crypto';
import { mkdir, readFile, writeFile } from 'node:fs/promises';
import { resolve } from 'node:path';
import { chromium, expect } from '@playwright/test';

const origin = new URL(process.env.PAPERLENS_E2E_URL || 'http://127.0.0.1:8772');
const pdf = process.env.PAPERLENS_E2E_PDF || 'E:/PaperLensCache/release/P17-1099.pdf';
const mode = process.argv[2] || 'search';
if (origin.hostname !== '127.0.0.1' || origin.protocol !== 'http:' || !['import', 'search', 'restart'].includes(mode)) {
  throw new Error('Specify a loopback service and import, search, or restart.');
}
const output = resolve(process.env.PAPERLENS_RELEASE_E2E_OUT || '../artifacts/release/after');
await mkdir(output, { recursive: true });
const hash = createHash('sha256').update(await readFile(pdf)).digest('hex');
const endpoint = `${origin.origin}/api/documents/${hash}`;
const sourceQuestion = 'How does the coverage mechanism discourage repeating the same content?';
const log = { mode, pdf_sha256: hash, steps: [], console_errors: [], expected_errors: [], external_requests: [] };
const browser = await chromium.launch({ channel: 'msedge' });
const page = await browser.newPage({ viewport: { width: 1920, height: 1080 }, acceptDownloads: true });
page.on('request', request => {
  if (!request.url().startsWith(`${origin.origin}/`) && !/^(blob|data):/.test(request.url())) {
    log.external_requests.push(request.url());
  }
});
page.on('pageerror', error => log.console_errors.push(String(error)));
page.on('console', message => {
  if (message.type() !== 'error') return;
  if (mode === 'import' && message.text().includes('415') && message.location().url.endsWith('/api/documents')) {
    log.expected_errors.push(message.text());
  } else {
    log.console_errors.push(message.text());
  }
});

const pdfPage = page.getByTestId('pdf-page');
const screenshot = name => page.screenshot({ path: resolve(output, `${name}.png`), animations: 'disabled' });
const save = () => writeFile(resolve(output, `cold-${mode}-steps.json`), `${JSON.stringify(log, null, 2)}\n`);
async function step(name, action) {
  const current = { name, status: 'running' };
  log.steps.push(current);
  const start = performance.now();
  try {
    current.result = await action();
    current.status = 'pass';
  } catch (error) {
    current.status = 'fail';
    current.error = String(error);
    throw error;
  } finally {
    current.ms = Math.round(performance.now() - start);
    await save();
  }
}

async function upload(file) {
  const response = page.waitForResponse(r => r.url() === `${origin.origin}/api/documents` && r.request().method() === 'POST');
  await page.locator('input[type=file]').setInputFiles(file);
  return await response;
}

async function canvas() {
  await expect(pdfPage.locator('canvas')).toBeVisible({ timeout: 30_000 });
  await expect(page.locator('.pdf-scroll')).toHaveAttribute('aria-busy', 'false', { timeout: 30_000 });
}

try {
  await page.goto(origin.origin);
  if (mode === 'import') {
    await step('Reject damaged PDF in an empty library', async () => {
      const library = await page.request.get(`${origin.origin}/api/documents`).then(r => r.json());
      expect(library.documents).toEqual([]);
      await expect(page.getByRole('button', { name: 'Import PDF' }).first()).toBeVisible();
      await screenshot('cold-empty');
      const invalid = await upload({ name: 'invalid.pdf', mimeType: 'application/pdf', buffer: Buffer.from('%PDF-not-a-document') });
      expect(invalid.status()).toBe(415);
      await expect(page.getByRole('alert').first()).toBeVisible();
      await screenshot('invalid-pdf');
      return { error: (await invalid.json()).detail };
    });
    await step('Cold upload enters the real local MinerU queue', async () => {
      const response = await upload(pdf);
      expect(response.status()).toBe(201);
      const first = await response.json();
      expect(first).toMatchObject({ id: hash, state: 'queued', cache_hit: false });
      const states = [first.state];
      let result;
      await expect.poll(async () => {
        result = await page.request.get(endpoint).then(r => r.json());
        if (states.at(-1) !== result.state) {
          states.push(result.state);
          if (result.state === 'parsing') await screenshot('cold-parsing');
        }
        return result.state;
      }, { timeout: 480_000, intervals: [250, 750, 1500] }).toBe('ready');
      expect(result.parser).toMatchObject({ name: 'MinerU', tier: 'basic', model_source: 'local' });
      expect(states).toEqual(['queued', 'parsing', 'ready']);
      expect(result.cached).toBe(false);
      await canvas();
      await screenshot('cold-ready');
      return { states, parser: result.parser, pages: result.page_count, formulas: result.formula_count, tables: result.table_count };
    });
  } else {
    await step('Display the cold-parsed public PDF', async () => {
      const result = await page.request.get(endpoint).then(r => r.json());
      expect(result).toMatchObject({ id: hash, state: 'ready', page_count: 11 });
      await canvas();
    });
    if (mode === 'restart') {
      await step('Reuse the PDF and parse cache after service restart', async () => {
        const response = await upload(pdf);
        expect(response.status()).toBe(201);
        const doc = await response.json();
        expect(doc).toMatchObject({ id: hash, state: 'ready', cache_hit: true });
        return { id: doc.id, cache_hit: doc.cache_hit, elapsed_seconds: doc.elapsed_seconds };
      });
    } else {
      await step('Compare same-candidate real Qwen and V2-B scores and locate evidence', async () => {
        const method = page.getByLabel('Ranking method');
        await page.getByRole('button', { name: 'Advanced analysis' }).click();
        await expect(method).toHaveValue('ablated');
        await method.selectOption('paperrank-v2-uniform');
        await page.getByLabel('Question', { exact: true }).fill(sourceQuestion);
        const response = page.waitForResponse(r => r.url() === `${endpoint}/search` && r.request().method() === 'POST');
        await page.getByRole('button', { name: 'Search', exact: true }).click();
        const raw = await response;
        expect(raw.ok()).toBe(true);
        const measured = await raw.json();
        const params = raw.request().postDataJSON();
        expect(measured).toMatchObject({ method: 'paperrank-v2-uniform', cache_hit: false, serving: {
          checkpoint: 'selected_random_only.pt', candidate_profile: 'raw', feature_pipeline: 'v2',
          weights_sha256: '46020db14ec1ab541f079778182cb264447d4206f8b515cdb2de0da3f88a1090', residual_alpha: 0.08,
        } });
        for (const hit of measured.results) {
          expect(hit.score).toBeCloseTo(hit.comparison.qwen_cosine + hit.comparison.residual, 6);
        }
        await expect(page.getByRole('button', { name: 'Qwen baseline' })).toBeVisible();
        const selected = measured.results.find(row => row.sources.some(source => source.page_index === 3 && source.bbox)
          && /coverage|attend/i.test(row.text));
        expect(selected).toBeTruthy();
        await page.getByTestId('evidence-result').filter({ hasText: selected.text.slice(0, 60) }).click();
        await canvas();
        await expect(page.getByLabel('Page number')).toHaveValue('4');
        await expect(page.getByTestId('pdf-highlight').first()).toBeVisible();
        await screenshot('cold-v2-coverage');
        await page.getByRole('button', { name: 'Qwen baseline' }).click();
        await expect(page.getByTestId('evidence-result').first()).toHaveAttribute('data-paragraph-id', measured.qwen_results[0].paragraph_id);
        const repeat = await page.request.post(`${endpoint}/search`, { data: params }).then(r => r.json());
        expect(repeat.cache_hit).toBe(true);
        expect(repeat.results).toEqual(measured.results);
        return { question: sourceQuestion, first_ms: measured.timing_ms, cache_ms: repeat.timing_ms,
          device: measured.model.embedding_device, serving: measured.serving, selected,
          v2: measured.results.map(row => ({ id: row.paragraph_id, score: row.score, ...row.comparison })),
          qwen: measured.qwen_results.map(row => ({ id: row.paragraph_id, score: row.score, ...row.comparison })) };
      });
    }
  }
  await step('No unexpected browser errors or external requests', () => {
    expect(log.console_errors).toEqual([]);
    expect(log.external_requests).toEqual([]);
  });
} finally {
  await save();
  await browser.close();
}
