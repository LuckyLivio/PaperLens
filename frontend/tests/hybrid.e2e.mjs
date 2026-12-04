import { revealEvidence } from './evidence-pages.mjs';
// Browser acceptance on the existing Depth Anything V2 document and its reported query.
import { mkdir, readFile, writeFile } from 'node:fs/promises';
import { resolve } from 'node:path';
import { chromium, expect } from '@playwright/test';

const root = resolve(import.meta.dirname, '../..');
const origin = new URL(process.env.PAPERLENS_E2E_URL || 'http://127.0.0.1:8765');
if (origin.protocol !== 'http:' || origin.hostname !== '127.0.0.1') throw Error('Local workbench required');
const base = resolve(root, 'artifacts/v4/depth');
const original = JSON.parse(await readFile(resolve(base, 'diagnosis.json'), 'utf8'));
const prior = new Map((await readFile(resolve(base, 'candidate_rankings.jsonl'), 'utf8')).trim().split('\n')
  .map(line => { const row = JSON.parse(line); return [row.paragraph_id, row]; }));
const gold = 'p0005-0012';
const source = prior.get(gold).sources[0];
const api = `${origin.origin}/api/documents/${original.document_sha256}`;
const question = original.query;
const out = resolve(process.env.PAPERLENS_HYBRID_E2E_OUT || resolve(root, 'artifacts/v4/browser'));
await mkdir(out, { recursive: true });
const slow = { timeout: 120_000 };
const report = { document: original.document_sha256, query: question, steps: [], console_errors: [], external: [] };
const searchRuns = {};
let browser, page;

async function step(name, fn) {
  const row = { name };
  report.steps.push(row);
  const start = performance.now();
  try {
    row.result = await fn();
    row.status = 'pass';
  } catch (error) {
    row.error = String(error);
    row.status = 'fail';
    throw error;
  } finally {
    row.ms = Math.round(performance.now() - start);
    console.log(`${row.status} ${name}`);
  }
}

async function uiSearch(method) {
  await page.getByLabel('Ranking method').selectOption(method);
  await page.getByLabel('Question', { exact: true }).fill(question);
  const pending = page.waitForResponse(r => r.url() === api + '/search' && r.request().method() === 'POST', slow);
  await page.getByRole('button', { name: 'Search', exact: true }).click();
  const response = await pending;
  expect(response.status(), await response.text()).toBe(200);
  const result = await response.json();
  expect(result.method).toBe(method);
  expect(result.query).toBe(question);
  await revealEvidence(page, result.results.length, slow);
  return result;
}

async function exportResults(buttonName) {
  const pending = page.waitForEvent('download', slow);
  await page.getByRole('button', { name: buttonName, exact: true }).click();
  const download = await pending;
  expect(await download.failure()).toBeNull();
  return readFile(await download.path(), 'utf8');
}

async function locateGold() {
  const card = page.getByTestId('evidence-result').and(page.locator(`[data-paragraph-id="${gold}"]`));
  await card.click();
  await expect(page.getByLabel('Page number')).toHaveValue(String(source.page_index + 1), slow);
  await expect(page.locator('.pdf-scroll')).toHaveAttribute('aria-busy', 'false', slow);
  const pageBox = page.getByTestId('pdf-page');
  await expect(pageBox.locator('canvas')).toBeVisible(slow);
  const highlight = page.getByTestId('pdf-highlight').and(page.locator(`[data-block-id="${source.block_id}"]`));
  await expect(highlight).toBeVisible(slow);
  const actual = await highlight.evaluate(el => {
    const box = el.getBoundingClientRect(), page = el.parentElement.getBoundingClientRect();
    return [(box.left - page.left) / page.width, (box.top - page.top) / page.height,
      (box.right - page.left) / page.width, (box.bottom - page.top) / page.height];
  });
  actual.forEach((value, i) => expect(Math.abs(value - source.bbox[i])).toBeLessThan(.004));
  return actual;
}

try {
  const channel = process.env.PAPERLENS_BROWSER_CHANNEL || 'msedge';
  browser = await chromium.launch({ channel, headless: true });
  report.browser = { channel, version: browser.version() };
  const context = await browser.newContext({ viewport: { width: 1920, height: 1080 },
    acceptDownloads: true, serviceWorkers: 'block' });
  await context.route('**/*', route => {
    const url = new URL(route.request().url());
    if (url.origin === origin.origin || ['blob:', 'data:'].includes(url.protocol)) return route.continue();
    report.external.push(url.origin);
    return route.abort();
  });
  page = await context.newPage();
  page.on('pageerror', error => report.console_errors.push(String(error)));
  page.on('console', msg => { if (msg.type() === 'error') report.console_errors.push(msg.text()); });
  await step('Open the existing PDF in the actual reader', async () => {
    const detail = await context.request.get(api);
    expect(detail.status()).toBe(200);
    const doc = await detail.json();
    expect(doc.id).toBe(original.document_sha256);
    expect(doc.state).toBe('ready');
    await page.goto(origin.href);
    await page.locator('.document-entry').filter({ hasText: doc.name }).click(slow);
    await expect(page.getByTestId('pdf-page').locator('canvas')).toBeVisible(slow);
    await page.getByRole('button', { name: 'Advanced analysis' }).click();
    await expect(page.getByLabel('Ranking method')).toHaveValue('ablated', slow);
    return { name: doc.name, pages: doc.page_count, parser: doc.parser.name };
  });
  for (const method of ['qwen-hybrid', 'paperrank-hybrid']) {
    await step(`Verify ${method} joint scores, shortlist, source and exports`, async () => {
      const data = await uiSearch(method);
      searchRuns[method] = data;
      const serving = data.serving;
      const semantic = method === 'paperrank-hybrid' ? 'paperrank-v2-uniform' : 'qwen';
      expect(serving).toMatchObject({ method, semantic_method: semantic, rrf_k: 60,
        candidate_profile: 'reconstructed', feature_pipeline: 'bm25-rrf-cross-encoder-v1' });
      if (method === 'paperrank-hybrid') expect(serving.weights_sha256).toBe(original.configurations[semantic].weights_sha256);
      expect(serving.reranker.revision).toMatch(/^[0-9a-f]{40}$/);
      expect(data.reconstruction.candidate_count).toBe(prior.size);
      expect([20, 30]).toContain(data.shortlist_count);
      expect(data.shortlist_count).toBe(serving.budget);
      await expect(page.getByTestId('candidate-profile')).toContainText(`${serving.budget} jointly scored`);
      const jsonExport = JSON.parse(await exportResults('JSON'));
      expect(jsonExport).toMatchObject({ method, profile: 'reconstructed', query: question });
      expect(jsonExport.results).toHaveLength(data.results.length);
      const markdown = await exportResults('Markdown');
      expect(markdown).toContain(method);
      let previous = Infinity;
      for (const [i, hit] of data.results.entries()) {
        const key = hit.paragraph_id, trace = hit.retrieval, reference = prior.get(key);
        expect(trace).toMatchObject({ bm25_rank: reference.methods.bm25.rank,
          semantic_rank: reference.methods[semantic].rank, final_rank: i + 1 });
        expect(trace.rrf_score).toBeCloseTo(1 / (60 + trace.bm25_rank) + 1 / (60 + trace.semantic_rank), 12);
        expect(original.rrf[serving.budget].top_ids[method === 'paperrank-hybrid' ? 'bm25_uniform' : 'bm25_qwen'][trace.fusion_rank - 1]).toBe(key);
        expect(Number.isFinite(hit.score)).toBe(true);
        expect(hit.score).toBe(trace.reranker_score);
        expect(hit.score).toBeLessThanOrEqual(previous);
        previous = hit.score;
        expect(hit.sources).toEqual(reference.sources);
        const card = page.getByTestId('evidence-result').nth(i);
        await expect(card).toHaveAttribute('data-paragraph-id', key);
        await expect(card.getByTestId('hybrid-trace')).toContainText(`BM25 #${trace.bm25_rank}`);
        await expect(card.getByTestId('hybrid-trace')).toContainText(`Fusion #${trace.fusion_rank} → Final #${i + 1} · Yes−no logit ${hit.score.toFixed(3)}`);
        expect(jsonExport.results[i]).toMatchObject({ paragraph_id: key, score: hit.score, sources: hit.sources, retrieval: trace });
        expect(markdown).toContain(`RRF #${trace.fusion_rank} · yes−no logit ${hit.score.toFixed(5)}`);
      }
      const goldHit = data.results.find(row => row.paragraph_id === gold);
      const renderedBox = goldHit ? await locateGold() : null;
      await page.screenshot({ path: resolve(out, `${method}.png`), animations: 'disabled' });
      const fullResponse = await context.request.post(api + '/search', { ...slow, data: {
        method, query: question, reconstruction: true, limit: 30,
      } });
      expect(fullResponse.status()).toBe(200);
      const full = await fullResponse.json();
      expect(full.results).toHaveLength(serving.budget);
      expect(full.results.slice(0, data.results.length)).toEqual(data.results);
      return { method, serving, cache_hit: data.cache_hit, server_ms: data.timing_ms,
        gold_visible_rank: goldHit?.retrieval.final_rank ?? null, gold_bbox: renderedBox,
        gold_rank_in_shortlist: full.results.find(hit => hit.paragraph_id === gold)?.retrieval.final_rank ?? null,
        distractor_rank_in_shortlist: full.results.find(hit => hit.paragraph_id === 'p0009-0002')?.retrieval.final_rank ?? null,
        full_shortlist_results: full.results.map(hit => ({ id: hit.paragraph_id, ...hit.retrieval })) };
    });
  }
  await step('Compare serving identities and verify a repeat query', async () => {
    const a = searchRuns['qwen-hybrid'], b = searchRuns['paperrank-hybrid'];
    for (const key of ['budget', 'reranker', 'candidate_sha256', 'instruction', 'selection_sha256', 'embedding_revision']) {
      expect(a.serving[key]).toBeDefined();
      expect(a.serving[key]).toEqual(b.serving[key]);
    }
    const repeated = await uiSearch(b.method);
    expect(repeated.cache_hit).toBe(true);
    expect(repeated.results).toEqual(b.results);
    return { shortlist: a.shortlist_count, repeated_server_ms: repeated.timing_ms };
  });
  await step('Locate the reference even if a new method misses the first screen', async () => {
    let method = 'paperrank-hybrid';
    if (!searchRuns[method].results.some(hit => hit.paragraph_id === gold)) {
      method = 'bm25';
      await page.getByLabel('Ranking method').selectOption(method);
      await page.getByLabel('Reconstruct PDF paragraphs').check();
      await uiSearch(method);
    }
    const box = await locateGold();
    await page.screenshot({ path: resolve(out, 'depth-original-location.png'), animations: 'disabled' });
    return { method, page: source.page_index + 1, block: source.block_id, rendered_normalized_bbox: box };
  });
  expect(report.console_errors).toEqual([]);
  expect(report.external).toEqual([]);
  report.status = 'pass';
} catch (error) {
  report.status = 'fail';
  if (page) await page.screenshot({ path: resolve(out, 'failure.png') }).catch(() => {});
  throw error;
} finally {
  await writeFile(resolve(out, 'steps.json'), JSON.stringify(report, null, 2) + '\n');
  await browser?.close();
}
