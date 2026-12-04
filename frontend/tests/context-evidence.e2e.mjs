import { mkdir, readFile, writeFile } from 'node:fs/promises';
import { resolve } from 'node:path';
import { chromium, expect } from '@playwright/test';

const stage = process.argv[2] || 'after';
if (!['before', 'after', 'group'].includes(stage)) throw Error('Choose before, after or group');
const root = resolve(import.meta.dirname, '../..');
const out = resolve(process.env.PAPERLENS_CONTEXT_E2E_OUT || resolve(root, 'artifacts/v5/browser'));
await mkdir(out, { recursive: true });
const origin = new URL(process.env.PAPERLENS_E2E_URL || 'http://127.0.0.1:8765');
if (origin.protocol !== 'http:' || origin.hostname !== '127.0.0.1') throw Error('Local workbench required');
const id = 'b156a023aa9a5e33bda60489962af809a67e748797d4357c790d063739fed2d7';
const api = `${origin.origin}/api/documents/${id}`;
const question = 'What are the three stages in the training pipeline?';
const slow = { timeout: 180_000 };
const browser = await chromium.launch({ channel: process.env.PAPERLENS_BROWSER_CHANNEL || 'msedge', headless: true });

async function verifyLongTable(page) {
  // An observed table used for source-navigation QA, separate from retrieval evaluation.
  const query = 'How do AdaBins, P3Depth and NeWCRFs compare on RMSE and AbsRel?';
  await page.getByRole('button', { name: 'Advanced analysis' }).click();
  await page.getByLabel('Ranking method').selectOption('bm25');
  await page.getByRole('checkbox', { name: 'Assemble linked evidence' }).check();
  await page.getByLabel('Question', { exact: true }).fill(query);
  const search = page.waitForResponse(r => r.url() === api + '/search', slow);
  await page.getByRole('button', { name: 'Search', exact: true }).click();
  const response = await search;
  expect(response.status()).toBe(200);
  const result = await response.json();
  const hit = result.results.find(row => row.assembly_part_count > 1);
  expect(hit, 'expected a ranked segment of a long source table').toBeTruthy();
  const card = page.getByTestId('evidence-result').and(page.locator(`[data-paragraph-id="${hit.paragraph_id}"]`));
  const group = card.locator('..').locator('.linked-passages');
  const load = page.waitForResponse(r => r.url().startsWith(api + '/evidence-group?'), slow);
  await group.locator('summary').click();
  const members = await load;
  expect(members.status()).toBe(200);
  const { parts } = await members.json();
  expect(parts).toHaveLength(hit.assembly_part_count);
  const segments = group.locator('section');
  await expect(segments).toHaveCount(parts.length);
  const locations = [];
  for (const [i, part] of parts.entries()) {
    await expect(segments.nth(i).locator('p')).toHaveText(part.text);
    await expect(segments.nth(i).locator('b')).toContainText(part.paragraph_id === hit.paragraph_id ? 'Ranked passage' : 'Additional context (unscored here)');
    const source = part.sources.find(entry => entry.bbox);
    await segments.nth(i).getByRole('button', { name: `Page ${source.page_index + 1}`, exact: true }).click();
    await expect(page.getByTestId('pdf-highlight').and(page.locator(`[data-block-id="${source.block_id}"]`))).toBeVisible(slow);
    locations.push({ id: part.paragraph_id, block: source.block_id, page: source.page_index + 1 });
  }
  return { document: id, query, method: result.method, group: hit.assembly_group_id, ranked: hit.paragraph_id, locations };
}

async function verify() {
  const context = await browser.newContext({ viewport: { width: 1920, height: 1080 } });
  const page = await context.newPage();
  const errors = [];
  page.on('pageerror', error => errors.push(String(error)));
  page.on('console', message => { if (message.type() === 'error') errors.push(message.text()); });
  const meta = await context.request.get(api);
  expect(meta.status()).toBe(200);
  const doc = await meta.json();
  expect(doc.id).toBe(id);
  expect(doc.state).toBe('ready');
  await page.goto(origin.href);
  await page.locator('.document-entry').filter({ hasText: doc.name }).click(slow);
  await expect(page.getByTestId('pdf-page').locator('canvas')).toBeVisible(slow);
  if (stage === 'group') {
    const checked = await verifyLongTable(page);
    expect(errors).toEqual([]);
    await writeFile(resolve(out, 'depth-linked-table.json'), JSON.stringify({ ...checked, console_errors: errors }, null, 2) + '\n');
    console.log('PASS: Full grouped source is readable and locatable from one returned table segment.');
    return;
  }
  if (stage === 'before') {
    const analysis = page.getByRole('button', { name: 'Advanced analysis' });
    if (await analysis.isVisible()) {
      await analysis.click();
      await page.getByRole('checkbox', { name: 'Assemble linked evidence' }).uncheck();
    }
    await page.getByLabel('Ranking method').selectOption('paperrank-hybrid');
  } else {
    await expect(page.getByRole('button', { name: 'Quick', exact: true })).toHaveAttribute('aria-pressed', 'true');
    await expect(page.getByLabel('Ranking method')).toBeHidden();
    await expect(page.getByTestId('reading-config')).toContainText('Linked evidence off');
    await page.getByRole('button', { name: 'Precision', exact: true }).click();
    await expect(page.getByTestId('reading-config')).toContainText('PaperRank Hybrid');
    await expect(page.getByTestId('reading-config')).toContainText('Linked evidence off');
    await page.getByRole('button', { name: 'Advanced analysis' }).click();
    await expect(page.getByRole('checkbox', { name: 'Assemble linked evidence' })).not.toBeChecked();
    await page.getByRole('checkbox', { name: 'Assemble linked evidence' }).check();
    await expect(page.getByRole('checkbox', { name: 'Assemble linked evidence' })).toBeChecked();
    await page.getByRole('button', { name: 'Advanced analysis' }).click();
  }
  await page.getByLabel('Question', { exact: true }).fill(question);
  const pending = page.waitForResponse(r => r.url() === api + '/search' && r.request().method() === 'POST', slow);
  await page.getByRole('button', { name: 'Search', exact: true }).click();
  const response = await pending;
  expect(response.status(), await response.text()).toBe(200);
  const result = await response.json();
  await writeFile(resolve(out, `depth-q3-${stage}.json`), JSON.stringify(result, null, 2) + '\n');
  expect(result.method).toBe('paperrank-hybrid');
  const lead = result.results[0];
  const card = page.getByTestId('evidence-result').first();
  await expect(card).toHaveAttribute('data-paragraph-id', lead.paragraph_id, slow);
  await card.click();
  await expect(page.getByLabel('Page number')).toHaveValue('6', slow);
  await expect(page.locator('.pdf-scroll')).toHaveAttribute('aria-busy', 'false', slow);
  const highlights = page.getByTestId('pdf-highlight');
  const geometry = [];
  for (const src of lead.sources.filter(s => s.page_index === 5 && s.bbox)) {
    const box = highlights.and(page.locator(`[data-block-id="${src.block_id}"]`));
    await expect(box).toBeVisible(slow);
    const actual = await box.evaluate(el => {
      const r = el.getBoundingClientRect(), p = el.parentElement.getBoundingClientRect();
      return [(r.left - p.left) / p.width, (r.top - p.top) / p.height,
        (r.right - p.left) / p.width, (r.bottom - p.top) / p.height];
    });
    actual.forEach((value, i) => expect(Math.abs(value - src.bbox[i])).toBeLessThan(.004));
    geometry.push({ block: src.block_id, page: src.page_index + 1, expected: src.bbox, browser: actual });
  }
  await page.screenshot({ path: resolve(out, `depth-q3-${stage}.png`), animations: 'disabled' });
  if (stage === 'before') {
    expect(lead.text.trim()).toMatch(/three steps:$/i);
    expect(lead.sources).toHaveLength(1);
  } else {
    const list = lead.original_parts.filter(part => part.role === 'list_item');
    expect(list).toHaveLength(3);
    expect(list[0].text).toMatch(/teacher.+synthetic images/i);
    expect(list[1].text).toMatch(/pseudo depth.+unlabeled real images/i);
    expect(list[2].text).toMatch(/student.+generalization/i);
    for (const item of list) await expect(card.locator('.evidence-text')).toContainText(item.text);
    expect(lead.sources).toHaveLength(4);
    expect(new Set(geometry.map(x => JSON.stringify(x.browser))).size).toBe(4);
    await expect(highlights).toHaveCount(4);
    expect(result.reconstruction.assembly).toMatch(/^before_(recall|rerank)$/);
    const fragments = card.locator('..').locator('.original-fragments').last();
    await fragments.locator('summary').click();
    await expect(fragments.locator('.original-fragment')).toHaveCount(4);
    for (const [index, part] of lead.original_parts.entries()) {
      await fragments.locator('.original-fragment').nth(index).getByRole('button').click();
      await expect(highlights).toHaveCount(1);
      await expect(highlights).toHaveAttribute('data-block-id', part.source.block_id);
    }
    await card.click();
    await expect(highlights).toHaveCount(4);
    await fragments.locator('summary').click();
    await expect(card.getByTestId('hybrid-trace')).toBeHidden();
    await page.getByRole('button', {name: 'Advanced analysis'}).click();
    await expect(card.getByTestId('hybrid-trace')).toContainText('Final #1');
    const downloads = {};
    for (const format of ['JSON', 'Markdown']) {
      const download = page.waitForEvent('download', slow);
      await page.getByRole('button', {name: format, exact: true}).click();
      const saved = await download;
      expect(await saved.failure()).toBeNull();
      downloads[format] = await readFile(await saved.path(), 'utf8');
    }
    const exported = JSON.parse(downloads.JSON);
    expect(exported.assembly).toBe(result.reconstruction.assembly);
    expect(exported.results[0]).toMatchObject({
      paragraph_id: lead.paragraph_id, text: lead.text, score: lead.score, sources: lead.sources, original_parts: lead.original_parts,
    });
    for (const item of list) expect(downloads.Markdown).toContain(item.text.match(/(?:teacher|depth|student)/i)[0]);
    await writeFile(resolve(out, 'depth-q3-after-checks.json'), JSON.stringify({
      browser: browser.version(), document: doc.id, query: question, stage: result.reconstruction.assembly,
      first_ranked_id: lead.paragraph_id, geometry, linked_list_items: list.map(item => item.text),
      individual_highlights_checked: 4, exports_checked: ['JSON','Markdown'], console_errors: errors,
    }, null, 2) + '\n');
  }
  expect(errors).toEqual([]);
  console.log(JSON.stringify({ stage, rank: 1, text: lead.text, regions: lead.sources.length, timing: result.timing_ms }, null, 2));
}
try {
  await verify();
} finally {
  await browser.close();
}
