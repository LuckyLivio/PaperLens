import { mkdir, readFile, writeFile } from 'node:fs/promises';
import { resolve } from 'node:path';
import { chromium, expect } from '@playwright/test';

const base = new URL(process.env.PAPERLENS_E2E_URL || 'http://127.0.0.1:8765');
if (base.hostname !== '127.0.0.1' || base.protocol !== 'http:') throw Error('Use the local workbench');
const id = 'b156a023aa9a5e33bda60489962af809a67e748797d4357c790d063739fed2d7';
const out = resolve(process.env.PAPERLENS_E2E_OUT || '../artifacts/final/browser/reading');
await mkdir(out, {recursive: true});
const questions = [
  'What is the size of DA-2K, and what is annotated?',
  'How many images and pixel pairs are in DA-2K?',
  'What type of depth annotations does DA-2K provide?',
];
const endpoint = base.origin + '/api/documents/' + id;
const slow = {timeout: 120_000};
const browser = await chromium.launch({channel: process.env.PAPERLENS_BROWSER_CHANNEL || 'msedge'});
const log = {queries: [], errors: [], external_requests: []};
try {
  const context = await browser.newContext({viewport: {width: 1920, height: 1080}});
  await context.addInitScript(() => {
    if (!localStorage.getItem('paperlens.workbench.v1')) {
      localStorage.setItem('paperlens.workbench.v1', JSON.stringify({
        theme: 'dark', method: 'paperrank-hybrid', assembly: true,
      }));
    }
  });
  await context.route('**/*', route => {
    const url = new URL(route.request().url());
    if (url.origin === base.origin || ['data:', 'blob:'].includes(url.protocol)) return route.continue();
    log.external_requests.push(url.origin);
    return route.abort();
  });
  const page = await context.newPage();
  page.on('pageerror', e => log.errors.push(String(e)));
  page.on('console', m => { if (m.type() === 'error') log.errors.push(m.text()); });
  let requests = 0;
  page.on('request', req => { if (req.url() === endpoint+'/search' && req.method() === 'POST') requests++; });
  const doc = await (await context.request.get(endpoint)).json();
  expect(doc.state).toBe('ready');
  await page.goto(base.href);
  await page.locator('.document-entry').filter({hasText: doc.name}).click();
  await expect(page.getByTestId('pdf-page').locator('canvas')).toBeVisible(slow);
  await expect(page.locator('html')).toHaveAttribute('data-theme', 'dark');
  await expect(page.getByTestId('reading-config')).toContainText('Linked evidence off');
  const advanced = page.getByRole('button', {name: 'Advanced analysis'});
  await advanced.click();
  await expect(page.getByRole('checkbox', {name: 'Assemble linked evidence'})).not.toBeChecked();
  await page.getByRole('checkbox', {name: 'Assemble linked evidence'}).check();
  await advanced.click();
  await page.reload();
  await expect(page.getByTestId('reading-config')).toContainText('Linked evidence on');
  await expect(page.getByRole('button', {name: 'Precision', exact: true})).toHaveAttribute('aria-pressed','true');
  const cards = page.getByTestId('evidence-result');
  for (const [index, query] of questions.entries()) {
    const before = requests;
    const pending = page.waitForResponse(r => r.url() === endpoint+'/search' && r.request().method() === 'POST', slow);
    await page.getByLabel('Question', {exact: true}).fill(query);
    await page.getByRole('button', {name: 'Search', exact: true}).click();
    const response = await pending;
    expect(response.status(), await response.text()).toBe(200);
    expect(response.request().postDataJSON()).toMatchObject({method:'paperrank-hybrid',limit:30,assembly:true});
    const result=await response.json();
    expect(result.results.length).toBe(result.shortlist_count);
    await expect(cards).toHaveCount(5,slow);
    const source = block => result.results.findIndex(row => row.sources.some(s => s.block_id === block));
    const countsRank = source('b0007-0004')+1;
    const relationRank = source('b0006-0013')+1;
    const listRank = source('b0015-0017')+1;
    const expected = new Set(index === 0 ? [countsRank,relationRank] : index===1 ? [countsRank,listRank] : [relationRank]);
    for (const rank of expected) expect(rank).toBeGreaterThan(0);
    const read = [];
    for (const rank of [...expected].sort((a,b)=>a-b)) {
      while (await cards.count() < rank) {
        const shown = await cards.count();
        await page.getByRole('button', {name:'Show more evidence'}).click();
        await expect(cards).toHaveCount(Math.min(shown+5,result.results.length));
      }
      const row = result.results[rank-1], card = cards.nth(rank-1);
      await expect(card).toHaveAttribute('data-paragraph-id',row.paragraph_id);
      await expect(card).toContainText(row.text.split('\n')[0].slice(0,50));
      await card.click();
      const pages = [...new Set(row.sources.map(s=>s.page_index))];
      for (const pg of pages) {
        if (pages.length>1) await card.locator('..').locator('.source-page-links').first().getByRole('button',{name:`Page ${pg+1}`,exact:true}).click();
        await expect(page.getByLabel('Page number',{exact:true})).toHaveValue(String(pg+1),slow);
        for (const s of row.sources.filter(s=>s.page_index===pg && s.bbox)) {
          await expect(page.getByTestId('pdf-highlight').and(page.locator(`[data-block-id="${s.block_id}"]`))).toBeVisible(slow);
        }
      }
      read.push({rank,id:row.paragraph_id,pages:pages.map(pg=>pg+1),source_blocks:row.sources.map(s=>s.block_id)});
    }
    const count = await cards.count();
    await expect(page.getByText('Export '+count+' shown',{exact:true})).toBeVisible();
    const download = page.waitForEvent('download',slow);
    await page.getByRole('button',{name:'JSON',exact:true}).click();
    const data = JSON.parse(await readFile(await (await download).path(),'utf8'));
    expect(data.results.map(x=>x.paragraph_id)).toEqual(result.results.slice(0,count).map(x=>x.paragraph_id));
    expect(requests-before).toBe(1);
    log.queries.push({query,first:result.results[0].paragraph_id,ranked:result.results.length,initial_visible:5,exported:count,
      counts_rank:countsRank,relation_rank:relationRank,list_rank:listRank,located:read,search_requests:requests-before,
      trace:result.results[0].retrieval,instruction:result.serving.instruction,
      observed_ranks:result.results.map((x,i)=>({rank:i+1,id:x.paragraph_id,score:x.score}))});
    await page.screenshot({path:resolve(out,'query-'+(index+1)+'.png')});
  }
  await page.getByRole('button',{name:'Quick',exact:true}).click();
  await expect(cards).toHaveCount(0);
  await expect(page.getByTestId('reading-config')).toContainText('V1 ablated');
  await expect(page.getByTestId('reading-config')).toContainText('Linked evidence on');
  expect(log.errors).toEqual([]);
  expect(log.external_requests).toEqual([]);
  log.status='pass';
} catch (err) {
  log.status='fail';
  log.failure=String(err);
  throw err;
} finally {
  await writeFile(resolve(out,'checks.json'),JSON.stringify(log,null,2)+'\n');
  await browser.close();
}
