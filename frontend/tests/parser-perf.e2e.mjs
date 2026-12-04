// Inspect a real, ready upload on loopback. Never write its name, text or image into Git.
import { createHash } from 'node:crypto';
import { mkdir, writeFile } from 'node:fs/promises';
import { resolve } from 'node:path';
import { chromium, expect } from '@playwright/test';

const base = new URL(process.env.PAPERLENS_E2E_URL || 'http://127.0.0.1:8765');
const id = process.argv[2];
if (base.protocol !== 'http:' || base.hostname !== '127.0.0.1' || !/^[a-f0-9]{64}$/.test(id ?? '')) {
  throw Error('Provide the current upload ID and a loopback URL.');
}
const output = resolve(process.argv[3] || '../.local/parser-perf/browser');
await mkdir(output, {recursive: true});
const target = base.origin + '/api/documents/' + id;
const timeout = {timeout: 120000};
const browser = await chromium.launch({channel: process.env.PAPERLENS_BROWSER_CHANNEL || 'msedge'});
try {
  const context = await browser.newContext({viewport:{width:1440, height:900}, serviceWorkers:'block'});
  const errors = [];
  const external = [];
  await context.route('**/*', route => {
    const url = new URL(route.request().url());
    if (url.origin === base.origin || ['blob:', 'data:'].includes(url.protocol)) return route.continue();
    external.push(url.origin);
    return route.abort();
  });
  const detail = await (await context.request.get(target)).json();
  expect(detail.state).toBe('ready');
  expect(detail.parser.tier).toBe('standard');
  const runtime = detail.parser.runtime;
  const layout = runtime.onnx_sessions.find(session => session.kind === 'layout');
  expect(layout.providers).toContain('DmlExecutionProvider');
  expect(layout.adapter).toMatch(/NVIDIA GeForce RTX/);
  expect(runtime.vlm.device).toBe('gpu');
  expect(runtime.vlm.adapter).toBe(layout.adapter);
  expect(detail.parser.pages).toEqual(detail.pages.map(p => p.page_index));
  expect(detail.paragraphs.length).toBeGreaterThan(0);
  const pdf = await context.request.get(target + '/pdf');
  expect(pdf.status()).toBe(200);
  expect(pdf.headers()['content-type']).toBe('application/pdf');
  const bytes = await pdf.body();
  expect(createHash('sha256').update(bytes).digest('hex')).toBe(id);
  const part = await context.request.get(target + '/pdf', {headers:{Range:'bytes=0-7'}});
  expect(part.status()).toBe(206);
  expect(await part.body()).toEqual(bytes.subarray(0,8));
  const page = await context.newPage();
  page.on('pageerror', e => errors.push(String(e)));
  page.on('console', m => { if (m.type() === 'error') errors.push(m.text()); });
  await page.goto(base.href);
  await page.locator('.document-entry').filter({hasText:detail.name}).click();
  await expect(page.locator('.parser-info')).toContainText(detail.parser.device,timeout);
  const canvas = page.getByTestId('pdf-page').locator('canvas');
  await expect(canvas).toBeVisible(timeout);
  await expect(page.locator('.pdf-scroll')).toHaveAttribute('aria-busy','false',timeout);
  const bitmapHasInk = () => canvas.evaluate(c => {
    const copy = document.createElement('canvas');
    copy.width = 100;
    copy.height = 100;
    const ctx = copy.getContext('2d');
    ctx.drawImage(c,0,0,100,100);
    const rgba = ctx.getImageData(0,0,100,100).data;
    for (let i=0;i<rgba.length;i+=4) if (rgba[i+3] && rgba[i]<225 && rgba[i+1]<225 && rgba[i+2]<225) return true;
    return false;
  });
  await expect.poll(bitmapHasInk,timeout).toBe(true);
  await page.getByRole('button',{name:'Quick',exact:true}).click();
  const wait = page.waitForResponse(r=>r.url()===target+'/search' && r.request().method()==='POST',timeout);
  await page.getByLabel('Question', {exact:true}).fill('What method does the paper present?');
  await page.getByRole('button',{name:'Search',exact:true}).click();
  const response = await wait;
  expect(response.status()).toBe(200);
  const result = await response.json();
  expect(result.method).toBe('ablated');
  const rank = result.results.slice(0,5).findIndex(hit=>hit.sources.length===1 && hit.sources[0].bbox);
  expect(rank).toBeGreaterThanOrEqual(0);
  const hit = result.results[rank];
  const src = hit.sources[0];
  const parsed = detail.blocks.find(b=>b.block_id===src.block_id);
  expect(parsed.location.bbox).toEqual(src.bbox);
  expect(parsed.location.page_index).toBe(src.page_index);
  await page.getByTestId('evidence-result').nth(rank).click();
  await expect(page.getByLabel('Page number',{exact:true})).toHaveValue(String(src.page_index+1),timeout);
  const highlight=page.getByTestId('pdf-highlight').and(page.locator('[data-block-id="'+src.block_id+'"]'));
  await expect(highlight).toBeVisible(timeout);
  const box= await highlight.evaluate(el=>[el.style.left,el.style.top,el.style.width,el.style.height].map(x=>parseFloat(x)/100));
  const [x0,y0,x1,y1]=src.bbox;
  [x0,y0,x1-x0,y1-y0].forEach((expected,i)=>expect(box[i]).toBeCloseTo(expected,5));
  await expect.poll(bitmapHasInk,timeout).toBe(true);
  expect(errors).toEqual([]);
  expect(external).toEqual([]);
  const summary={checked_utc:new Date().toISOString(),browser:browser.version(),pages:detail.pages.length,
    pdf_http:pdf.status(),pdf_bytes:bytes.length,pdf_sha256_matches_id:true,range_http:part.status(),
    paragraphs:detail.paragraphs.length,source_blocks:detail.blocks.length,
    formulas:detail.formula_count,tables:detail.table_count,parser_name:detail.parser.name,
    parser_tier:detail.parser.tier,reported_device:detail.parser.device,
    confirmed_layout_provider:'DmlExecutionProvider',confirmed_vlm_backend:runtime.vlm.backend,
    query_method:result.method,query_server_ms:result.timing_ms,query_cache_hit:result.cache_hit,
    located_rank:rank+1,located_page:src.page_index+1,rendered_box_matches_source:true,
    browser_errors:errors.length,external_requests:external.length};
  await writeFile(resolve(output,'checks.json'),JSON.stringify(summary,null,2)+'\n');
  console.log(JSON.stringify(summary));
} finally {
  await browser.close();
}
