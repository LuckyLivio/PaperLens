import { mkdir, writeFile } from 'node:fs/promises';
import { fileURLToPath } from 'node:url';
import { resolve } from 'node:path';
import { chromium, expect } from '@playwright/test';

export const root = fileURLToPath(new URL('../../', import.meta.url));
const version = process.env.PAPERLENS_E2E_RUN || '';
if (version && !/^[a-z0-9-]+$/.test(version)) throw Error('Invalid run name');
export const out = resolve(root, 'artifacts/answer-presentation/browser',version);
export const scratch = resolve(root, '.local/answer-presentation/browser',version);
export const base = new URL(process.env.PAPERLENS_E2E_URL || 'http://127.0.0.1:8765');
if (base.hostname !== '127.0.0.1' || base.protocol !== 'http:') throw Error('Local service required');
export const slow = {timeout: 180_000};
export const documents = {
  A: ['2304.02643v1.pdf','c6ca524e47200c3e542587ca76ac1dbc89cc67340f948c819250d16fdbd90cfb'],
  B: ['2306.14289v2.pdf','499874fda6321c8e9171e9bceadc5b26bb0d5584396b56d6376173033e2e2f6d'],
  C: ['2304.07193v2.pdf','3add205547f3ece5fb1ac7a91720aa9fabf02d9cde29a096643ff022449f3e91'],
};
export const questions = {
  A1:'How many images and segmentation masks are included in SA-1B?',
  A2:'What are the three main components of SAM?',
  A3:'How does SAM handle ambiguous segmentation prompts?',
  A4:'What are the three stages of the data collection engine?',
  A5:'Which losses are combined to supervise mask prediction?',
  B1:'Which component is replaced to make SAM lightweight?',
  B2:'Why is mask decoder fine-tuning optional in MobileSAM?',
  B3:'What loss is used to distill the image embeddings?',
  B4:'How do the authors avoid repeatedly computing teacher image embeddings?',
  B5:'What fraction of SA-1B is used to train the lightweight encoder, and for how many epochs?',
  C1:'How many images are in the LVD-142M pretraining dataset?',
  C2:'How are the smaller DINOv2 models obtained from the largest model?',
  C3:'How does data processing prevent near-duplicate evaluation images from entering the training data?',
  C4:'What is the purpose of the KoLeo regularizer?',
  C5:'Which two dense prediction tasks are used to evaluate the learned features?',
};
export const write = (path, value) => writeFile(path,JSON.stringify(value,null,2)+'\n','utf8');
export async function openBrowser() {
  await Promise.all([mkdir(out,{recursive:true}),mkdir(scratch,{recursive:true})]);
  const browser = await chromium.launch({channel:process.env.PAPERLENS_BROWSER_CHANNEL || 'msedge'});
  const context = await browser.newContext({viewport:{width:1366,height:768}});
  await context.route('**/*', route => {
    const u = new URL(route.request().url());
    return (u.origin === base.origin || ['blob:','data:'].includes(u.protocol)) ? route.continue() : route.abort();
  });
  const page = await context.newPage();
  const errors=[];
  page.on('pageerror', e=>errors.push(String(e)));
  page.on('console', msg=>{ if (msg.type()==='error') errors.push(msg.text()); });
  await page.goto(base.href);
  return {browser,page,errors};
}
export async function openDocument(page, key) {
  const [name,id]=documents[key];
  const info=await (await page.request.get(base.origin+'/api/documents/'+id)).json();
  expect(info.state).toBe('ready');
  expect(info.name).toBe(name);
  await page.locator('.document-entry').filter({hasText:name}).click();
  await expect(page.getByTestId('pdf-page').locator('canvas')).toBeVisible(slow);
  return info;
}
export async function choose(page, mode, assembly) {
  await page.getByRole('button',{name:mode,exact:true}).click();
  const cfg=page.getByTestId('reading-config');
  if (!(await cfg.textContent()).includes('Linked evidence '+(assembly?'on':'off'))) {
    const advanced=page.getByRole('button',{name:'Advanced analysis'});
    await advanced.click();
    await page.getByRole('checkbox',{name:'Assemble linked evidence'}).setChecked(assembly);
    await advanced.click();
  }
  await expect(cfg).toContainText('Linked evidence '+(assembly?'on':'off'));
}
export async function search(page, code, mode, assembly) {
  const query=questions[code], id=documents[code[0]][1];
  const pending=page.waitForResponse(r=>r.url()===base.origin+'/api/documents/'+id+'/search' && r.request().method()==='POST' && r.request().postDataJSON()?.query===query,slow);
  await page.getByLabel('Question',{exact:true}).fill(query);
  const start=performance.now();
  await page.getByRole('button',{name:'Search',exact:true}).click();
  const response=await pending, body=await response.json();
  expect(response.status(),JSON.stringify(body).slice(0,600)).toBe(200);
  const payload=response.request().postDataJSON();
  expect(payload).toMatchObject({method:mode==='Quick'?'ablated':'paperrank-hybrid'});
  expect(Boolean(payload.assembly)).toBe(assembly);
  await expect(page.getByTestId('evidence-result').first()).toHaveAttribute('data-paragraph-id',body.results[0].paragraph_id,slow);
  return {body,payload,elapsed_ms:Math.round(performance.now()-start)};
}
export async function cardAt(page, rank) {
  const cards=page.getByTestId('evidence-result');
  while (await cards.count()<rank) await page.getByRole('button',{name:'Show more evidence'}).click();
  return cards.nth(rank-1);
}
