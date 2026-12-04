import { resolve } from 'node:path';
import { expect } from '@playwright/test';
import { out, write, openBrowser, openDocument, choose, search } from './answer-presentation-lib.mjs';

const {browser,page,errors}=await openBrowser();
try {
  await openDocument(page,'C');
  await choose(page,'Precision',true);
  const measurements=[];
  for(let i=0;i<2;i++) {
    const t=performance.now();
    const {body,elapsed_ms}=await search(page,'C5','Precision',true);
    await expect(page.getByTestId('key-answer')).toBeVisible();
    const text=await page.getByTestId('key-answer').innerText();
    measurements.push({round:i+1,click_to_cards_ms:elapsed_ms,overall_ms:Math.round(performance.now()-t),
      hit:body.cache_hit,server_ms:body.timing_ms,stages_ms:body.stages_ms,text,version:body.answer.version});
  }
  expect(measurements[1].hit).toBe(true);
  expect(measurements[1].text).toBe(measurements[0].text);
  expect(errors).toEqual([]);
  await write(resolve(out,'repeated-cache.json'),measurements);
  console.log(measurements.map(m=>[m.hit,m.server_ms,m.overall_ms]));
} finally {await browser.close();}
