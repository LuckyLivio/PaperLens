import { resolve } from 'node:path';
import { expect } from '@playwright/test';
import { out, write, openBrowser, openDocument, choose, search, cardAt, slow, questions } from './answer-presentation-lib.mjs';

const {browser,page,errors}=await openBrowser();
const log={};
try {
  const doc=await openDocument(page,'A');
  await choose(page,'Precision',false);
  for (const code of ['A2','A3']) {
    const {body,payload,elapsed_ms}=await search(page,code,'Precision',false);
    const rank=1+body.results.findIndex(row => code==='A2'
      ? row.sources.some(s=>s.page_index===4) && /prompt encoder/i.test(row.text) && /mask decoder/i.test(row.text)
      : row.sources.some(s=>s.page_index===1) && /shirt/i.test(row.text) && /mask/i.test(row.text));
    expect(rank,'Expected passage in original rankings').toBeGreaterThan(0);
    const row=body.results[rank-1], card=await cardAt(page,rank);
    const element=card.locator('.evidence-text');
    expect(await element.textContent()).toBe(row.text);
    const key=(code==='A2'?/image encoder/i:/multiple (?:valid |output )?masks/i).exec(row.text);
    const measure=()=>element.evaluate((el,offset)=>{
      const rect=el.getBoundingClientRect(), range=document.createRange();
      range.setStart(el.firstChild,offset);range.setEnd(el.firstChild,Math.min(offset+7,el.textContent.length));
      const key=range.getBoundingClientRect();
      let y0=0,y1=innerHeight,scroller=el.parentElement;
      while (scroller) {
        if (/auto|scroll|hidden/.test(getComputedStyle(scroller).overflowY)) {
          const r=scroller.getBoundingClientRect();y0=Math.max(y0,r.top);y1=Math.min(y1,r.bottom);
        }
        scroller=scroller.parentElement;
      }
      return {viewport:[innerWidth,innerHeight],paragraph_y:[rect.top,rect.bottom],key_y:[key.top,key.bottom],visible_window:[y0,y1],key_visible:key.top>=y0 && key.bottom<=y1};
    },key?.index ?? Math.max(0,row.text.length-8));
    const beforeSelecting=await measure();
    await page.screenshot({path:resolve(out,'before-'+code+'-results.png')});
    await card.click();
    const pg=code==='A2'?5:2;
    await expect(page.getByLabel('Page number',{exact:true})).toHaveValue(String(pg),slow);
    await expect(page.getByTestId('pdf-highlight').first()).toBeVisible(slow);
    const afterSelecting=await measure();
    await page.screenshot({path:resolve(out,'before-'+code+'-source.png')});
    log[code]={doc:doc.id,query:questions[code],elapsed_ms,payload,rank,row,
      rendered_text:await element.textContent(),matches_api:true,key_text:key?.[0] || null,
      beforeSelecting,afterSelecting,
      highlight_blocks:await page.getByTestId('pdf-highlight').evaluateAll(els=>els.map(e=>e.dataset.blockId)),
      response_order:body.results.map((r,i)=>({rank:i+1,id:r.paragraph_id,page:r.sources.map(s=>s.page_index+1),score:r.score}))};
    await write(resolve(out,'before.json'),log);
    console.log(code,rank,JSON.stringify(beforeSelecting),JSON.stringify(afterSelecting));
  }
  expect(errors).toEqual([]);
} finally {await browser.close();}
