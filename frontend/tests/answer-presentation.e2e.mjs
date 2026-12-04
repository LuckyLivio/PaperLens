import { readFile, rename } from 'node:fs/promises';
import { createHash } from 'node:crypto';
import { resolve } from 'node:path';
import { expect } from '@playwright/test';
import { root, out, scratch, questions, documents, slow, write, openBrowser, openDocument, choose, search, cardAt } from './answer-presentation-lib.mjs';

// The reference is frozen before the first search. Its answer text is never sent to PaperLens.
const frozen = await readFile(resolve(root, 'artifacts/answer-presentation/reference.json'));
const referenceHash = createHash('sha256').update(frozen).digest('hex');
const reference = JSON.parse(frozen);
expect(reference.questions.map(q=>q.id)).toEqual(Object.keys(questions));
for (const q of reference.questions) expect(questions[q.id]).toBe(q.question);
const settings = [['Quick',false],['Precision',false],['Precision',true]];
const cases = Object.keys(questions).flatMap(id=>settings.map(([mode,assembly])=>({id,mode,assembly,
  run_id:id+'-'+mode.toLowerCase()+'-'+(assembly?'on':'off')})));
const recordsFile=resolve(out,'queries.json');
let rows=[];
const filter=process.env.PAPERLENS_E2E_CASES;
if (filter) {
  try {rows=JSON.parse(await readFile(recordsFile,'utf8'));} catch (err) {if(err.code!=='ENOENT') throw err;}
}
const requested=new Set((filter||'').split(',').filter(Boolean));
if (filter) for (const name of requested) expect(cases.some(c=>c.run_id===name),'Unknown case '+name).toBe(true);
const {browser,page,errors}=await openBrowser();
const panel=page.getByTestId('key-answer');
const now=()=>Math.round(performance.now());

async function persist(row) {
  rows=rows.filter(r=>r.run_id!==row.run_id).concat(row);
  rows.sort((a,b)=>cases.findIndex(c=>c.run_id===a.run_id)-cases.findIndex(c=>c.run_id===b.run_id));
  const tmp=recordsFile+'.tmp';
  await write(tmp,rows);
  await rename(tmp,recordsFile);
  console.log(row.run_id,row.function_result,row.answer_status || '',row.elapsed_ms || '',row.errors.join('; ').slice(0,220));
}
function normalized(text) {return text.replace(/\s+/g,' ').trim();}
async function measure(locator) {
  return locator.evaluateAll(els=>els.map(el=>{
    const range=document.createRange();
    range.selectNodeContents(el);
    const rects=Array.from(range.getClientRects()).filter(r=>r.width>0 && r.height>0);
    let top=0,bottom=innerHeight,left=0,right=innerWidth;
    for(let p=el.parentElement;p;p=p.parentElement) {
      const style=getComputedStyle(p),r=p.getBoundingClientRect();
      if(/auto|scroll|hidden/.test(style.overflowY)) {top=Math.max(top,r.top);bottom=Math.min(bottom,r.bottom);}
      if(/auto|scroll|hidden/.test(style.overflowX)) {left=Math.max(left,r.left);right=Math.min(right,r.right);}
    }
    const visible=rects.filter(r=>r.top>=top-1 && r.bottom<=bottom+1 && r.left>=left-1 && r.right<=right+1);
    return {fully_visible:rects.length>0 && visible.length===rects.length,visible_rects:visible.length,total_rects:rects.length,
      y:rects.length?[Math.round(rects[0].top),Math.round(rects.at(-1).bottom)]:null,clip_y:[top,bottom]};
  }));
}
async function locate(pageNumber, sourceList, button) {
  await button.click();
  await expect(page.getByLabel('Page number',{exact:true})).toHaveValue(String(pageNumber),slow);
  const current=page.getByTestId('pdf-page');
  await expect(current.locator('canvas')).toHaveAttribute('aria-label','PDF page '+pageNumber,slow);
  const expected=sourceList.filter(s=>s.page_index+1===pageNumber && s.bbox);
  expect(expected.length,'Expected a PDF source box').toBeGreaterThan(0);
  const marks=page.getByTestId('pdf-highlight');
  await expect(marks).toHaveCount(new Set(expected.map(s=>s.block_id+':'+s.bbox.join(','))).size,slow);
  const boxes=await marks.evaluateAll(els=>els.map(el=>{
    const r=el.getBoundingClientRect(),p=el.parentElement.getBoundingClientRect();
    return {block_id:el.dataset.blockId,bbox:[(r.left-p.left)/p.width,(r.top-p.top)/p.height,(r.right-p.left)/p.width,(r.bottom-p.top)/p.height]};
  }));
  for(const s of expected) {
    const found=boxes.find(b=>b.block_id===s.block_id && b.bbox.every((v,i)=>Math.abs(v-s.bbox[i])<0.003));
    expect(found,'PDF canvas source '+s.block_id+' at '+s.bbox.join(',')).toBeTruthy();
  }
  return {page:pageNumber,boxes:boxes.map(b=>({...b,bbox:b.bbox.map(x=>+x.toFixed(5))})),expected};
}
function timings(body) {
  return Object.fromEntries(Object.entries(body).filter(([k])=>/timing|elapsed|latency|cache_hit|index_ms|stages_ms/.test(k)));
}
let currentDoc;
try {
  for(const test of cases) {
    if(filter&&!requested.has(test.run_id)) continue;
    const {id,mode,assembly,run_id}=test, doc=id[0];
    const row={...test,method:mode==='Quick'?'ablated':'paperrank-hybrid',question:questions[id],
      document:documents[doc][0],document_id:documents[doc][1],reference_sha256:referenceHash,items:[],
      errors:[],started_utc:new Date().toISOString(),content_result:'pending independent comparison with frozen PDF reference'};
    const errCount=errors.length;
    try {
      const wide=['A1','B2','B4','C1','C4'].includes(id);
      row.viewport=wide?{width:1920,height:1080}:{width:1366,height:768};
      await page.setViewportSize(row.viewport);
      if(doc!==currentDoc) {
        await openDocument(page,doc);
        row.old_answer_after_document_switch=await panel.count();
        if(row.old_answer_after_document_switch) row.errors.push('Old answer retained on document switch');
        currentDoc=doc;
      }
      await choose(page,mode,assembly);
      row.old_answer_after_mode_or_assembly_switch=await panel.count();
      if(row.old_answer_after_mode_or_assembly_switch) row.errors.push('Old answer retained on mode/assembly switch');
      const t=now(),{body,payload,elapsed_ms}=await search(page,id,mode,assembly);
      await expect(panel).toBeVisible(slow);
      row.elapsed_ms=now()-t;
      row.click_to_ranked_dom_ms=elapsed_ms;
      expect(body.query).toBe(questions[id]);
      row.actual_request=payload;
      row.response_timing=timings(body);
      row.answer_timing=body.stages_ms?.answer ?? null;
      row.config_label=await page.getByTestId('reading-config').innerText();
      row.actual_method=body.method;
      row.answer_version=body.answer.version;
      row.candidate_profile=body.reconstruction;
      row.document_version=body.serving.document_json_sha256;
      row.candidate_version=body.serving.candidate_sha256;
      row.answer_status=await panel.getAttribute('data-status');
      const items=panel.getByTestId('answer-item');
      const firstScreen=items.locator('.answer-text');
      const measured=await measure((await items.count())?firstScreen:panel);
      row.first_screen=measured;
      row.answer_fully_first_screen=measured.length>0 && measured.every(m=>m.fully_visible);
      if(!row.answer_fully_first_screen) row.errors.push('Rendered answer text extends beyond initial visible area');
      row.answer_text=(await firstScreen.allInnerTexts()).join('\n') || (await panel.innerText());
      row.evidence_first={rank:1,id:body.results[0].paragraph_id,text:body.results[0].text,
        page:body.results[0].sources.map(s=>s.page_index+1)};
      row.ranked_count=body.results.length;
      await write(resolve(scratch,run_id+'-response.json'),body);
      await page.screenshot({path:resolve(scratch,run_id+'-answer.png')});
      if(id==='A2'||id==='A3') {
        if(mode==='Precision'&&!assembly) await page.screenshot({path:resolve(out,'after-'+id+'-answer.png')});
      }
      await expect(page.getByTestId('evidence-result').first()).toBeVisible();
      for(let i=0;i<await items.count();i++) {
        const item=items.nth(i),rank=Number(await item.getAttribute('data-rank'));
        const passage=body.results[rank-1];
        const index=await item.getAttribute('data-source-index');
        const ref=panel.locator('.answer-reference[data-source-index="'+index+'"]');
        const quote=item.getByTestId('answer-quote').or(ref.getByTestId('answer-quote'));
        const one={text:await item.locator('.answer-text').innerText(),quote:await quote.innerText(),
          rank,paragraph_id:await item.getAttribute('data-paragraph-id'),source_pages:[],locations:[]};
        row.items.push(one);
        expect(passage.paragraph_id).toBe(one.paragraph_id);
        expect(normalized(passage.text)).toContain(normalized(one.quote));
        expect(one.quote).toBe(body.answer.items[i].quote);
        expect(one.text).toBe(body.answer.items[i].text);
        const links=ref.getByTestId('answer-source');
        expect(await links.count()).toBeGreaterThan(0);
        for(let j=0;j<await links.count();j++) {
          const button=links.nth(j),pg=Number(await button.getAttribute('data-page'));
          const ids=(await button.getAttribute('data-block-ids') || '').split(',').filter(Boolean);
          const sources=body.answer.items[i].sources.filter(s=>s.page_index+1===pg);
          expect(ids).toEqual(sources.map(s=>s.block_id));
          one.source_pages.push(pg);
          one.locations.push(await locate(pg,sources,button));
          await page.screenshot({path:resolve(scratch,run_id+'-item-'+(i+1)+'-p'+pg+'.png')});
          if((id==='A2'||id==='A3') && mode==='Precision'&&!assembly && !i && !j)
            await page.screenshot({path:resolve(out,'after-'+id+'-source.png')});
        }
        const context=ref.getByTestId('answer-context');
        const toggle=context.locator('summary');
        if(await toggle.count()) {
          await toggle.click();
          const marked=await context.locator('mark').allInnerTexts();
          expect(marked.map(normalized)).toContain(normalized(one.quote));
          await toggle.click();
          one.context_quote_verified=true;
        }
      }
      if(!row.items.length) {
        expect(row.answer_status).toBe('insufficient');
        expect(row.answer_text).toContain('找到相关段落，尚不能据此完整回答。');
        const card=await cardAt(page,1), first=body.results[0];
        row.fallback_location=await locate(first.sources[0].page_index+1,first.sources,card);
        await page.screenshot({path:resolve(scratch,run_id+'-fallback.png')});
      }
    } catch(err) {
      row.errors.push(String(err).slice(0,3000));
      await page.screenshot({path:resolve(scratch,run_id+'-failure.png')}).catch(()=>{});
    }
    row.console_errors=errors.slice(errCount);
    if(row.console_errors.length) row.errors.push('Browser console or page exception');
    row.function_result=row.errors.length?'fail':'pass';
    await persist(row);
  }
} finally {
  await browser.close();
}
if(rows.some(r=>r.function_result==='fail')) process.exitCode=1;
