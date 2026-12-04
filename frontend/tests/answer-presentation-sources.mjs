import { resolve } from 'node:path';
import { expect } from '@playwright/test';
import { out, write, openBrowser, openDocument, choose, search, slow, questions } from './answer-presentation-lib.mjs';

// Additional compound reading questions for inspecting independent source links.
// These never enter the 15-question content scores. Log every attempt, including incomplete answers.
const probes = [
  ['A','Which losses supervise mask prediction, and how large is the SA-1B dataset?'],
  ['B','What loss is used for distillation, and how long does training the lightweight encoder take?'],
  ['C','What is the role of the KoLeo regularizer, and how are smaller models obtained?'],
];
const {browser,page,errors}=await openBrowser();
const log=[];
try {
  for(const [doc,question] of probes) {
    const key=doc+'-compound';
    questions[key]=question;
    await openDocument(page,doc);
    await choose(page,'Precision',false);
    const {body}=await search(page,key,'Precision',false);
    const panel=page.getByTestId('key-answer');
    await expect(panel).toBeVisible(slow);
    const urls=panel.getByTestId('answer-source');
    const item={doc,question,version:body.answer.version,status:body.answer.status,
      answer:await panel.innerText(),items:body.answer.items,locations:[]};
    log.push(item);
    if(new Set(body.answer.items.map(x=>x.paragraph_id)).size<2) continue;
    await page.screenshot({path:resolve(out,'additional-multiple-sources.png')});
    for(let j=0;j<await urls.count();j++) {
      const button=urls.nth(j),pg=Number(await button.getAttribute('data-page'));
      await button.click();
      await expect(page.getByLabel('Page number',{exact:true})).toHaveValue(String(pg),slow);
      const ids=(await button.getAttribute('data-block-ids')).split(',');
      for (const id of ids) await expect(page.getByTestId('pdf-highlight').and(page.locator('[data-block-id="'+id+'"]'))).toBeVisible(slow);
      item.locations.push({page:pg,block_ids:ids});
      await page.screenshot({path:resolve(out,'additional-multiple-source-'+(j+1)+'.png')});
    }
    break;
  }
  expect(errors).toEqual([]);
} finally {
  await write(resolve(out,'additional-source-checks.json'),log);
  await browser.close();
}
