import { copyFile, mkdir, readFile } from 'node:fs/promises';
import { resolve } from 'node:path';
import { root, out, scratch, write } from './answer-presentation-lib.mjs';

// Export one screenshot per distinct questionable answer. The complete screen
// capture for every mode and source remains in .local/answer-presentation.
const read=async path=>JSON.parse(await readFile(path,'utf8'));
const reviewed=await read(resolve(root,'artifacts/answer-presentation/results.json'));
const raw=await read(resolve(out,'queries.json'));
const evidenceDir=resolve(out,'review-cases');
await mkdir(evidenceDir,{recursive:true});
const manifest=[],seen=new Map();
for(const row of raw) {
  const review=reviewed.find(r=>r.run_id===row.run_id);
  if(!review || review.answer_text!==row.answer_text || review.answer_version!==row.answer_version)
    throw Error('Reassess the current browser output before exporting '+row.run_id);
  if(review.content_result==='complete' && row.function_result==='pass') continue;
  const key=JSON.stringify([row.question,row.answer_text,review.content_result,row.function_result]);
  if(!seen.has(key)) {
    const file=row.run_id+'-answer.png';
    await copyFile(resolve(scratch,file),resolve(evidenceDir,file));
    const locations=row.items.flatMap((item,i)=>item.source_pages.map(pg=>row.run_id+'-item-'+(i+1)+'-p'+pg+'.png'));
    if(row.fallback_location) locations.push(row.run_id+'-fallback.png');
    for(const f of new Set(locations)) await copyFile(resolve(scratch,f),resolve(evidenceDir,f));
    seen.set(key,{answer:file,source_screens:[...new Set(locations)]});
  }
  manifest.push({run_id:row.run_id,content_result:review.content_result,function_result:row.function_result,
    representative:seen.get(key),own_full_capture:row.run_id+'-answer.png'});
}
await write(resolve(evidenceDir,'index.json'),manifest);
console.log(manifest.length+' cases, '+seen.size+' distinct answers');
