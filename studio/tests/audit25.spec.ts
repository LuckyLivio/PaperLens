import { expect, test } from '@playwright/test'
import { mkdir, readFile } from 'node:fs/promises'
import { join } from 'node:path'
import { cellTarget, type Project } from '../src/api'
import { browserFiles } from './qualityBrowser'

// Post-run inspection only. It cannot submit an answer, an edit or a generation request.
const label=process.env.PAPERLENS_E2E_AUDIT25
const {root,save,capture,verifyHighlight,inspectPdf,sources}=browserFiles('25')
async function read(key:string):Promise<Project> {
  if(!label || !/^[\w-]+$/.test(label) || label===process.env.PAPERLENS_E2E_RUN) throw new Error('Invalid input label')
  return JSON.parse(await readFile(join(root,'..',label,key+'.json'),'utf8'))
}

test.beforeEach(async({page,baseURL})=>{
  test.skip(!label,'Requires completed 2.5 browser reports')
  await mkdir(root,{recursive:true})
  await page.route('**/*',route=>{
    const r=route.request()
    if(r.method()!=='GET' || (r.url().startsWith('http') && new URL(r.url()).origin!==baseURL)) return route.abort()
    return route.continue()
  })
})

test('reopen rejected evidence having the same ID and excerpt before and after source updates',async({page})=>{
  const p=await read('removed')
  const initial=await read('survey')
  await page.goto('/research/#project/'+p.id)
  const checks=[]
  const rejected=p.insights!.filter(i=>i.status==='insufficient' && (i.nli ?? 0)>=0.8)
  expect(rejected.length).toBeGreaterThan(0)
  for(const item of rejected) {
    const before=initial.insights!.find(i=>i.id===item.id)!
    expect(item.text).toBe(before.text)
    expect(item.evidence_ids).toEqual(before.evidence_ids)
    const row=page.locator('.insight[data-insight-id="'+item.id+'"]')
    await expect(row).toContainText(item.text)
    await expect(row.locator('.rationale')).toContainText(item.reason)
    const e=p.evidence.find(x=>x.id===item.evidence_ids[0])!
    const source=sources.find(s=>s.sha256===p.papers.find(d=>d.id===e.paper_id)!.digest)!
    expect(initial.evidence.find(x=>x.id===e.id)!.bbox).toEqual(e.bbox)
    await row.locator('.cite').first().click()
    await expect(page.locator('.inspector .card.selected mark').first()).toBeVisible()
    await row.evaluate(el=>el.scrollIntoView({block:'center'}))
    await capture(page,'rejected-'+source.id)
    await inspectPdf(page,e,source,'rejected')
    checks.push({id:item.id,source:source.id,page:e.page,bbox:e.bbox,reason:item.reason})
  }
  await page.getByRole('button',{name:'研究记忆'}).click()
  const full=await read('full')
  const record=page.locator('.record').filter({hasText:full.run_id})
  await record.getByRole('button',{name:'查看运行版本'}).click()
  for(const i of full.insights!.filter(i=>i.status==='insufficient' && (i.nli ?? 0)>=0.8)) {
    const card=record.locator('.archive .insight[data-insight-id="'+i.id+'"]')
    await card.locator('.archive-source summary').first().click()
    const e=full.evidence.find(r=>r.id===i.evidence_ids[0])!
    await expect(card.locator('.archive-source p').first()).toHaveText(e.text)
    const link=card.getByRole('link',{name:'打开此版本 PDF'}).first()
    await expect(link).toHaveAttribute('href',new RegExp('/'+full.run_id+'/papers/'+e.paper_id+'/pdf#page='+e.page+'$'))
    await card.evaluate(el=>el.scrollIntoView({block:'start'}))
    await capture(page,'archived-'+i.id.slice(0,8))
    checks.push({id:i.id,archived:full.run_id,page:e.page,bbox:e.bbox,reason:i.reason})
  }
  await save('rejected',checks)
})

test('manually inspect original tables through the evidence pane, separately from answers',async({page})=>{
  const p=await read('tracking')
  await page.goto('/research/#project/'+p.id)
  await expect(page.locator('.enhancement-result')).toContainText(p.strong!.info)
  const checks=[]
  for(const [n,e] of p.evidence.entries()) {
    const source=sources.find(s=>s.sha256===p.papers.find(d=>d.id===e.paper_id)!.digest)!
    const card=page.locator('.inspector .card').filter({has:page.getByText('['+(n+1)+']',{exact:true})})
    if(source.id==='galoaa25a' && e.page===8 && e.table_number==='3' && e.cells?.length) {
      const row=e.cells.findIndex(c=>c[0].startsWith('MOTE'))
      expect(row).toBeGreaterThan(0)
      for(const label of ['MOTA','FPS']) {
        const col=e.cells[0].findIndex(x=>x.includes(label))
        expect(col).toBeGreaterThan(0)
        const target=cellTarget(e,row,col)!
        const button=card.locator('.table-preview tbody tr').nth(row-1).locator('td').nth(col-1).locator('button')
        await expect(button).toHaveText(e.cells[row][col])
        await button.click()
        await verifyHighlight(page,target,source,'manual-'+source.id+'-'+label)
        checks.push({source:source.id,page:e.page,mode:'cell',label,row,col,value:e.cells[row][col],bbox:target.bbox})
      }
    } else if(e.page===7 && /^(Method Backbone AMOTA|Tracker \(BS\) FLOPs)/.test(e.text)) {
      await card.getByRole('button',{name:'定位原文',exact:true}).click()
      await verifyHighlight(page,e,source,'manual-'+source.id+'-header')
      checks.push({source:source.id,page:e.page,mode:'header only',label:e.text,bbox:e.bbox})
    }
  }
  await save('manual',checks)
  expect(checks).toHaveLength(4)
})
