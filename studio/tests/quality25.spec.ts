import { test, expect } from '@playwright/test'
import { readFileSync } from 'node:fs'
import type { Project } from '../src/api'
import { matrixSession, type MatrixCase } from './matrixBrowser'

const {create, conditions, extend, run, save, capture, digest} = matrixSession('25')
const [survey,premise,tracking]:MatrixCase[]=JSON.parse(readFileSync('tests/quality25-cases.json','utf8'))

function retained(before:Project,after:Project) {
  const supported=(before.insights ?? []).filter(i=>i.status==='supported' && i.origin!=='gap')
  const same = supported.filter(old=>after.insights?.some(i=>i.id===old.id && i.version===old.version &&
    i.origin===old.origin && i.text===old.text && i.status===old.status &&
    JSON.stringify(i.evidence_ids)===JSON.stringify(old.evidence_ids)))
  const reused=same.filter(old=>after.insights?.some(i=>i.id===old.id && !i.changed))
  return {
    before:before.run_id,after:after.run_id,supported:supported.length,
    same:same.map(i=>i.id),reused:reused.map(i=>i.id),generatedReused:reused.filter(i=>i.origin==='model').map(i=>i.id),
    originalSections:before.sections.length,
    unchangedSections:before.sections.filter(s=>after.sections.some(t=>s.id===t.id && s.version===t.version)).map(s=>s.id),
  }
}

test('survey of inference mechanisms, incremental addition, full recomputation and removal',async({page})=>{
  const {previous,current}=await extend(page,survey)
  const extra=current.papers.find(d=>!previous.papers.some(old=>old.id===d.id))!
  expect(extra).toBeDefined()
  await page.getByRole('button',{name:'研究报告',exact:true}).click()
  await page.getByLabel('全量重新生成').check()
  const full=await run(page,'full',previous.topic,[...survey.input,survey.added!],false,true)
  expect(full.id).toEqual(current.id)
  expect(full.run_id).not.toBe(current.run_id)
  expect(full.papers.map(d=>d.digest)).toEqual(current.papers.map(d=>d.digest))
  const deletedEvidence=new Set([current,full].flatMap(p=>p.evidence.filter(e=>e.paper_id===extra.id).map(e=>e.id)))
  function checkRemoval(p:Project) {
    expect(p.id).toBe(previous.id)
    expect(p.papers.map(d=>d.digest)).toEqual(previous.papers.map(d=>d.digest))
    expect.soft(p.evidence.some(e=>e.paper_id===extra.id || deletedEvidence.has(e.id))).toBe(false)
    expect.soft(p.insights?.some(i=>i.dependencies?.includes(extra.id) || i.evidence_ids.some(id=>deletedEvidence.has(id)))).toBeFalsy()
    expect.soft(p.claims.some(c=>c.evidence_ids.some(id=>deletedEvidence.has(id)))).toBe(false)
    expect.soft(p.matrix?.papers?.includes(extra.id)).toBeFalsy()
    expect.soft(p.matrix?.cells?.some(c=>c.paper_id===extra.id || c.evidence_ids.some(id=>deletedEvidence.has(id)))).toBeFalsy()
    expect.soft(p.charts.some(c=>c.values.some(v=>deletedEvidence.has(v.evidence_id) ||
      v.evidence_ids?.some(id=>deletedEvidence.has(id))))).toBe(false)
  }
  await page.locator('.inspector .tabs button').nth(1).click()
  const target=page.locator('.inspector .card').filter({hasText:extra.title})
  await expect(target).toHaveCount(1)
  const deletion=page.waitForResponse(r=>r.request().method()==='DELETE' && r.url().endsWith('/papers/'+extra.id))
  page.once('dialog',d=>d.accept())
  await target.getByTitle('移除文献').click()
  const response=await deletion
  expect(response.ok()).toBeTruthy()
  const detached:Project=await response.json()
  await save('detached',detached)
  await expect(page.getByTestId('status')).toHaveText('待运行')
  await expect(page.locator('.inspector .card')).toHaveCount(previous.papers.length)
  checkRemoval(detached)
  await capture(page,'detached')
  await expect(page.getByLabel('全量重新生成')).not.toBeChecked()
  const removed=await run(page,'removed',previous.topic,survey.input)
  checkRemoval(removed)
  expect(new Set([previous,current,full,removed].map(p=>p.run_id)).size).toBe(4)
  const diff={
    addition:retained(previous,current),incrementVsFull:retained(current,full),
    removal:retained(full,removed),initialVsFinal:retained(previous,removed),
    removed:extra.id,retiredEvidenceIds:[...deletedEvidence],
  }
  await save('comparison',diff)
  console.log('Retained supported facts with unchanged citations and reuse flag',
    diff.addition.reused.length+'/'+diff.addition.supported,'on addition,',
    diff.removal.reused.length+'/'+diff.removal.supported,'on removal')
  // The live graph must forget the removed PDF. The old report must still resolve it.
  await page.reload()
  await page.getByRole('button',{name:'研究记忆'}).click()
  const record=page.locator('.record').filter({hasText:current.run_id})
  await record.getByRole('button',{name:'查看运行版本'}).click()
  await expect(record.locator('.archive .insight')).toHaveCount(current.insights!.length)
  await record.getByText('查看该版本证据矩阵').click()
  const url='/api/research/projects/'+current.id+'/revisions/'+current.run_id+'/papers/'+extra.id+'/pdf'
  const anchor=record.locator('.archive a[href^="'+url+'#page="]').first()
  await expect(anchor).toBeVisible()
  const pdf=await page.request.get((await anchor.getAttribute('href'))!)
  expect(pdf.ok()).toBeTruthy()
  expect(digest(await pdf.body())).toEqual(extra.digest)
  await anchor.scrollIntoViewIfNeeded()
  await capture(page,'removed-archive')
})

test('challenge a shared inference premise using two full papers',async({page})=>{
  await conditions(page,premise)
})

test('identify model rows, datasets and timing conditions in three tracking papers',async({page})=>{
  await create(page,tracking)
})
