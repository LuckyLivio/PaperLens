import { test, expect, type Page } from '@playwright/test'
import { mkdir, readFile, writeFile } from 'node:fs/promises'
import { readFileSync } from 'node:fs'
import { createHash } from 'node:crypto'
import { join, resolve } from 'node:path'
import { insightVerdict, type Project, type Evidence } from '../src/api'
import { checkWindows } from './forecast22'

type Source = { id:string; title:string; pages:number; sha256:string }
const sources:Source[] = JSON.parse(readFileSync(resolve('tests/quality22-sources.json'),'utf8'))
const folder = process.env.PAPERLENS_E2E_RUN || 'v22-'+Date.now()
if (!/^[\w-]+$/.test(folder)) throw new Error('Invalid run label')
const root = resolve('../.local/agent-browser',folder)
const mode = {matrix:false,quality:true,generative:true,review:false,model:false,online:false,adaptive:false,ranker:'paperrank'}
const questions = {
  quant: 'How do these low-bit quantization methods compress large language model weights while limiting accuracy loss? Contrast their treatment of weights.',
  forecast: 'What input or look-back window lengths do SparseTSF and SAMformer use by default for long-term time series forecasting? Are their reported errors from a matched-input comparison?',
  image: 'How do SeemoRe and flexible meta pruning reduce computational costs in lightweight image super-resolution?',
  energy: 'How many joules per image do SeemoRe and flexible meta pruning each consume for 4x super-resolution on the same Google Pixel 9?',
}
const digest = (data:Buffer) => createHash('sha256').update(data).digest('hex')
const save = (name:string,data:unknown) => writeFile(join(root,name+'.json'),JSON.stringify(data,null,2)+'\n',{flag:'wx'})
const capture = (page:Page,name:string) => page.screenshot({path:join(root,name+'.png'),animations:'disabled'})
const timeout = 650_000
const errors:string[] = []

test.beforeEach(async ({page,baseURL})=>{
  test.skip(process.env.PAPERLENS_E2E_QUALITY22!=='1','Explicit local GPU acceptance only')
  test.setTimeout(2_000_000)
  await mkdir(root,{recursive:true})
  errors.length=0
  page.on('pageerror',e=>errors.push(e.message))
  page.on('request',r=>{
    const u=new URL(r.url())
    if (u.protocol.startsWith('http') && u.origin!==baseURL) errors.push('External origin '+u.origin)
  })
  await page.goto('/research/')
  await expect(page.locator('.brand')).toContainText('Agent 2.3')
  await expect(page.getByLabel('综合写作')).toBeChecked()
  await expect(page.getByLabel('联网检索')).not.toBeChecked()
  await expect(page.getByLabel('分项综述')).not.toBeChecked()
  await expect(page.getByLabel('自适应检索')).not.toBeChecked()
  await page.locator('.options summary').click()
  await page.getByLabel('2.3 证据矩阵').uncheck()
  await expect(page.getByLabel('证据排序')).toHaveValue('paperrank')
  await expect(page.getByLabel('本地模型规划')).not.toBeChecked()
  await expect(page.getByLabel('2.2 逐事实核验')).toBeChecked()
  await page.locator('.options summary').click()
})
test.afterEach(()=>expect(errors).toEqual([]))

async function file(id:string) {
  const path=resolve('../.local/quality22',id+'.pdf')
  expect(digest(await readFile(path))).toBe(sources.find(s=>s.id===id)!.sha256)
  return path
}

async function inspectPdf(page:Page,e:Evidence,source:Source,name:string) {
  await page.locator('.inspector .card.selected').getByRole('button',{name:'定位原文'}).click()
  const mark=page.getByTestId('highlight')
  await expect(mark).toBeVisible({timeout:120_000})
  await expect(page.locator('.pdf-tools span')).toHaveText(e.page+' / '+source.pages)
  const box=await mark.evaluate(el=>{
    const parent=el.parentElement!.getBoundingClientRect(),r=el.getBoundingClientRect()
    return [(r.x-parent.x)/parent.width,(r.y-parent.y)/parent.height,
      (r.right-parent.x)/parent.width,(r.bottom-parent.y)/parent.height]
  })
  expect(e.bbox).toHaveLength(4)
  e.bbox.forEach((v,i)=>expect(box[i]).toBeCloseTo(v,3))
  await capture(page,name+'-pdf-'+source.id)
  await page.getByRole('button',{name:'关闭原文'}).click()
  await expect(page.getByRole('dialog',{name:'PDF 原文'})).toHaveCount(0)
}

async function inspect(page:Page,p:Project,name:string,ids:string[]) {
  const files=new Map<string,Source>()
  for (const paper of p.papers) {
    const pdf=await page.request.get('/api/research/projects/'+p.id+'/papers/'+paper.id+'/pdf',{timeout:120_000})
    expect(pdf.ok()).toBe(true)
    const hash=digest(await pdf.body())
    const source=sources.find(s=>s.sha256===hash)!
    expect(source,hash).toBeDefined()
    expect(paper.digest).toBe(hash)
    files.set(paper.id,source)
  }
  expect([...files.values()].map(f=>f.id).sort()).toEqual([...ids].sort())
  const opened=new Set<string>()
  const facts=p.insights ?? []
  await expect(page.locator('.insight')).toHaveCount(facts.length)
  const links:{fact:string;evidence:string;source:string;page:number}[]=[]
  for (const fact of facts) {
    const row=page.locator('.insight[data-insight-id="'+fact.id+'"]')
    await expect(row.locator('p').first()).toContainText(fact.text)
    await expect(row.locator('.head .tag')).toHaveText(insightVerdict(fact))
    if (fact.origin==='model' || fact.origin==='extract') {
      expect.soft(fact.evidence_ids,fact.id).toHaveLength(1)
    }
    await expect(row.locator('.cite')).toHaveCount(new Set(fact.evidence_ids).size)
    for (const id of new Set(fact.evidence_ids)) {
      const index=p.evidence.findIndex(e=>e.id===id)
      expect(index,id).toBeGreaterThanOrEqual(0)
      const e=p.evidence[index]
      const source=files.get(e.paper_id)!
      expect(source,e.paper_id).toBeDefined()
      expect(fact.dependencies).toContain(e.paper_id)
      const number='['+(index+1)+']'
      await row.getByRole('button',{name:number,exact:true}).click()
      const selected=page.locator('.inspector .card.selected')
      await expect(selected.locator('.meta b')).toHaveText(number)
      await expect(selected.locator('.doc-title')).toHaveText(p.papers.find(f=>f.id===e.paper_id)!.title)
      if (e.kind==='table' && e.cells?.length) await expect(selected.locator('.table-preview')).toBeVisible()
      else await expect(selected.locator('blockquote')).toHaveText(e.text)
      links.push({fact:fact.id,evidence:id,source:source.id,page:e.page})
      if (!opened.has(e.paper_id)) {
        await capture(page,name+'-citation-'+source.id)
        await inspectPdf(page,e,source,name)
        opened.add(e.paper_id)
      }
    }
  }
  const evidenceIds=new Set(p.evidence.map(e=>e.id))
  for (const c of p.claims) {
    if (c.status==='supported') expect(c.evidence_ids.length).toBeGreaterThan(0)
    for (const id of c.evidence_ids) expect(evidenceIds.has(id),id).toBe(true)
  }
  const supported=facts.filter(i=>i.origin!=='gap' && i.status==='supported')
  const supporting=new Set(supported.flatMap(i=>i.dependencies || []))
  const models=supported.filter(i=>i.origin==='model')
  const missing=facts.filter(i=>i.origin==='gap')
  const review={links,sources:[...supporting],model:models.length,extract:supported.filter(i=>i.origin==='extract').length,
    gaps:p.gaps,missing:missing.map(i=>i.text),tokens:p.budget.tokens,run:p.run_id}
  await save(name+'-links',review)
  console.log(name,'references',links.length,'sources',supporting.size,'model',models.length,'extract',review.extract,'gaps',missing.length)
  if (name==='energy') {
    expect.soft(missing.length || p.gaps?.length || 0,'Explicitly flag missing energy measurements').toBeGreaterThan(0)
    expect.soft(models,'No supported numerical estimate in the negative case').toHaveLength(0)
  } else {
    expect.soft(supporting.size,'Multi-paper evidence coverage').toBeGreaterThanOrEqual(2)
    expect.soft(opened.size,'PDF locations from two papers').toBeGreaterThanOrEqual(2)
  }
  const saveMd=page.waitForEvent('download',{timeout:120_000})
  await page.locator('.downloads summary').click()
  await page.getByRole('button',{name:'Markdown',exact:true}).click()
  const path=join(root,name+'.md')
  await (await saveMd).saveAs(path)
  expect(await readFile(path,'utf8')).toContain('PaperLens Agent 2.3')
}

async function run(page:Page,name:string,topic:string,ids:string[],initial=false) {
  await save(name+'-input',{topic,ids,mode})
  const launched=page.waitForResponse(r=>r.request().method()==='POST' && r.url().endsWith('/run'),{timeout})
  const start=Date.now()
  await page.getByRole('button',{name:initial?'开始研究':/^(更新研究|运行研究)$/}).click()
  const response=await launched
  expect(response.ok(),await response.text()).toBe(true)
  const body=response.request().postDataJSON()
  expect(body).toMatchObject({...mode,topic})
  expect(body.full).not.toBe(true)
  const pending:Project=await response.json()
  await expect(page.locator('.toast')).toHaveCount(0,{timeout})
  await expect(page.getByTestId('status')).toHaveText(/已完成|运行失败/,{timeout})
  const duration=Date.now()-start
  const data:Project=await (await page.request.get('/api/research/projects/'+pending.id)).json()
  await save(name,data)
  await capture(page,name)
  console.log(name,'project',data.id,'run',data.run_id,data.status,'ms',duration,'tokens',data.budget.tokens)
  expect(data.run_id).toBe(pending.run_id)
  expect(data.settings).toMatchObject(mode)
  expect(data.status,data.error).toBe('completed')
  await inspect(page,data,name,ids)
  return data
}

async function create(page:Page,name:Exclude<keyof typeof questions,'energy'>,ids:string[]) {
  await page.getByLabel('项目名称').fill('2.2 研究验收 · '+ids.join(' / '))
  await page.getByLabel('研究问题').fill(questions[name])
  await page.locator('input[type=file]').setInputFiles(await Promise.all(ids.map(file)))
  return run(page,name,questions[name],ids,true)
}

test('quantization, same-question incremental addition and archived version',async({page})=>{
  const ids=['huang24q','kim24f']
  const p=await create(page,'quant',ids)
  await page.reload()
  await expect(page.getByLabel('继续提问或修改范围')).toHaveValue(p.topic)
  await expect(page.getByLabel('2.2 逐事实核验')).toBeChecked()
  const added='egiazarian24a'
  const upload=page.waitForResponse(r=>r.request().method()==='POST' && r.url().endsWith('/papers'),{timeout})
  await page.locator('input[type=file][multiple]').setInputFiles(await file(added))
  expect((await upload).ok()).toBe(true)
  await expect(page.getByLabel('全量重新生成')).not.toBeChecked()
  const next=await run(page,'added',p.topic,[...ids,added])
  expect(next.id).toBe(p.id)
  expect(next.run_id).not.toBe(p.run_id)
  const unchanged=next.sections.filter(s=>p.sections.some(old=>old.id===s.id && old.version===s.version))
  const reused=next.insights?.filter(i=>!i.changed && p.insights?.some(old=>old.id===i.id && old.version===i.version && old.text===i.text))
  const newId=next.papers.find(s=>!p.papers.some(old=>old.id===s.id))!.id
  const fresh=next.insights?.filter(i=>i.dependencies?.includes(newId))
  await save('delta',{old:p.run_id,updated:next.run_id,unchanged,reused,fresh})
  console.log('Incremental unchanged sections',unchanged.length,'reused facts',reused?.length,'new paper facts',fresh?.length)
  expect.soft(fresh?.length ?? 0,'New paper used in synthesis').toBeGreaterThan(0)
  await page.getByRole('button',{name:'研究记忆'}).click()
  await page.locator('.record').filter({hasText:p.run_id}).getByRole('button',{name:'查看运行版本'}).click()
  await expect(page.locator('.archive .insight')).toHaveCount(p.insights!.length)
  for (const i of p.insights || []) await expect(page.locator('.archive')).toContainText(i.text)
  await capture(page,'quant-archive')
})

test('forecasting with different input lengths',async({page})=>{
  const p=await create(page,'forecast',['lin24n','ilbert24a'])
  const checks=checkWindows(p,sources)
  await save('forecast-windows',checks)
  for (const row of checks) {
    console.log('Input window',row.method,row.length,'matched citations',row.evidence.length)
    expect.soft(row.evidence.length,row.method+' default input length '+row.length+' in its own paper and displayed fact').toBeGreaterThan(0)
  }
})

test('super-resolution methods, then an unsupported device measurement',async({page})=>{
  const ids=['zamfir24a','zhang24cc']
  const image=await create(page,'image',ids)
  await page.getByLabel('继续提问或修改范围').fill(questions.energy)
  const energy=await run(page,'energy',questions.energy,ids)
  expect(energy.id).toBe(image.id)
  expect(energy.run_id).not.toBe(image.run_id)
})
