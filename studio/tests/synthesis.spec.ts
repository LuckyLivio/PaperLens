import { test, expect, type Page } from '@playwright/test'
import { mkdir, readFile, writeFile } from 'node:fs/promises'
import { createHash } from 'node:crypto'
import { resolve, join } from 'node:path'
import type { Project } from '../src/api'

const name = process.env.PAPERLENS_E2E_RUN ?? 'research-' + Date.now()
if (!/^[\w-]+$/.test(name)) throw new Error('Invalid output label')
const root = resolve('../.local/agent-browser',name)
const input = resolve('../.local/agent-demos')
const errors: string[] = []
const sha = (bytes:Buffer) => createHash('sha256').update(bytes).digest('hex')
const samQuestion = '在 iPhone 14 上 EdgeSAM 与 MobileSAM 哪个更快，速度更快是否必然更准？'
const samTest = 'cross-paper synthesis from an incomplete collection, public retry and table audit'
const sam22 = () => process.env.PAPERLENS_E2E_SAM22==='1' && test.info().title===samTest
const mtQuestion = 'How do BLEURT and COMET use pretraining and human judgments to evaluate machine translation?'
const common = { timeout:510_000 }
function monitor(page:Page, baseURL:string) {
  page.on('pageerror',e => errors.push(e.message))
  page.on('request',r => {
    const url = new URL(r.url())
    if (url.protocol.startsWith('http') && url.origin!==baseURL) errors.push('External origin '+url.origin)
  })
}

test.beforeEach(async ({page,baseURL}) => {
  test.skip(process.env.PAPERLENS_E2E_SYNTHESIS!=='1','Opt in to local generation and additional real PDFs')
  test.setTimeout(1_600_000)
  await mkdir(root,{recursive:true})
  errors.length = 0
  monitor(page,baseURL!)
  await page.goto('/research/')
  await expect(page.getByLabel('综合写作')).toBeChecked()
  await page.locator('.options summary').click()
  await page.getByLabel('2.3 证据矩阵').uncheck()
  await page.getByLabel('2.2 逐事实核验').setChecked(sam22())
  await page.locator('.options summary').click()
  await expect(page.getByLabel('联网检索')).not.toBeChecked()
  await page.getByLabel('自适应检索').check()
  await expect(page.getByLabel('联网检索')).not.toBeChecked()
})
test.afterEach(() => expect(errors).toEqual([]))

async function inputs(names:string[]) {
  const manifest = JSON.parse(await readFile(resolve('tests/synthesis-sources.json'),'utf8'))
  for (const name of names) {
    const info = manifest.find((f:{name:string}) => f.name===name)
    expect(sha(await readFile(join(input,name+'.pdf')))).toBe(info.sha256)
  }
  return names.map(n => join(input,n+'.pdf'))
}
const shot = (p:Page,label:string) => p.screenshot({path:join(root,label+'.png'),animations:'disabled'})
const json = (label:string,data:unknown) => writeFile(join(root,label+'.json'),JSON.stringify(data,null,2)+'\n')

async function run(page:Page, label:string, create=false, adaptive=true) {
  const post = page.waitForResponse(r => r.request().method()==='POST' && r.url().endsWith('/run'),common)
  await page.getByRole('button',{name:create?'开始研究':/^(运行研究|更新研究)$/}).click()
  const response = await post
  expect(response.ok(), 'Research run rejected').toBeTruthy()
  const pending:Project = await response.json()
  await expect(page.locator('.toast')).toHaveCount(0,common)
  await expect(page.getByTestId('status')).toHaveText(/已完成|运行失败/,common)
  const data:Project = await (await page.request.get('/api/research/projects/'+pending.id)).json()
  await json(label,data)
  console.log(label,data.id,data.run_id,data.status,'papers',data.papers.length,'insights',data.insights?.length,'tokens',data.budget.tokens)
  expect(data.run_id).toBe(pending.run_id)
  expect(data.settings.generative).toBe(true)
  expect(data.settings.quality).toBe(sam22())
  expect(data.settings.matrix).toBe(false)
  expect(data.settings.model).toBe(false)
  expect(data.settings.adaptive).toBe(adaptive)
  await shot(page,label)
  return data
}
async function create(page:Page, label:string, topic:string, names:string[]) {
  await page.getByLabel('项目名称').fill('研究验收 · '+names.join(' / '))
  await page.getByLabel('研究问题').fill(topic)
  await page.locator('input[type=file]').setInputFiles(await inputs(names))
  const p = await run(page,label,true)
  expect(p.status,p.error).toBe('completed')
  expect(p.settings.online).toBe(false)
  expect(p.papers).toHaveLength(names.length)
  return p
}

async function exportsFor(page:Page,label:string) {
  for (const ext of ['md','pdf','docx','csv']) {
    const waiting = page.waitForEvent('download',{timeout:180_000})
    await page.locator('.downloads summary').click()
    await page.getByRole('button',{name:ext==='md'?'Markdown':ext.toUpperCase(),exact:true}).click()
    const download = await waiting
    const filename = join(root,label+'.'+ext)
    await download.saveAs(filename)
    const bytes = await readFile(filename)
    expect(bytes.length).toBeGreaterThan(150)
    if (ext==='pdf') expect(bytes.toString('ascii',0,5)).toBe('%PDF-')
    if (ext==='docx') expect(bytes.toString('ascii',0,2)).toBe('PK')
  }
}
async function developmentFiles() {
  const lines=(await readFile(resolve('../general_eval/dev_papers.jsonl'),'utf8')).trim().split(/\r?\n/)
  const docs=lines.map(line=>JSON.parse(line))
  return ['jiang23b','ma23b','seo23a'].map(name=>{
    const entry=docs.find(d=>d.id===name)
    return {name,sha256:entry.sha256,origin:entry.url}
  })
}
async function verifySources(page:Page,p:Project,label:string) {
  const manifest = label==='review' ? await developmentFiles() : JSON.parse(await readFile(resolve('tests/synthesis-sources.json'),'utf8'))
  const papers = []
  for (const paper of p.papers.filter(d => d.has_pdf)) {
    const pdf = await page.request.get('/api/research/projects/'+p.id+'/papers/'+paper.id+'/pdf',{timeout:180_000})
    expect(pdf.ok()).toBeTruthy()
    const sha256 = sha(await pdf.body())
    const entry = manifest.find((m:{sha256:string}) => m.sha256===sha256)
    papers.push({id:paper.id, name:entry?.name, url:paper.url||entry?.origin, sha256})
  }
  await json(label+'-inputs',papers)
  // If arXiv serves a different revision, preserve its checksum for review.
  for (const paper of papers) expect(paper.name,'Unrecognized PDF '+paper.sha256).toBeDefined()
}
async function inspect(page:Page,p:Project,label:string) {
  const insights = p.insights ?? []
  expect(insights.length).toBeGreaterThan(0)
  await expect(page.locator('.insight')).toHaveCount(insights.length)
  for (const [i,item] of insights.entries()) {
    const card = page.locator('.insight').nth(i)
    await expect(card).toContainText(item.text)
    if (item.origin==='extract' && item.status==='supported') {
      await expect(card.locator('.tag')).toHaveText('引文已核对')
    }
    if (typeof item.nli==='number') await expect(card).toContainText('语义支持分 '+item.nli.toFixed(3))
    if (item.status==='supported') expect(item.evidence_ids.length).toBeGreaterThan(0)
    for (const eid of item.evidence_ids) expect(p.evidence.some(e => e.id===eid)).toBe(true)
  }
  if (p.gaps?.length) await expect(page.locator('.open-questions')).toContainText(p.gaps[0])
  const cited = insights.find(item => item.evidence_ids.length)
  expect(cited).toBeDefined()
  await page.locator('.insight .cite:enabled').first().click()
  const target = p.evidence.find(e => e.id===cited!.evidence_ids[0])!
  await expect(page.locator('.card.selected blockquote')).toHaveText(target.text)
  await shot(page,label+'-citations')
  await exportsFor(page,label)
  await page.getByRole('button',{name:'证据图谱'}).click()
  await expect(page.getByLabel('选择章节')).toHaveValue('summary')
  await expect(page.getByTestId('plot').locator('svg')).toBeVisible()
  await expect(page.locator('.graph-insight')).toHaveCount(insights.length)
  await shot(page,label+'-graph')
  await page.getByRole('button',{name:'研究记忆'}).click()
  await page.getByRole('button',{name:'查看运行版本'}).first().click()
  await expect(page.locator('.archive .insight')).toHaveCount(insights.length)
  await page.getByRole('button',{name:'Trace'}).click()
  await shot(page,label+'-trace')
  await verifySources(page,p,label)
}
async function verifyPlot(page:Page,p:Project,label:string,metric:string) {
  const chart = p.charts.find(c => c.title.includes(metric))
  expect(chart,'Missing chart for '+metric).toBeDefined()
  await page.getByLabel('选择图表').selectOption(chart!.id)
  await expect(page.locator('.data-row')).toHaveCount(chart!.values.length)
  for (const [i,point] of chart!.values.entries()) {
    const row = page.locator('.data-row').nth(i)
    await expect(row).toContainText(point.label)
    await expect(row).toContainText(String(point.value))
    const source = p.evidence.find(e => e.id===point.evidence_id)!
    const coords = p.insights?.find(c => c.coordinate?.eid===source.id && c.coordinate?.scope.includes(metric))?.coordinate
    expect(coords,'Missing source cells').toBeDefined()
    const target = coords!.rows[coords!.names.indexOf(point.label)]
    const original = source.cells![target][coords!.column]
    expect(parseFloat(original)).toBe(point.value)
  }
  const first = page.locator('.data-row').first()
  await first.locator('.cite').first().click()
  await expect(page.locator('.card.selected .table-preview')).toBeVisible()
  const citedCells = page.locator('.card.selected .quoted')
  for (const value of chart!.values) {
    const cell = citedCells.filter({hasText:String(value.value)}).first()
    await expect(cell).toBeInViewport({ratio:0.9})
  }
  await shot(page,label+'-chart')
  await first.locator('.chart-cell').click()
  await expect(page.getByTestId('highlight')).toBeVisible({timeout:180_000})
  await expect(page.locator('.context-box').first()).toBeVisible()
  await shot(page,label+'-cell')
  await page.getByRole('button',{name:'关闭原文'}).click()
  await page.locator('.card.selected').getByRole('button',{name:'定位原文',exact:true}).click()
  await expect(page.getByTestId('highlight')).toBeVisible()
  await shot(page,label+'-table')
  await page.getByRole('button',{name:'关闭原文'}).click()
}

async function verifyMissing(page:Page,p:Project) {
  expect(p.settings.online).toBe(false)
  expect(p.insights?.some(i => i.status==='insufficient' && !!i.missing)).toBe(true)
  expect(p.gaps?.length).toBeGreaterThan(0)
  await expect(page.locator('.open-questions')).toContainText(p.gaps![0])
  expect(p.charts.some(c => c.title.includes('FPS / iPhone 14'))).toBe(false)
}

test(samTest,async ({page}) => {
  test.skip(process.env.PAPERLENS_LIVE!=='1','Opt in to arXiv search')
  const initial = await create(page,'before',samQuestion,['SAM','MobileSAM'])
  await verifyMissing(page,initial)
  await page.getByLabel('联网检索').check()
  await page.getByLabel('arXiv').check()
  await page.getByLabel('PubMed').uncheck()
  await page.getByLabel('Crossref').uncheck()
  const retrieved = await run(page,'retrieved')
  expect(retrieved.settings.sources).toEqual(['arxiv'])
  expect(retrieved.id).toBe(initial.id)
  expect(retrieved.settings.online).toBe(true)
  let result = retrieved
  const hasTarget = retrieved.papers.some(p => /edge\s*sam/i.test(p.title) && p.has_pdf)
  if (!hasTarget || retrieved.status==='failed') {
    console.log('Public search did not yield usable target full text. Switching to a local PDF.')
    await page.getByLabel('联网检索').uncheck()
    const uploaded = page.waitForResponse(r => r.request().method()==='POST' && r.url().endsWith('/papers'),common)
    await page.locator('input[type=file][multiple]').setInputFiles(await inputs(['EdgeSAM']))
    expect((await uploaded).ok()).toBeTruthy()
    await expect(page.locator('.toast')).toHaveCount(0)
    result = await run(page,'manual')
  }
  expect(result.status,result.error).toBe('completed')
  await inspect(page,result,'synthesis')
  await page.getByRole('button',{name:'图表',exact:true}).click()
  await verifyPlot(page,result,'speed','FPS / iPhone 14')
  await verifyPlot(page,result,'quality','COCO / Center')
})
test('cross-domain technical question on translation metrics',async ({page}) => {
  const p = await create(page,'translation',mtQuestion,['BLEURT','COMET'])
  await inspect(page,p,'translation')
})

test('facet review on three public robotics development PDFs',async ({page}) => {
  test.skip(process.env.PAPERLENS_E2E_REVIEW!=='1','Opt in to longer local generation on dev-05')
  const records=(await readFile(resolve('../general_eval/dev.jsonl'),'utf8')).trim().split(/\r?\n/)
  const topic=records.map(line=>JSON.parse(line)).find(r=>r.id==='dev-05').topic
  const files=[]
  for(const entry of await developmentFiles()) {
    const target=resolve('../artifacts/general_eval/cache',entry.name+'.pdf')
    expect(sha(await readFile(target))).toBe(entry.sha256)
    files.push(target)
  }
  await page.getByLabel('项目名称').fill('浏览器验收 · 视觉机器人控制 · dev-05')
  await page.getByLabel('研究问题').fill(topic)
  await page.getByLabel('自适应检索').uncheck()
  await page.getByLabel('分项综述').check()
  await expect(page.getByLabel('联网检索')).not.toBeChecked()
  await page.locator('input[type=file]').setInputFiles(files)
  const p = await run(page,'review',true,false)
  expect(p.status,p.error).toBe('completed')
  expect(p.settings).toMatchObject({review:true,online:false,ranker:'paperrank'})
  expect(p.papers).toHaveLength(3)
  await expect(page.getByLabel('分项综述')).toBeChecked()
  console.log('dev-05',p.insights?.map(i=>i.title+' '+i.status+' ('+i.evidence_ids.length+')').join(' / '))
  const facet=(p.insights??[]).findIndex(i=>i.title.includes('对照')||i.title.includes('单篇归纳'))
  if (facet>=0) {
    const card=page.locator('.insight').nth(facet)
    await card.evaluate(el=>el.scrollIntoView({block:'start'}))
    if (await card.locator('.cite:enabled').count()) await card.locator('.cite:enabled').first().click()
    await shot(page,'review-facets')
  }
  await inspect(page,p,'review')
  await page.reload()
  await expect(page.getByLabel('分项综述')).toBeChecked()
})

test('human revision rechecks existing citations without rewriting the run archive', async ({page}) => {
  test.skip(process.env.PAPERLENS_E2E_REVISION!=='1','Opt in to a separate local model run')
  const p = await create(page,'machine',mtQuestion,['BLEURT','COMET'])
  const model = p.insights!.find(i=>i.origin==='model' && i.scope!=='同表对照')!
  const passage = p.insights!.find(i=>i.origin==='extract' && i.evidence_ids.some(id=>model.evidence_ids.includes(id)))!
  const text = passage.text.split(/(?<=\.)\s+/)[0]
  expect(text).not.toBe(model.text)
  expect(text.length).toBeLessThanOrEqual(650)
  const card = page.locator('[data-insight-id="'+model.id+'"]')
  await card.getByRole('button',{name:'人工修订'}).click()
  await card.getByLabel('修订综合结论').fill(text)
  await shot(page,'editing')
  const patched = page.waitForResponse(r => r.request().method()==='PATCH' && r.url().endsWith('/insights/'+model.id),common)
  await card.getByRole('button',{name:'保存并核验'}).click()
  const res = await patched
  expect(res.status()).toBe(200)
  const result:Project = await res.json()
  await json('revised',result)
  const edited = result.insights!.find(i=>i.id===model.id)!
  expect(edited).toMatchObject({text,edited:true,version:model.version+1,evidence_ids:model.evidence_ids})
  expect(result.run_id).toBe(p.run_id)
  expect(result.trace.some(t=>t.node==='verification' && t.detail.includes(model.id))).toBe(true)
  await expect(card.locator('.human-edit')).toHaveText('人工修订')
  await expect(card).toContainText(text)
  await page.reload()
  await expect(card.locator('.human-edit')).toHaveText('人工修订')
  await shot(page,'revised')
  await exportsFor(page,'revised')
  expect(await readFile(join(root,'revised.md'),'utf8')).toContain('人工修订')
  await page.getByRole('button',{name:'研究记忆'}).click()
  await page.getByRole('button',{name:'查看运行版本'}).click()
  await expect(page.locator('.archive .insight').first()).toContainText(model.text)
  await expect(page.locator('.archive').getByRole('button',{name:'人工修订'})).toHaveCount(0)
  await expect(page.locator('.archive .human-edit')).toHaveCount(0)
  await shot(page,'machine-archive')
  console.log('Manual revision',model.id,'v'+edited.version,edited.status,'citations',edited.evidence_ids.length)
})

test('a new browser session removes a source, invalidates dependents and rechecks the gap',async ({page,browser,baseURL}) => {
  const p = await create(page,'complete',samQuestion,['SAM','MobileSAM','EdgeSAM'])
  const target = p.papers.find(d => /edge\s*sam/i.test(d.title))!
  expect(target).toBeDefined()
  const consumed = p.insights!.filter(i => i.dependencies?.includes(target.id))
  expect(consumed.length).toBeGreaterThan(0)
  const oldIds = new Set(p.evidence.filter(e => e.paper_id===target.id).map(e => e.id))
  const url = page.url()
  await page.close()
  const context = await browser.newContext({baseURL,viewport:{width:1500,height:950},locale:'zh-CN'})
  try {
    const next = await context.newPage()
    monitor(next,baseURL!)
    await next.goto(url)
    await expect(next.locator('.insight')).toHaveCount(p.insights!.length)
    await expect(next.getByLabel('综合写作')).toBeChecked()
    await expect(next.getByLabel('自适应检索')).toBeChecked()
    await expect(next.getByLabel('联网检索')).not.toBeChecked()
    await next.locator('.inspector .tabs button').nth(1).click()
    const deletion = next.waitForResponse(r => r.request().method()==='DELETE' && r.url().endsWith('/papers/'+target.id))
    next.once('dialog',d => d.accept())
    await next.locator('.inspector .card').filter({hasText:target.title}).getByTitle('移除文献').click()
    const res = await deletion
    expect(res.ok()).toBeTruthy()
    const detached:Project = await res.json()
    await json('detached',detached)
    await expect(next.locator('.inspector .card')).toHaveCount(2)
    await expect(next.getByTestId('status')).toHaveText('待运行')
    for (const i of consumed) await expect(next.locator('[data-insight-id="'+i.id+'"]')).toHaveCount(0)
    await shot(next,'detached')
    const updated = await run(next,'rechecked')
    expect(updated.id).toBe(p.id)
    expect(updated.run_id).not.toBe(p.run_id)
    expect(updated.status).toBe('completed')
    for (const state of [detached,updated]) {
      expect(state.papers.map(d=>d.id)).not.toContain(target.id)
      expect(state.evidence.some(e => oldIds.has(e.id))).toBe(false)
      expect(state.insights?.some(i => i.dependencies?.includes(target.id))).toBe(false)
      expect([...(state.insights ?? []),...state.claims].some(i => i.evidence_ids.some(id=>oldIds.has(id)))).toBe(false)
      expect(state.charts.some(c => c.values.some(v => oldIds.has(v.evidence_id)||v.evidence_ids?.some(id=>oldIds.has(id))))).toBe(false)
    }
    await verifyMissing(next,updated)
    await next.getByRole('button',{name:'研究记忆'}).click()
    await next.locator('.record').filter({hasText:p.run_id}).getByRole('button',{name:'查看运行版本'}).click()
    await expect(next.locator('.archive .insight')).toHaveCount(p.insights!.length)
    await shot(next,'previous-version')
  } finally { await context.close() }
})
