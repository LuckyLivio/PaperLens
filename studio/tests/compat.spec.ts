import { test, expect } from '@playwright/test'
import { defaults, settingsFor, type Project } from '../src/api'
import { readFile, mkdir } from 'node:fs/promises'
import { join, resolve } from 'node:path'

test('new and legacy projects preserve distinct defaults', () => {
  expect(defaults()).toMatchObject({generative:true,quality:true,matrix:true,online:false,model:false,adaptive:false,review:false})
  expect(settingsFor({})).toMatchObject({generative:false,quality:false,matrix:false,online:false,model:false,adaptive:false,review:false})
  const old = { settings:{model:true, ranker:'bm25' as const, sources:['arxiv' as const]} }
  const input = settingsFor(old)
  expect(input).toMatchObject({generative:false,model:true,ranker:'bm25',sources:['arxiv']})
  input.sources.push('crossref')
  expect(old.settings.sources).toEqual(['arxiv'])
  expect(settingsFor({settings:{generative:true}})).toMatchObject({generative:true,quality:false,model:false,online:false})
  expect(settingsFor({settings:{generative:false,quality:true}}).quality).toBe(false)
  expect(settingsFor({settings:{generative:true,quality:true}}).quality).toBe(true)
  expect(settingsFor({settings:{generative:true,quality:true}}).matrix).toBe(false)
  expect(settingsFor({settings:{generative:true,matrix:true}}).matrix).toBe(false)
  expect(settingsFor({settings:{generative:false,quality:true,matrix:true}}).matrix).toBe(false)
  expect(settingsFor({settings:{generative:true,quality:true,matrix:true}}).matrix).toBe(true)
  expect(settingsFor({settings:{generative:true,quality:false}}).quality).toBe(false)
  expect(settingsFor({settings:{generative:false,review:true}}).review).toBe(false)
  expect(settingsFor({settings:{generative:true,review:true}}).review).toBe(true)
})

test('review opt-in respects writing mode on desktop and mobile',async ({page}) => {
  await page.goto('/research/')
  const review = page.getByLabel('分项综述')
  const writing = page.getByLabel('综合写作')
  const quality = page.getByLabel('2.2 逐事实核验')
  const matrix = page.getByLabel('2.3 证据矩阵')
  await page.locator('.options summary').click()
  await expect(matrix).toBeChecked()
  await matrix.uncheck()
  await expect(quality).toBeChecked()
  await expect(quality).toBeEnabled()
  await matrix.check()
  await quality.uncheck()
  await expect(matrix).not.toBeChecked()
  await matrix.check()
  await expect(quality).toBeChecked()
  await page.locator('.options summary').click()
  await expect(review).not.toBeChecked()
  await expect(review).toBeEnabled()
  await review.check()
  await expect(matrix).not.toBeChecked()
  await expect(quality).not.toBeChecked()
  await page.locator('.options summary').click()
  await quality.check()
  await expect(review).not.toBeChecked()
  await expect(matrix).not.toBeChecked()
  await page.locator('.options summary').click()
  await review.check()
  await page.locator('.options summary').click()
  await matrix.check()
  await expect(review).not.toBeChecked()
  await expect(quality).toBeChecked()
  await page.locator('.options summary').click()
  await review.check()
  await expect(quality).not.toBeChecked()
  await expect(page.locator('.scope')).toContainText('增加 token 用量')
  await writing.uncheck()
  await expect(matrix).not.toBeChecked()
  await expect(matrix).toBeDisabled()
  await expect(quality).not.toBeChecked()
  await expect(quality).toBeDisabled()
  await expect(review).toBeDisabled()
  await expect(review).not.toBeChecked()
  await writing.check()
  await expect(matrix).not.toBeChecked()
  await expect(matrix).toBeEnabled()
  await expect(quality).not.toBeChecked()
  await expect(quality).toBeEnabled()
  await expect(review).not.toBeChecked()
  await review.check()
  const output = process.env.PAPERLENS_E2E_RUN ?? 'review-'+Date.now()
  if (!/^[\w-]+$/.test(output)) throw new Error('Invalid output label')
  const root = resolve('../.local/agent-browser',output)
  await mkdir(root,{recursive:true})
  for(const width of [1500,920,390]) {
    await page.setViewportSize({width,height:950})
    const composer=page.locator('.composer')
    expect(await composer.evaluate(el=>el.scrollWidth<=el.clientWidth)).toBe(true)
    await expect(page.getByRole('button',{name:'开始研究'})).toBeInViewport()
    await composer.screenshot({path:join(root,'review-'+width+'.png')})
  }
})

// Use a real 2.0 acceptance snapshot. Never mutate the original project.
test('read archived pre-synthesis project and its citations', async ({page}) => {
  const legacy = process.env.PAPERLENS_E2E_LEGACY
  test.skip(!legacy,'Requires a local 2.0 acceptance run and its original database')
  const label = process.env.PAPERLENS_E2E_RUN
  if (!label || !/^[\w-]+$/.test(label) || !/^[\w-]+$/.test(legacy!)) throw new Error('Invalid run label')
  const root = resolve('../.local/agent-browser')
  const previous = JSON.parse(await readFile(join(root,legacy!,'retrieval.json'),'utf8'))
  expect(previous.settings.generative).toBeUndefined()
  expect(previous.insights).toBeUndefined()
  expect(previous.id).toMatch(/^[a-f0-9]{32}$/)
  const project:Project = await (await page.request.get('/api/research/projects/'+previous.id)).json()
  expect(project.history.some(h=>h.run_id===previous.run_id)).toBe(true)
  const writes:string[] = []
  const errors:string[] = []
  page.on('request',r => { if (r.method()!=='GET') writes.push(r.method()) })
  page.on('pageerror',e => errors.push(e.message))
  await page.goto('/research/#project/'+previous.id)
  await expect(page.getByLabel('综合写作')).not.toBeChecked()
  await expect(page.getByLabel('2.2 逐事实核验')).not.toBeChecked()
  await expect(page.getByLabel('2.2 逐事实核验')).toBeDisabled()
  await expect(page.getByLabel('2.3 证据矩阵')).toBeDisabled()
  await expect(page.getByLabel('2.3 证据矩阵')).not.toBeChecked()
  await expect(page.locator('.report-section')).toHaveCount(project.sections.length)
  await expect(page.locator('.insight')).toHaveCount(0)
  await page.locator('.claim .cite').first().click()
  await expect(page.locator('.card.selected')).toBeVisible()
  await page.getByRole('button',{name:'研究记忆'}).click()
  await page.locator('.record').filter({hasText:previous.run_id}).getByRole('button',{name:'查看运行版本'}).click()
  await expect(page.locator('.archive section')).toHaveCount(previous.sections.length)
  await expect(page.locator('.archive .insight')).toHaveCount(0)
  await mkdir(join(root,label),{recursive:true})
  await page.screenshot({path:join(root,label,'legacy-version.png'),animations:'disabled'})
  expect(errors).toEqual([])
  expect(writes).toEqual([])
})

test('inspect saved synthesis and translation results without generating new output',async ({page}) => {
  const label = process.env.PAPERLENS_E2E_VIEW
  test.skip(!label,'Read-only visual regression requires completed synthesis projects')
  if (!label || !/^[\w-]+$/.test(label)) throw new Error('Invalid run label')
  const root = resolve('../.local/agent-browser',label)
  const output = process.env.PAPERLENS_E2E_RUN ?? 'review-'+Date.now()
  if (!/^[\w-]+$/.test(output) || output===label) throw new Error('Use a separate output label')
  const shots = resolve('../.local/agent-browser',output)
  await mkdir(shots,{recursive:true})
  const errors:string[] = []
  page.on('request',r => { if (r.method()!=='GET') errors.push(r.method()) })
  page.on('pageerror',e => errors.push(e.message))
  for (const key of ['retrieved','translation']) {
    const p:Project = JSON.parse(await readFile(join(root,key+'.json'),'utf8'))
    expect(p.id).toMatch(/^[a-f0-9]{32}$/)
    await page.goto('/research/#project/'+p.id)
    await expect(page.getByLabel('综合写作')).toBeChecked()
    await expect(page.getByLabel('2.2 逐事实核验')).not.toBeChecked()
    await expect(page.getByLabel('2.3 证据矩阵')).not.toBeChecked()
    const count = p.insights?.length ?? 0
    expect(count).toBeGreaterThan(0)
    await expect(page.locator('.insight')).toHaveCount(count)
    for (const [i,item] of p.insights!.entries()) {
      const card = page.locator('.insight').nth(i)
      await expect(card).toContainText(item.text)
      if (item.origin==='model' && item.status==='supported') await expect(card.locator('.tag')).toHaveText('自动核验通过')
      if (item.origin==='calculation' && item.status==='supported') await expect(card.locator('.tag')).toHaveText('原表复算通过')
      const edit = card.getByRole('button',{name:'人工修订'})
      if (item.origin==='model' && item.scope!=='同表对照') {
        await edit.click()
        const input = card.getByLabel('修订综合结论')
        await expect(input).toHaveValue(item.text)
        await expect(card.getByRole('button',{name:'保存并核验'})).toBeDisabled()
        await input.fill('')
        await expect(card.getByRole('button',{name:'保存并核验'})).toBeDisabled()
        await card.getByRole('button',{name:'取消'}).click()
        await expect(card).toContainText(item.text)
      } else await expect(edit).toHaveCount(0)
      if (item.origin==='extract') {
        await expect(card.locator('p.quote')).toBeVisible()
        if (item.status==='supported') await expect(card.locator('.tag')).toHaveText('引文已核对')
      }
    }
    await page.screenshot({path:join(shots,key+'-review.png'),animations:'disabled'})
    if (key==='retrieved') {
      const original = page.getByTitle('定位单元格与表头').first()
      await original.click()
      await expect(page.getByTestId('highlight')).toBeVisible({timeout:180_000})
      await expect(page.locator('.context-box').first()).toBeVisible()
      await page.getByRole('button',{name:'关闭原文'}).click()
    }
    await page.getByRole('button',{name:'证据图谱'}).click()
    await expect(page.locator('.graph-insight')).toHaveCount(count)
    await expect(page.getByTestId('plot').locator('svg')).toBeVisible()
  }
  expect(errors).toEqual([])
})

test('map generated paper letters to each insight in first-citation order',async ({page}) => {
  const label=process.env.PAPERLENS_E2E_REVIEW_VIEW
  test.skip(!label,'Requires a saved facet review in the same local research database')
  const output=process.env.PAPERLENS_E2E_RUN ?? 'letters-'+Date.now()
  if (!label || !/^[\w-]+$/.test(label) || !/^[\w-]+$/.test(output) || output===label) throw new Error('Invalid run labels')
  const root=resolve('../.local/agent-browser')
  const p:Project=JSON.parse(await readFile(join(root,label,'review.json'),'utf8'))
  const writes:string[]=[]
  page.on('request',r=>{ if (r.method()!=='GET') writes.push(r.method()) })
  await page.goto('/research/#project/'+p.id)
  await expect(page.getByLabel('分项综述')).toBeChecked()
  await expect(page.getByLabel('2.3 证据矩阵')).not.toBeChecked()
  await mkdir(join(root,output),{recursive:true})
  let mapped=0
  for (const [index,item] of (p.insights??[]).entries()) {
    if (item.origin!=='model'||!/\bPaper\s+[A-Z]\b/.test(item.text)) continue
    const references=item.evidence_ids.map(eid=>p.evidence.find(e=>e.id===eid)!)
    const ids = [...new Set(references.map(e=>e.paper_id))]
    const group = page.locator('.insight').nth(index).locator('.aliases>div')
    await expect(group).toHaveCount(ids.length)
    for (const [i,id] of ids.entries()) {
      const row=group.nth(i)
      const paper=p.papers.find(d=>d.id===id)!
      await expect(row.locator('strong')).toHaveText('Paper '+String.fromCharCode(65+i))
      await expect(row.locator('.source-name')).toHaveText(paper.title)
      const current=references.filter(e=>e.paper_id===id)
      await expect(row.locator('.cite')).toHaveCount(current.length)
      await row.locator('.cite').first().click()
      await expect(page.locator('.card.selected .doc-title')).toHaveText(paper.title)
      await expect(page.locator('.card.selected blockquote')).toHaveText(current[0].text)
      mapped++
    }
    if (index===0) await page.screenshot({path:join(root,output,'lettered.png'),animations:'disabled'})
  }
  expect(mapped).toBeGreaterThan(0)
  expect(writes).toEqual([])
  console.log('Checked',mapped,'paper mappings without writes in project',p.id)
})

test('reopen 2.2 without opting into matrix mode or changing a saved report',async({page})=>{
  const label=process.env.PAPERLENS_E2E_OLD22
  test.skip(!label,'Requires the unchanged public 2.2 forecast acceptance project')
  if (!label || !/^[\w-]+$/.test(label)) throw new Error('Invalid run label')
  const p:Project=JSON.parse(await readFile(resolve('../.local/agent-browser',label,'forecast.json'),'utf8'))
  expect(p.id).toMatch(/^[a-f0-9]{32}$/)
  expect(p.settings.quality).toBe(true)
  expect(p.settings.matrix).toBeUndefined()
  const writes:string[]=[]
  page.on('request',r=>{if(r.method()!=='GET') writes.push(r.method())})
  await page.goto('/research/#project/'+p.id)
  await expect(page.getByLabel('继续提问或修改范围')).toHaveValue(p.topic)
  await expect(page.getByLabel('2.2 逐事实核验')).toBeChecked()
  await expect(page.getByLabel('2.3 证据矩阵')).not.toBeChecked()
  await expect(page.getByRole('button',{name:'查看证据矩阵'})).toHaveCount(0)
  await expect(page.locator('.insight')).toHaveCount(p.insights!.length)
  await page.getByRole('button',{name:'文献比较'}).click()
  await expect(page.locator('.matrix')).toHaveCount(0)
  await expect(page.locator('table tbody button').first()).toBeVisible()
  await page.locator('table tbody button').first().click()
  await expect(page.locator('.inspector .card.selected')).toBeVisible()
  expect(writes).toEqual([])
})
