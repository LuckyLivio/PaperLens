import { test, expect } from '@playwright/test'
import { mkdir, writeFile } from 'node:fs/promises'
import { resolve, join } from 'node:path'
import type { Project } from '../src/api'

test.use({launchOptions:{args:['--disable-gpu']}})
test('arXiv abstract citation and browser offline fault injection with real retry', async ({page,context,baseURL}) => {
  test.skip(process.env.PAPERLENS_E2E_NETWORK!=='1', 'Opt in to the public arXiv BM25 check')
  const label = process.env.PAPERLENS_E2E_RUN ?? 'network-'+Date.now()
  if (!/^[\w-]+$/.test(label)) throw new Error('Invalid output folder')
  const root = resolve('../.local/agent-browser',label)
  await mkdir(root,{recursive:true})
  const shot = (name:string) => page.screenshot({path:join(root,name+'.png'),animations:'disabled'})
  const errors:string[] = []
  page.on('pageerror',e=>errors.push(e.message))
  page.on('request',r=>{
    const url = new URL(r.url())
    if (url.protocol.startsWith('http') && url.origin!==baseURL) errors.push(url.origin)
  })
  await page.goto('/research/')
  await page.getByLabel('项目名称').fill('浏览器故障注入 · 仅摘要与断网恢复')
  await page.getByLabel('研究问题').fill('dense passage retrieval')
  await page.getByLabel('综合写作').uncheck()
  await page.getByLabel('自适应检索').uncheck()
  await page.locator('.options summary').click()
  await page.getByLabel('证据排序').selectOption('bm25')
  await page.getByLabel('本地模型规划').uncheck()
  await expect(page.getByLabel('证据排序')).toHaveValue('bm25')
  await expect(page.getByLabel('本地模型规划')).not.toBeChecked()
  await page.locator('.options summary').click()
  await page.getByLabel('联网检索').check()
  await page.getByLabel('arXiv').check()
  await page.getByLabel('PubMed').uncheck()
  await page.getByLabel('Crossref').uncheck()
  await expect(page.getByLabel('综合写作')).not.toBeChecked()
  const queued = page.waitForResponse(r => r.request().method()==='POST' && r.url().endsWith('/run'))
  await page.getByRole('button',{name:'开始研究'}).click()
  const response = await queued
  const settings = {ranker:'bm25',online:true,model:false,generative:false,quality:false,matrix:false,adaptive:false,sources:['arxiv']}
  expect(response.request().postDataJSON()).toMatchObject(settings)
  expect(response.ok()).toBe(true)
  const id = (await response.json()).id
  await expect(page.getByTestId('status')).toHaveText(/已完成|运行失败/,{timeout:480_000})
  const project:Project = await (await page.request.get('/api/research/projects/'+id)).json()
  await writeFile(join(root,'arxiv.json'),JSON.stringify(project,null,2)+'\n')
  expect(project.status,project.error).toBe('completed')
  expect(project.settings).toMatchObject(settings)
  expect(project.budget.tokens).toBe(0)
  const abstracts = project.papers.filter(d=>d.access==='abstract')
  expect(abstracts.length,project.warnings.join(' / ')).toBeGreaterThan(0)
  const lookup = project.trace.find(t=>t.node==='retrieval' && t.detail.includes('literature_search'))
  expect(lookup).toBeDefined()
  console.log('BM25',id,project.run_id,'tokens',project.budget.tokens,'abstracts',abstracts.length,'of',project.papers.length)
  console.log(lookup!.detail)
  for (const doc of abstracts) {
    expect(doc.has_pdf).toBe(false)
    expect(doc.source).toBe('arxiv')
    expect(new URL(doc.url).hostname).toBe('arxiv.org')
    const evidence = project.evidence.filter(e => e.paper_id===doc.id)
    expect(evidence.length).toBeGreaterThan(0)
    for (const e of evidence) expect(e).toMatchObject({kind:'abstract',page:0,bbox:[]})
    const cited = evidence.find(e => project.claims.some(c => c.evidence_ids.includes(e.id)))!
    expect(cited).toBeDefined()
    await page.locator('.claim .cite[title="'+cited.id+'"]').first().click()
    const card = page.locator('.inspector .card.selected')
    await expect(card.locator('.meta .tag')).toHaveText('仅摘要')
    await expect(card.locator('blockquote')).toHaveText(cited.text)
    await expect(card.getByRole('button',{name:'定位原文'})).toHaveCount(0)
    await expect(card.getByRole('link',{name:'来源'})).toHaveAttribute('href',doc.url)
    if(doc===abstracts[0]) await shot('citation')
    await card.locator('.doc-title').click()
    await expect(card.locator('h3')).toHaveText(doc.title)
    await expect(card.locator('.meta .tag')).toHaveText('仅摘要')
    await expect(card.getByRole('button',{name:'打开 PDF'})).toHaveCount(0)
    await card.locator('summary').click()
    await expect(card.locator('details p')).toHaveText(doc.abstract)
    if(doc===abstracts[0]) await shot('abstract')
  }

  await page.getByRole('button',{name:'研究记忆'}).click()
  const revision = '/api/research/projects/'+project.id+'/revisions/'+project.run_id
  const read = page.getByRole('button',{name:'查看运行版本'})
  // Chrome context only. No server-side fault, response substitution or host network change.
  await context.setOffline(true)
  try {
    const failed = page.waitForEvent('requestfailed',r=>r.url().endsWith(revision))
    await read.click()
    const request = await failed
    const error = request.failure()?.errorText
    expect(error).toContain('ERR_INTERNET_DISCONNECTED')
    await expect(page.locator('.content p.warn')).toContainText('连接本地服务失败')
    await expect(page.locator('.archive')).toHaveCount(0)
    console.log('Browser-only offline fault injection:',error,await page.locator('.content p.warn').innerText())
    await shot('offline-injected')
  } finally {
    await context.setOffline(false)
  }
  const retried = page.waitForResponse(r=>r.url().endsWith(revision))
  await read.click()
  const ok = await retried
  expect(ok.status()).toBe(200)
  const archive:Project = await ok.json()
  expect(archive.run_id).toBe(project.run_id)
  expect(archive.id).toBe(project.id)
  await expect(page.locator('.content p.warn')).toHaveCount(0)
  await expect(page.locator('.archive section')).toHaveCount(project.sections.length)
  expect(errors).toEqual([])
  console.log('Online retry: HTTP',ok.status(),'same run',archive.run_id,'sections',archive.sections.length)
  await shot('recovered')
})
