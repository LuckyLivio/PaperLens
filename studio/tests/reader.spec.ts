import { test, expect } from '@playwright/test'
import { createHash } from 'node:crypto'
import { mkdir, readFile, writeFile } from 'node:fs/promises'
import { resolve, join } from 'node:path'
import type { Project } from '../src/api'

// Never photograph the unfiltered reader library, even on an assertion failure.
test.use({launchOptions:{args:['--disable-gpu']},screenshot:'off',trace:'off'})
test('reuse existing public DPR MinerU blocks in a new BM25 workspace', async ({page,baseURL}) => {
  test.skip(process.env.PAPERLENS_E2E_READER!=='1','Requires previously parsed public DPR.pdf in the local reader')
  const label = process.env.PAPERLENS_E2E_RUN ?? 'reader-'+Date.now()
  if (!/^[\w-]+$/.test(label)) throw new Error('Invalid output folder')
  const root = resolve('../.local/agent-browser',label)
  await mkdir(root,{recursive:true})
  const shot = (name:string) => page.screenshot({path:join(root,name+'.png'),animations:'disabled'})
  const digest = '2abfc7991519be2b8ce30215905516fdb593218b7bf59e50ece0d8a088a7c4d5'
  const errors:string[] = []
  let runs = 0
  page.on('pageerror',e=>errors.push(e.message))
  page.on('request',r=>{
    const url = new URL(r.url())
    if (url.protocol.startsWith('http') && url.origin!==baseURL) errors.push(url.origin)
    if (url.pathname.endsWith('/run')) runs++
  })
  const created = await page.request.post('/api/research/projects',{data:{
    title:'浏览器验收 · 复用 MinerU 文献',topic:'dense passage retrieval',
  }})
  expect(created.ok()).toBe(true)
  const id = (await created.json()).id
  await page.goto('/research/#project/'+id)
  await expect(page.locator('.brand')).toContainText('Agent 2.1')
  const list = page.waitForResponse(r=>r.url().endsWith('/api/research/reader'))
  await page.getByRole('button',{name:'从单篇库添加'}).click()
  expect((await list).ok()).toBe(true)
  await page.getByLabel('筛选单篇库文献').fill(digest)
  const doc = page.locator('.reader-picker .entry')
  await expect(doc).toHaveCount(1)
  await expect(doc).toContainText('MinerU')
  await expect(doc).toContainText(digest.slice(0,8))
  await shot('reader-selected')
  const importing = page.waitForResponse(r=>r.url().endsWith('/reader/'+digest))
  await doc.getByRole('button',{name:/^添加 /}).click()
  const added = await importing
  expect(added.status()).toBe(200)
  const attached:Project = await added.json()
  expect(attached.status).toBe('idle')
  expect(attached.papers).toHaveLength(1)
  const paper = attached.papers[0]
  expect(paper.digest).toBe(digest)
  expect(paper.parser?.name).toBe('MinerU')
  await expect(page.locator('.inspector .card.selected')).toContainText('MinerU')
  await expect(page.getByTestId('status')).toHaveText('待运行')
  expect(runs).toBe(0)
  await page.getByLabel('综合写作').uncheck()
  await page.getByLabel('自适应检索').uncheck()
  await page.getByLabel('联网检索').uncheck()
  await page.locator('.options summary').click()
  await page.getByLabel('证据排序').selectOption('bm25')
  await page.getByLabel('本地模型规划').uncheck()
  await expect(page.getByLabel('证据排序')).toHaveValue('bm25')
  await page.locator('.options summary').click()
  await shot('reader-attached')
  await page.getByRole('button',{name:'运行研究'}).click()
  await expect(page.getByTestId('status')).toHaveText(/已完成|运行失败/,{timeout:180_000})
  const p:Project = await (await page.request.get('/api/research/projects/'+id)).json()
  await writeFile(join(root,'mineru.json'),JSON.stringify(p,null,2)+'\n')
  expect(p.status,p.error).toBe('completed')
  expect(p.settings).toMatchObject({ranker:'bm25',model:false,generative:false,online:false})
  expect(p.budget.tokens).toBe(0)
  expect(runs).toBe(1)
  const evidence = p.evidence.filter(e=>e.kind==='text')
  expect(evidence.length).toBeGreaterThan(0)
  expect(evidence.every(e=>e.parser==='MinerU' && !!e.reader_block)).toBe(true)
  const source = evidence.find(e=>p.claims.some(c=>c.evidence_ids.includes(e.id)))!
  expect(source).toBeDefined()
  await page.locator('.claim .cite[title="'+source.id+'"]').first().click()
  const card = page.locator('.inspector .card.selected')
  await expect(card.locator('.meta')).toContainText('MinerU')
  await expect(card.locator('blockquote')).toHaveText(source.text)
  await shot('reader-citation')
  const pdf = page.waitForResponse(r=>r.url().endsWith('/papers/'+paper.id+'/pdf'))
  await card.getByRole('button',{name:'定位原文'}).click()
  expect(createHash('sha256').update(await (await pdf).body()).digest('hex')).toBe(digest)
  const highlight = page.getByTestId('highlight')
  await expect(highlight).toBeVisible({timeout:180_000})
  await expect(page.locator('.pdf-tools span')).toContainText(source.page+' / '+paper.parser!.pages)
  const box = await highlight.evaluate(el=>{
    const parent=el.parentElement!.getBoundingClientRect(),rect=el.getBoundingClientRect()
    return [(rect.x-parent.x)/parent.width,(rect.y-parent.y)/parent.height,
      (rect.right-parent.x)/parent.width,(rect.bottom-parent.y)/parent.height]
  })
  source.bbox.forEach((n,i)=>expect(box[i]).toBeCloseTo(n,3))
  await shot('reader-location')
  await page.getByRole('button',{name:'关闭原文'}).click()
  const wait = page.waitForEvent('download')
  await page.locator('.downloads summary').click()
  await page.getByRole('button',{name:'Markdown',exact:true}).click()
  const path=join(root,'reader.md')
  await (await wait).saveAs(path)
  const md = await readFile(path,'utf8')
  expect(md).toContain('PaperLens Agent 2.1')
  expect(md).toContain(source.id)
  expect(errors).toEqual([])
  console.log('Agent 2.1 UI + Markdown',p.id,p.run_id,'BM25 tokens',p.budget.tokens)
  console.log('DPR',digest,'MinerU',paper.parser!.version,'pages',paper.parser!.pages,'text evidence',evidence.length)
  console.log('PDF highlight page',source.page,'block',source.reader_block,'evidence',source.id)
})
