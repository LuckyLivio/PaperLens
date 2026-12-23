import { test, expect, type Page } from '@playwright/test'
import { createHash } from 'node:crypto'
import { mkdir, readFile, writeFile } from 'node:fs/promises'
import { resolve, join } from 'node:path'
import type { Project } from '../src/api'

const docs = resolve('../.local/agent-demos')
const output = resolve('../.local/agent-browser', process.env.PAPERLENS_E2E_RUN || new Date().toISOString().replace(/[:.]/g, '-'))
const ranker = process.env.PAPERLENS_E2E_RANKER || 'paperrank'
const issues: string[] = []
test.beforeEach(async ({ page, baseURL }) => {
  await mkdir(output, { recursive: true })
  issues.length = 0
  page.on('pageerror', error => issues.push(error.message))
  page.on('request', request => {
    const url = new URL(request.url())
    if (url.protocol.startsWith('http') && url.origin !== baseURL) issues.push('External request to ' + url.origin)
  })
  await page.goto('/research/')
  await expect(page.getByRole('heading', { name:'新建研究' })).toBeVisible()
  // Preserve the extraction-only baseline for these regression tests.
  await page.getByLabel('综合写作').uncheck()
})
test.afterEach(async () => expect(issues).toEqual([]))

async function shot(page: Page, name: string) {
  await page.screenshot({ path: join(output, name + '.png'), animations:'disabled' })
}
async function verifiedFiles(names: string[]) {
  const manifest = JSON.parse(await readFile(resolve('tests/sources.json'),'utf8'))
  for (const name of names) {
    const digest = createHash('sha256').update(await readFile(join(docs,name))).digest('hex')
    expect(digest).toBe(manifest.find((p:{ filename:string }) => p.filename===name).sha256)
  }
  return names.map(name => join(docs,name))
}
async function start(page: Page, topic: string, names: string[], model = false) {
  await page.getByLabel('项目名称').fill('浏览器验收 · ' + names.map(n => n.replace('.pdf','')).join(' / '))
  await page.getByLabel('研究问题').fill(topic)
  if (ranker === 'bm25' || model) {
    await page.locator('.options summary').click()
    if (ranker === 'bm25') await page.getByLabel('证据排序').selectOption('bm25')
    if (model) await page.getByLabel('本地模型规划').check()
    await page.locator('.options summary').click()
  }
  await page.locator('input[type=file]').setInputFiles(await verifiedFiles(names))
  await expect(page.locator('.filelist button')).toHaveCount(names.length)
  const response = page.waitForResponse(r => r.url().endsWith('/run') && r.request().method()==='POST',{timeout:120_000})
  await page.getByRole('button',{name:'开始研究'}).click()
  const launch = await response
  expect(launch.ok(), await launch.text()).toBeTruthy()
}
async function snapshot(page: Page, name: string) {
  const pid = new URL(page.url()).hash.split('/').pop()
  const response = await page.request.get('/api/research/projects/' + pid)
  expect(response.ok()).toBeTruthy()
  const data:Project = await response.json()
  await writeFile(join(output,name + '.json'),JSON.stringify(data,null,2))
  console.log(name, data.status, data.id, data.run_id, 'sections',data.sections.length, 'claims',data.claims.length)
  return data
}
async function finish(page: Page, name: string) {
  await expect(page.getByTestId('status')).toHaveText(/已完成|运行失败/,{ timeout:480_000 })
  const result = await snapshot(page,name)
  expect(result.status,result.error).toBe('completed')
  expect(result.settings.ranker).toBe(ranker)
  expect(result.settings.quality).toBe(false)
  expect(result.settings.matrix).toBe(false)
  expect(result.trace.length).toBeGreaterThan(0)
  expect(result.claims.some(c => c.status==='supported')).toBe(true)
  return result
}
async function update(page: Page, button: string) {
  const launched = page.waitForResponse(r => r.url().endsWith('/run'))
  await page.getByRole('button',{name:button,exact:true}).first().click()
  expect((await launched).ok()).toBeTruthy()
}
async function inspect(page: Page, data: Project) {
  const cite = page.locator('.claim .cite:enabled').first()
  await cite.click()
  const evidence = data.evidence.find(e => e.id === data.claims.find(c => c.evidence_ids.length)?.evidence_ids[0])!
  await expect(page.locator('.card.selected blockquote')).toHaveText(evidence.text)
  expect(await page.evaluate(() => window.scrollY)).toBe(0)
  await shot(page,'report')
  await page.locator('.card.selected').getByRole('button',{ name:'定位原文' }).click()
  const box = page.getByTestId('highlight')
  await expect(box).toBeVisible({ timeout:60_000 })
  await expect(page.locator('.pdf-tools span')).toContainText(evidence.page + ' / ')
  const normalized = await box.evaluate(el => {
    const sheet = el.parentElement!.getBoundingClientRect()
    const rect = el.getBoundingClientRect()
    return [(rect.x-sheet.x)/sheet.width,(rect.y-sheet.y)/sheet.height,
      (rect.right-sheet.x)/sheet.width,(rect.bottom-sheet.y)/sheet.height]
  })
  evidence.bbox.forEach((v,i) => expect(normalized[i]).toBeCloseTo(v,3))
  await shot(page,'location')
  await page.getByRole('button',{name:'关闭原文'}).click()
  await page.getByRole('button',{name:'文献比较'}).click()
  await expect(page.locator('table tbody tr')).toHaveCount(5)
  await page.locator('table td button').first().click()
  await shot(page,'comparison')
  await page.getByRole('button',{name:'图表',exact:true}).click()
  await expect(page.getByTestId('plot').locator('svg')).toBeVisible()
  await page.locator('.data-row button').last().click()
  await shot(page,'chart')
  const table = data.charts.find(c => /p\.12 · Top-20$/i.test(c.title))
  if (ranker==='paperrank') expect(table, 'DPR Top-20 table not recovered').toBeDefined()
  if (table) {
    await page.getByLabel('选择图表').selectOption(table.id)
    const source = data.evidence.find(e => e.id===table.values[0].evidence_id)!
    expect(source.kind).toBe('table')
    expect(source.page).toBe(12)
    for (const [index,v] of table.values.entries()) {
      const row = page.locator('.data-row').nth(index)
      await expect(row).toContainText(v.label)
      await expect(row).toContainText(String(v.value))
      expect(source.text).toContain(String(v.value))
    }
    await page.locator('.data-row button').first().click()
    await expect(page.locator('.card.selected blockquote')).toHaveText(source.text)
    await shot(page,'table-chart')
    await page.locator('.card.selected').getByRole('button',{ name:'定位原文' }).click()
    await expect(page.getByTestId('highlight')).toBeVisible()
    await shot(page,'table-pdf')
    await page.getByRole('button',{name:'关闭原文'}).click()
  }
  await page.getByRole('button',{name:'证据图谱'}).click()
  await expect(page.getByTestId('plot').locator('svg')).toBeVisible()
  await expect(page.locator('.legend')).toBeVisible()
  await shot(page,'graph')
  await page.getByRole('button',{name:'Trace'}).click()
  await expect(page.locator('.record').first()).toBeVisible()
  await shot(page,'trace')
  await page.getByRole('button',{name:'研究记忆'}).click()
  await expect(page.locator('.record').first()).toContainText(data.topic)
  await page.getByRole('button',{name:'查看运行版本'}).first().click()
  await expect(page.locator('.archive h3')).toHaveCount(data.sections.length)
  await page.getByRole('button',{name:'研究报告'}).click()
  for (const ext of ['md','pdf','docx','csv']) {
    const download = page.waitForEvent('download', { timeout:60_000 })
    await page.locator('.downloads summary').click()
    await page.getByRole('button',{name:ext==='md'?'Markdown':ext.toUpperCase(),exact:true}).click()
    const file = await download
    const path = join(output,'report.' + ext)
    await file.saveAs(path)
    const bytes = await readFile(path)
    expect(bytes.length).toBeGreaterThan(120)
    if (ext==='pdf') expect(bytes.toString('ascii',0,5)).toBe('%PDF-')
    if (ext==='docx') expect(bytes.toString('ascii',0,2)).toBe('PK')
  }
}

test('retrieval methods, evidence coordinates, exports and incremental follow-up', async ({page}) => {
  await start(page, 'Compare dense passage retrieval and late interaction for passage ranking.', ['DPR.pdf','ColBERTv2.pdf'])
  const first = await finish(page,'retrieval')
  expect(first.papers.length).toBe(2)
  await inspect(page,first)
  await page.reload()
  await expect(page.locator('.claim')).toHaveCount(first.claims.length)
  await page.locator('input[type=file][multiple]').setInputFiles(await verifiedFiles(['RAG.pdf']))
  await expect(page.locator('.inspector .tabs button').nth(1)).toContainText('3')
  await update(page,'更新研究')
  const second = await finish(page,'incremental')
  expect(second.papers.length).toBe(3)
  expect(second.run_id).not.toBe(first.run_id)
  expect(second.sections.length).toBe(3)
  first.sections.forEach(s => expect(second.sections.find(x => x.id===s.id)).toEqual(s))
  await page.getByRole('button',{name:'Trace'}).click()
  await expect(page.locator('.record').first()).toBeVisible()
  await shot(page,'incremental')
  await page.getByRole('link',{name:'全部项目'}).click()
  await page.getByRole('button',{name:'资料库'}).click()
  await expect(page.locator('a.item[href="#project/'+second.id+'"]')).toHaveCount(3)
  await page.locator('a.item[href="#project/'+second.id+'"]').first().click()
  await expect(page.locator('.report-section')).toHaveCount(3)
  await page.setViewportSize({ width:390, height:840 })
  await page.locator('.claim .cite:enabled').first().click()
  await expect(page.locator('.card.selected')).toBeVisible()
  expect(await page.evaluate(() => document.body.scrollWidth)).toBeLessThanOrEqual(390)
  await shot(page,'mobile')
})

test('scientific pretraining, claim edit, conflict check and section refresh', async ({page}) => {
  const model = process.env.PAPERLENS_E2E_MODEL === '1'
  await start(page, 'How do BERT and SciBERT pretrain language models for scientific text?', ['BERT.pdf','SciBERT.pdf'], model)
  const first = await finish(page,'pretraining')
  if (model) {
    expect(first.provider).toBeTruthy()
    expect(first.provider).not.toBe('deterministic')
    expect(first.budget.tokens).toBeGreaterThan(0)
  }
  await shot(page,'pretraining')
  const index = first.claims.findIndex(c => c.status==='supported')
  const claim = page.locator('.claim').nth(index)
  await claim.getByRole('button',{name:'编辑'}).click()
  const original = first.claims[index].text
  // Controlled negation, never included in the report as a verified source.
  await claim.getByLabel('修改结论').fill('not ' + original)
  await claim.getByRole('button',{name:'保存并核验'}).click()
  await expect(claim.locator('.tag')).toHaveText(/冲突|证据不足/)
  await snapshot(page,'negation')
  await claim.getByRole('button',{name:'编辑'}).click()
  await claim.getByLabel('修改结论').fill(original)
  await claim.getByRole('button',{name:'保存并核验'}).click()
  await expect(claim.locator('.tag')).toHaveText('有证据支持')
  await update(page,'重做本节')
  const next = await finish(page,'local-revision')
  expect(next.sections[0].version).toBeGreaterThan(first.sections[0].version)
  expect(next.sections[1].version).toBe(first.sections[1].version)
})

test('execution controls and project reopen', async ({page}) => {
  await start(page,'Compare training data for BERT and dense retrieval.', ['BERT.pdf','DPR.pdf'])
  await page.getByRole('button',{name:'暂停'}).click()
  await expect(page.getByTestId('status')).toHaveText('已暂停',{timeout:180_000})
  await page.reload()
  await expect(page.getByTestId('status')).toHaveText('已暂停')
  await shot(page,'paused')
  await page.getByRole('button',{name:'继续',exact:true}).click()
  await finish(page,'resumed')
  await page.getByLabel('全量重新生成').check()
  await update(page,'重新研究')
  await page.getByRole('button',{name:'取消',exact:true}).click()
  await expect(page.getByTestId('status')).toHaveText('已取消',{timeout:180_000})
  await snapshot(page,'cancelled')
})

test('local form validation and navigation to legacy reader and lab', async ({page}) => {
  await page.locator('input[type=file]').setInputFiles({name:'invalid.txt',mimeType:'text/plain',buffer:Buffer.from('invalid')})
  await expect(page.locator('.warn')).toContainText('PDF')
  await expect(page.getByRole('button',{name:'开始研究'})).toBeDisabled()
  await page.getByRole('link',{name:'模型实验室'}).click()
  await expect(page.locator('.laboratory-workspace')).toBeVisible()
  await page.getByRole('button',{name:'Research', exact:true}).click()
  await page.getByRole('link',{name:'单篇阅读'}).click()
  await expect(page.getByRole('button',{name:'Workbench', exact:true})).toHaveAttribute('aria-pressed','true')
})

test('online MCP lookup from a public question', async ({page}) => {
  test.skip(process.env.PAPERLENS_LIVE !== '1', 'Opt in to public literature search')
  await page.getByLabel('项目名称').fill('浏览器验收 · 公开文献检索')
  await page.getByLabel('研究问题').fill('dense passage retrieval')
  await page.getByLabel('联网检索').check()
  await page.getByRole('button',{name:'开始研究'}).click()
  await expect(page.getByTestId('status')).toHaveText(/已完成|运行失败/,{ timeout:480_000 })
  const result = await snapshot(page,'public-search')
  expect(result.status,result.error).toBe('completed')
  expect(result.trace.some(t => t.node==='retrieval' && t.detail.includes('literature_search'))).toBe(true)
  expect(result.papers.length,result.warnings.join(' / ')).toBeGreaterThan(0)
  for (const p of result.papers) {
    if (p.access==='metadata') expect(result.evidence.some(e => e.paper_id===p.id)).toBe(false)
    if (p.access==='abstract') expect(result.evidence.filter(e => e.paper_id===p.id).every(e => e.page===0)).toBe(true)
  }
  await page.locator('.inspector .tabs button').nth(1).click()
  await expect(page.locator('.inspector .card')).toHaveCount(result.papers.length)
  await shot(page,'public-search')
})

test('invalid PDF recovery, deduplication, replacement and removal', async ({page}) => {
  await page.getByLabel('项目名称').fill('浏览器验收 · 文件操作')
  await page.getByLabel('研究问题').fill('How are scientific language models trained?')
  await page.locator('input[type=file]').setInputFiles({
    name:'invalid.pdf',mimeType:'application/pdf',buffer:Buffer.from('invalid'),
  })
  await page.getByRole('button',{name:'开始研究'}).click()
  await expect(page.getByRole('alert')).toContainText('PDF')
  await page.getByRole('button',{name:'关闭提示'}).click()
  const upload = page.locator('input[type=file][multiple]')
  await upload.setInputFiles(await verifiedFiles(['BERT.pdf']))
  await expect(page.locator('.inspector .card')).toHaveCount(1)
  const before = await snapshot(page,'source-added')
  const duplicate = page.waitForResponse(r => r.request().method()==='POST' && r.url().endsWith('/papers'))
  await upload.setInputFiles(await verifiedFiles(['BERT.pdf']))
  expect((await duplicate).ok()).toBeTruthy()
  await expect(page.locator('.inspector .card')).toHaveCount(1)
  const file = page.waitForEvent('filechooser')
  await page.getByRole('button',{name:'替换',exact:true}).click()
  page.once('dialog', d => d.accept())
  await (await file).setFiles(await verifiedFiles(['SciBERT.pdf']))
  await expect(page.locator('.inspector .card .meta')).toContainText('v2')
  const after = await snapshot(page,'source-replaced')
  expect(after.papers.length).toBe(1)
  expect(after.papers[0].id).toBe(before.papers[0].id)
  expect(after.papers[0].version).toBe(before.papers[0].version+1)
  page.once('dialog', d => d.accept())
  await page.getByTitle('移除文献').click()
  await expect(page.locator('.inspector .card')).toHaveCount(0)
  await expect(page.getByRole('button',{name:'运行研究'})).toBeDisabled()
})
