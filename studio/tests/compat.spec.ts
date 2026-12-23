import { test, expect } from '@playwright/test'
import { defaults, settingsFor, type Project } from '../src/api'
import { readFile, mkdir } from 'node:fs/promises'
import { join, resolve } from 'node:path'

test('new and legacy projects preserve distinct defaults', () => {
  expect(defaults()).toMatchObject({generative:true,online:false,model:false,adaptive:false})
  expect(settingsFor({})).toMatchObject({generative:false,online:false,model:false,adaptive:false})
  const old = { settings:{model:true, ranker:'bm25' as const, sources:['arxiv' as const]} }
  const input = settingsFor(old)
  expect(input).toMatchObject({generative:false,model:true,ranker:'bm25',sources:['arxiv']})
  input.sources.push('crossref')
  expect(old.settings.sources).toEqual(['arxiv'])
  expect(settingsFor({settings:{generative:true}})).toMatchObject({generative:true,model:false,online:false})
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
