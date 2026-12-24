import { test, expect } from '@playwright/test'
import { join } from 'node:path'
import { defaults, settingsFor, type Run } from '../src/api'

const config = { available:true, default:true, composer:'2.6', model:'', info:'' }

test('restore the saved profile only for compatible runs', () => {
  expect(defaults(config).accuracy_profile).toBe('accuracy-40d')
  expect(settingsFor({settings:{ ...defaults(config), accuracy_profile:undefined }}, config).accuracy_profile).toBe('accuracy-30a')
  const settings = { ...defaults(config), composer:'2.6', ranker:'v2b' as const, accuracy_profile:'accuracy-31d' as const }
  expect(settingsFor({settings}, config).accuracy_profile).toBe('accuracy-31d')
  expect(settingsFor({settings:{ ...settings, accuracy_profile:'accuracy-31c' }}, config).accuracy_profile).toBe('accuracy-31c')
  for (const accuracy_profile of ['accuracy-40e','accuracy-40f','accuracy-40g','accuracy-40h','accuracy-40i'] as const) {
    expect(settingsFor({settings:{ ...settings, accuracy_profile }}, config).accuracy_profile).toBe(accuracy_profile)
  }
  for (const options of [
    settingsFor({settings}, { ...config, composer:'2.5' }),
    settingsFor({settings:{ ...settings, matrix:false }}, config),
    defaults({ ...config, default:false }),
  ]) {
    expect(options).not.toHaveProperty('accuracy_profile')
    expect(options.ranker).toBe('paperrank')
  }
})

test('built workbench submits the selected profile and clears it when local enhancement is disabled', async ({page}) => {
  // Exercise the built UI and intercept all requests. No model, network search or database writes.
  const runs:Run[] = []
  const project = { id:'settings', title:'Settings', topic:'Question', status:'idle', run_id:'',
    papers:[], trace:[], warnings:[], plan:[], sections:[], claims:[], evidence:[], settings:{} }
  await page.route('**/*', route => {
    const request = route.request()
    const path = new URL(request.url()).pathname
    if (path==='/research/') return route.fulfill({ path:join('dist','index.html') })
    if (/^\/research\/assets\/[-\w.]+$/.test(path)) return route.fulfill({ path:join('dist',path.slice('/research/'.length)) })
    if (path==='/api/research/strong') return route.fulfill({ json:config })
    if (path==='/api/research/projects') return route.fulfill({ json:request.method()==='POST' ? project : [] })
    if (path==='/api/research/projects/settings/run') {
      const args = request.postDataJSON()
      runs.push(args)
      return route.fulfill({ json:{ ...project, run_id:String(runs.length), settings:args } })
    }
    return route.abort()
  })
  await page.goto('/research/')
  const menu = page.locator('.options summary')
  const profile = page.getByLabel('问答策略')
  await page.getByLabel('研究问题').fill(project.topic)
  await page.getByLabel('联网检索').check()
  await menu.click()
  await expect(profile).toHaveValue('accuracy-40d')
  await expect(profile.locator('option[value="accuracy-40a"]')).toHaveCount(1)
  await expect(profile.locator('option[value="accuracy-40b"]')).toHaveCount(1)
  await expect(profile.locator('option[value="accuracy-40c"]')).toHaveCount(1)
  await expect(profile.locator('option[value="accuracy-40d"]')).toHaveCount(1)
  await expect(profile.locator('option[value="accuracy-40g"]')).toHaveCount(1)
  await expect(profile.locator('option[value="accuracy-40i"]')).toHaveCount(1)
  await expect(profile.locator('option[value="accuracy-40e"],option[value="accuracy-40f"]')).toHaveCount(0)
  await page.getByRole('button', { name:'开始研究' }).click()
  await expect.poll(() => runs[0]?.accuracy_profile).toBe('accuracy-40d')
  await page.locator('.planner .options summary').click()
  await expect(profile).toHaveValue('accuracy-40d')
  await page.getByLabel('2.3 证据矩阵').uncheck()
  await expect(profile).toHaveCount(0)
  await page.getByLabel('本地增强').check()
  await expect(profile).toHaveValue('accuracy-40d')
  await profile.selectOption('accuracy-31d')
  const run = page.getByRole('button', { name:'运行研究' })
  await run.click()
  await expect.poll(() => runs[1]?.accuracy_profile).toBe('accuracy-31d')
  await menu.click()
  await page.getByLabel('证据排序').selectOption('v2b')
  await page.getByLabel('本地增强').uncheck()
  await expect(profile).toHaveCount(0)
  await run.click()
  await expect.poll(() => runs[2]).toMatchObject({ strong:false, ranker:'paperrank' })
  expect(runs[2]).not.toHaveProperty('accuracy_profile')
})
