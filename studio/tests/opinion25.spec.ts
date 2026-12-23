import { test, expect } from '@playwright/test'
import { readFile, mkdir } from 'node:fs/promises'
import { resolve } from 'node:path'
import { canReread, type Project } from '../src/api'
import { browserFiles } from './qualityBrowser'

// Additional user action after baseline scoring. No automatic response changes or extra generation in the study.
test('review each eligible disputed statement once and preserve the original revision',async({page,request,baseURL})=>{
  const label=process.env.PAPERLENS_E2E_REREAD25
  test.skip(!label,'Explicit opt-in, consumes additional local inference')
  if(!label || !/^[\w-]+$/.test(label)) throw new Error('Invalid report folder')
  const { root, save, capture }=browserFiles('25')
  const initial:Project=JSON.parse(await readFile(resolve('../.local/agent-browser',label,'removed.json'),'utf8'))
  const url='/api/research/projects/'+encodeURIComponent(initial.id)
  const original=url+'/revisions/'+encodeURIComponent(initial.run_id)
  const response=await request.get(original)
  expect(response.ok()).toBeTruthy()
  const archive=await response.json()
  const current:Project=await (await request.get(url)).json()
  expect(current.run_id).toBe(initial.run_id)
  expect(current.insights).toEqual(initial.insights)
  expect(initial.strong?.rereads??0).toBe(0)
  const items=initial.insights!.filter(i=>canReread(initial,i)).slice(0,3)
  expect(items.length).toBeGreaterThan(0)
  await mkdir(root,{recursive:true})
  await page.route('**/*',route=>{
    const r=route.request()
    if(r.url().startsWith('http') && new URL(r.url()).origin!==baseURL)return route.abort()
    if(r.method()!=='GET' && !(r.method()==='POST' && r.url().endsWith('/reread')))return route.abort()
    return route.continue()
  })
  await page.goto('/research/#project/'+initial.id)
  let total=0
  for(const [i,item] of items.entries()){
    const row=page.locator('.insight[data-insight-id="'+item.id+'"]')
    const action=row.getByRole('button',{name:'单句复核',exact:true})
    await expect(action).toBeVisible()
    const reply=page.waitForResponse(r=>r.url().endsWith('/insights/'+item.id+'/reread'),{timeout:150_000})
    await action.click()
    const res=await reply
    expect(res.ok()).toBeTruthy()
    const updated:Project=await res.json()
    const revised=updated.insights!.find(x=>x.id===item.id)!
    await save('claim-'+i,{before:item,after:revised,run:initial.run_id})
    expect(revised.text).toEqual(item.text)
    expect(revised.evidence_ids).toEqual(item.evidence_ids)
    expect(revised.version).toBe(item.version+1)
    expect(revised.second_opinion!.tokens).toBeGreaterThan(0)
    total+=revised.second_opinion!.tokens
    expect(updated.strong?.rereads).toBe(i+1)
    expect(updated.strong?.reread_tokens).toBe(total)
    await expect(row.locator('.second-opinion')).toContainText(String(revised.second_opinion!.tokens))
    await expect(action).toHaveCount(0)
    await row.locator('.cite').first().click()
    await expect(page.locator('.inspector .card.selected mark').first()).toBeVisible()
    await row.evaluate(el=>el.scrollIntoView({block:'center'}))
    await capture(page,'review-'+i)
  }
  expect(await (await request.get(original)).json()).toEqual(archive)
  await save('check',{case:'removed',run:initial.run_id,asOriginallyScored:true,immutableSnapshot:true,extraTokens:total,claims:items.map(i=>i.id)})
})
