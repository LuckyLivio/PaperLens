import { expect, type Page } from '@playwright/test'
import type { Project } from '../src/api'

// Compare the actual visible counters against the local project's response.
// The evidence passages and preregistered reference answers never enter prompts here.
export async function inspectStages(page:Page,p:Project,name:string,capture:(page:Page,key:string)=>Promise<Buffer>) {
  const result=page.locator('.enhancement-result')
  const {stages=[],coverage=[]}=p.strong!
  const details=result.locator('.writer-stages')
  if (stages.length) {
    const summary=details.locator('summary')
    await expect(summary).toContainText(stages.length+' 次')
    const capped=stages.filter(s=>s.finish==='length').length
    if(capped) await expect(summary).toContainText(capped+' 次达到上限')
    await summary.click()
    const rows=details.locator('tbody tr')
    await expect(rows).toHaveCount(stages.length)
    for(const [i,s] of stages.entries()) {
      const row=rows.nth(i)
      await expect(row.locator('th')).toHaveText(s.name)
      await expect(row.locator('td').last()).toHaveAttribute('title',s.finish)
      const counts=await row.locator('td').allTextContents()
      expect(counts.slice(0,5)).toEqual([s.input,s.output,s.reasoning_tokens ?? '—',s.final_tokens,s.seconds.toFixed(2)+' s'].map(String))
    }
  } else await expect(details).toHaveCount(0)
  const links=result.locator('.aspect-links')
  if(coverage.length) {
    await links.locator('summary').click()
    await expect(links).toContainText('按关键词关联')
    const checks=links.locator('li')
    await expect(checks).toHaveCount(coverage.length)
    for(const [i,c] of coverage.entries()) {
      await expect(checks.nth(i)).toContainText(c.aspect)
      const targets=checks.nth(i).locator('button')
      if(c.state==='open') {
        await expect(checks.nth(i)).toContainText('未关联')
        await expect(targets).toHaveCount(0)
      } else {
        const linked=new Set<string>()
        for(const target of await targets.all()) {
          await target.click()
          const id=await page.locator('.insight:focus').getAttribute('data-insight-id')
          expect(id).toBeTruthy()
          linked.add(id!)
        }
        expect.soft([...linked].sort(),'Links to current supported claims').toEqual([...new Set(c.claim_ids)].sort())
      }
    }
  } else await expect(links).toHaveCount(0)
  await result.evaluate(el=>el.scrollIntoView({block:'start'}))
  await capture(page,name+'-usage')
  if(name==='premise') {
    const previous=page.viewportSize()!
    await page.setViewportSize({width:390,height:844})
    expect.soft(await result.evaluate(el=>el.scrollWidth<=el.clientWidth),'Mobile usage width').toBe(true)
    await capture(page,name+'-usage-mobile')
    await page.setViewportSize(previous)
  }
  await page.getByRole('button',{name:'Trace',exact:true}).click()
  const trace=page.locator('.writer-status')
  await expect(trace).toContainText(p.strong!.model)
  await expect(trace.locator('.writer-stages tbody tr')).toHaveCount(stages.length)
  if(stages.length) await expect(trace.getByRole('table',{name:'增强生成调用明细'})).toBeVisible()
  await capture(page,name+'-trace')
  const previous=p.trace.find(t=>t.run_id!==p.run_id)
  if(previous) {
    await page.getByLabel('按任务筛选').selectOption(previous.run_id)
    await expect(trace).toHaveCount(0)
    await page.getByLabel('按任务筛选').selectOption(p.run_id)
    await expect(trace).toBeVisible()
  }
  await page.getByRole('button',{name:'研究报告',exact:true}).click()
}
