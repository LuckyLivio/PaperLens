import { test, expect, type Page } from '@playwright/test'
import { mkdir, readFile } from 'node:fs/promises'
import { join } from 'node:path'
import { insightVerdict, type Project } from '../src/api'
import { browserFiles, timeout } from './qualityBrowser'
import { inspectStages } from './writerChecks'

export type MatrixCase = {key:string; input:string[]; topic:string; added?:string}

export function matrixSession(version:'23'|'24'|'25') {
  const {root, save, capture, file, inspectPdf, inspectNumbers, identify, digest} = browserFiles(version)
  const mode = {strong:version!=='23',matrix:true,quality:true,generative:true,review:false,model:false,online:false,adaptive:false,ranker:'paperrank'}
  const errors:string[] = []

  test.beforeEach(async ({page,baseURL})=>{
    test.skip(process.env['PAPERLENS_E2E_QUALITY'+version]!=='1','Explicit local GPU acceptance only')
    test.setTimeout(2_000_000)
    await mkdir(root,{recursive:true})
    errors.length=0
    page.on('pageerror',e=>errors.push(e.message))
    page.on('request',r=>{
      const u=new URL(r.url())
      if (u.protocol.startsWith('http') && u.origin!==baseURL) errors.push('External origin '+u.origin)
    })
    await page.goto('/research/')
    await expect(page.locator('.brand')).toContainText('Agent 2.5')
    await expect(page.getByLabel('综合写作')).toBeChecked()
    await expect(page.getByLabel('联网检索')).not.toBeChecked()
    await expect(page.getByLabel('分项综述')).not.toBeChecked()
    await expect(page.getByLabel('自适应检索')).not.toBeChecked()
    await page.locator('.options summary').click()
    const strong=page.getByLabel('本地增强')
    if(mode.strong) {
      const config=await (await page.request.get('/api/research/strong')).json()
      expect(config.available,config.info).toBe(true)
      expect(await strong.isChecked()).toBe(Boolean(config.default))
      await strong.check()
      await expect(page.locator('.enhancement')).toContainText(config.model)
    } else if (await strong.isChecked()) await strong.uncheck()
    await expect(page.getByLabel('2.3 证据矩阵')).toBeChecked()
    await expect(page.getByLabel('证据排序')).toHaveValue('paperrank')
    await expect(page.getByLabel('本地模型规划')).not.toBeChecked()
    await expect(page.getByLabel('2.2 逐事实核验')).toBeChecked()
    await page.locator('.options summary').click()
  })
  test.afterEach(()=>expect(errors).toEqual([]))

  async function inspect(page:Page,p:Project,name:string,ids:string[]) {
    const files=await identify(page,p,ids)
    const matrix=p.matrix!
    const tableFallback=version==='25' && name==='tracking' && p.strong?.status==='fallback' && !matrix?.dimensions?.length
    if(!tableFallback) {
      expect(matrix,'Matrix required for these text questions').toBeTruthy()
      expect(matrix.papers.slice().sort()).toEqual([...files.keys()].sort())
      expect(matrix.dimensions.length).toBeGreaterThan(0)
      expect(matrix.cells).toHaveLength(matrix.dimensions.length*matrix.papers.length)
    }
    if(mode.strong) {
      expect.soft(p.strong?.status,p.strong?.info).toBe(tableFallback?'fallback':'ready')
      const result=page.locator('.enhancement-result')
      await expect(result).toContainText(p.strong!.model)
      await expect(result).toContainText(p.strong!.seconds.toFixed(1)+' 秒')
      if(p.strong?.info) await expect(result).toContainText(p.strong.info)
      if(tableFallback) await expect(result).toContainText('增强已回退')
      if(version==='25') await inspectStages(page,p,name,capture)
    }
    const enhanced = p.strong?.status==='ready' && !!p.insights?.length
    if (p.synthesis && !enhanced) await expect(page.locator('article .synthesis')).toHaveText(p.synthesis)
    const facts=p.insights ?? []
    await expect(page.locator('.insight')).toHaveCount(facts.length)
    const group=enhanced?'.ordered':'.lead'
    if(enhanced) {
      await expect(page.locator('article .synthesis')).toHaveCount(0)
      const main=facts.filter(f=>f.status==='supported' && f.origin!=='gap')
      const visible=await page.locator('.ordered .insight').evaluateAll(cards=>cards.map(card=>card.getAttribute('data-insight-id')))
      expect(visible).toEqual(main.map(i=>i.id))
      expect.soft(main.length,'Verified synthesis cannot be empty').toBeGreaterThan(0)
      let previous=-1
      for(const item of main) {
        const pos=(p.synthesis ?? '').indexOf(item.text)
        expect.soft(pos,'Export text follows supported statements').toBeGreaterThan(previous)
        previous=pos
        const panel=page.locator('.ordered .insight[data-insight-id="'+item.id+'"]')
        const ref=p.evidence.find(e=>item.evidence_ids[0]===e.id)!
        await expect(panel.locator('.paper-no')).toHaveText('P'+(matrix.papers.indexOf(ref.paper_id)+1))
        await expect(panel.locator('.page-label')).toHaveText('p. '+ref.page)
        await panel.locator('.page-label').click()
        await expect(page.locator('.inspector .card.selected .meta b')).toHaveText('['+(p.evidence.indexOf(ref)+1)+']')
        await panel.locator('.paper-label').click()
        await expect(page.locator('.inspector .card.selected h3')).toHaveText(p.papers.find(p=>p.id===ref.paper_id)!.title)
      }
      await save(name+'-display',{visible,disputed:facts.filter(i=>i.status!=='supported').map(i=>i.id),strong:p.strong})
    }
    const leads=enhanced || tableFallback ? [] : matrix.leads || []
    await expect(page.locator('.lead .insight')).toHaveCount(leads.length)
    if(leads.length) {
      const axis=matrix.dimensions.find(d=>d.id===matrix.lead_dimension)!
      expect(axis).toBeDefined()
      await expect(page.locator('.lead h3')).toContainText(axis.label)
      const compared=new Set<string>()
      for (const id of leads) {
        const item=facts.find(f=>f.id===id)!
        expect(item.status).toBe('supported')
        const source=p.evidence.find(e=>e.id===item.evidence_ids[0])!.paper_id
        expect(compared.has(source)).toBe(false)
        compared.add(source)
        const card=page.locator('.lead .insight[data-insight-id="'+id+'"]')
        await expect(card.locator('.paper-no')).toHaveText('P'+(matrix.papers.indexOf(source)+1))
        await card.locator('.paper-label').click()
        await expect(page.locator('.inspector .card.selected h3')).toHaveText(p.papers.find(doc=>doc.id===source)!.title)
        if(item.origin==='model') await expect(card.getByRole('button',{name:'人工修订'})).toBeEnabled()
      }
    }
    if (await page.locator(group+' .cite').count()) {
      await page.locator(group+' .cite').first().click()
      await page.locator(group).scrollIntoViewIfNeeded()
      await capture(page,name+'-lead')
      const previous=page.viewportSize()!
      await page.setViewportSize({width:390,height:844})
      await page.getByRole('button',{name:'收起证据'}).click()
      await expect(page.locator(group)).toBeVisible()
      await page.locator(group).evaluate(el=>el.scrollIntoView({block:'start'}))
      expect.soft(await page.locator(group).evaluate(el=>el.scrollWidth<=el.clientWidth),'Mobile comparison width').toBe(true)
      await capture(page,name+'-mobile')
      await page.setViewportSize(previous)
    }
    const opened=new Set<string>()
    for (const item of facts) {
      const card=page.locator('.insight[data-insight-id="'+item.id+'"]')
      await expect(card.locator('p').first()).toContainText(item.text)
      await expect(card.locator('.head .tag')).toHaveText(insightVerdict(item))
      if (item.origin==='model' || item.origin==='extract') {
        expect.soft(item.evidence_ids,item.id).toHaveLength(1)
      }
      for(const eid of new Set(item.evidence_ids)) {
        const index=p.evidence.findIndex(e=>e.id===eid)
        expect(index,eid).toBeGreaterThanOrEqual(0)
        const number='['+(index+1)+']'
        await card.getByRole('button',{name:number,exact:true}).click()
        await expect(page.locator('.inspector .card.selected .meta b')).toHaveText(number)
        const e=p.evidence[index]
        if(version==='25' && name==='tracking') {
          await inspectNumbers(page,e,files.get(e.paper_id)!,name+'-'+index+'-'+facts.indexOf(item),item.text)
        }
        if(tableFallback && !opened.has(e.paper_id)) {
          await inspectPdf(page,e,files.get(e.paper_id)!,name)
          opened.add(e.paper_id)
        }
      }
    }
    if(tableFallback) {
      await save(name+'-display',{fallback:p.strong,opened:[...opened]})
      console.log(name,'no matrix',p.strong!.info,'PDFs opened',opened.size)
      expect.soft(opened.size,'Cited PDFs reachable through same-table mode').toBe(files.size)
      return downloads(page,p,name)
    }
    await page.getByRole('button',{name:'查看证据矩阵'}).click()
    const table=page.getByRole('table',{name:'证据矩阵'})
    await expect(table).toBeVisible()
    if (matrix.assessment) await expect(page.locator('.matrix .synthesis')).toHaveText(matrix.assessment)
    await expect(table.locator('td')).toHaveCount(matrix.cells.length)
    await expect(table.locator('thead .doc-title')).toHaveCount(files.size)
    await capture(page,name+'-matrix')
    for(const [index,pid] of matrix.papers.entries()) {
      await table.locator('thead .doc-title').nth(index).click()
      await expect(page.locator('.inspector .card.selected h3')).toHaveText(p.papers.find(doc=>doc.id===pid)!.title)
    }
    const links:unknown[]=[]
    const labels={supported:'核验支持',extract:'原文摘录',insufficient:'证据不足',conflict:'存在冲突'}
    for (const dim of matrix.dimensions) {
      for (const pid of matrix.papers) {
        const source=files.get(pid)!
        const c=matrix.cells.find(cell=>cell.paper_id===pid && cell.dimension===dim.id)!
        expect(c,source.id+' / '+dim.id).toBeDefined()
        const cell=table.locator('td[data-paper="'+pid+'"][data-dimension="'+dim.id+'"]')
        await expect(cell.locator('.tag')).toHaveText(labels[c.status])
        await expect(cell.locator('.cite')).toHaveCount(c.evidence_ids.length)
        if (c.status==='supported' || c.status==='extract') {
          expect.soft(c.evidence_ids.length,c.dimension+' / '+source.id).toBeGreaterThan(0)
        }
        if (c.status==='insufficient' || c.status==='conflict') {
          expect.soft(c.reason.length,'Gap reason').toBeGreaterThan(0)
          await expect(cell).toContainText(c.reason)
        }
        const claims = c.claim_ids.map(cid=>facts.find(f=>f.id===cid)!)
        for (const claim of claims) {
          expect(claim,source.id+' / '+dim.id).toBeDefined()
          await expect(cell).toContainText(claim.text)
          for(const eid of claim.evidence_ids) expect.soft(c.evidence_ids,claim.id).toContain(eid)
          const ref=c.evidence_ids.find(eid=>claim.evidence_ids.includes(eid))
          if(ref) {
            await cell.locator('button[data-claim="'+claim.id+'"]').click()
            await expect(cell.locator('[data-eid="'+ref+'"]')).toHaveClass(/chosen/)
          }
        }
        const evidence=c.evidence_ids.map(id=>p.evidence.find(e=>e.id===id)!)
        links.push({source:source.id,dimension:dim,cell:c,claims,evidence})
        for (const e of evidence) {
          expect(e).toBeDefined()
          expect(e.paper_id,e.id).toBe(pid)
          const btn=cell.locator('[data-eid="'+e.id+'"]')
          await btn.click()
          await expect(btn).toHaveClass(/chosen/)
          await expect(cell).toHaveClass(/chosen/)
          const selected=page.locator('.inspector .card.selected')
          await expect(selected.locator('.meta b')).toHaveText('['+(p.evidence.indexOf(e)+1)+']')
          await expect(selected.locator('.doc-title')).toHaveText(p.papers.find(doc=>doc.id===pid)!.title)
          if(e.kind!=='table' || !e.cells?.length) {
            await expect(selected.locator('blockquote')).toHaveText(e.text)
            if(claims.some(f=>f.passages?.some(text=>text && e.text.includes(text)))) {
              await expect(selected.locator('blockquote mark').first()).toBeVisible()
            }
          }
          if(!opened.has(pid)) {
            await capture(page,name+'-matrix-'+source.id)
            await inspectPdf(page,e,source,name)
            opened.add(pid)
          }
        }
      }
    }
    await save(name+'-links',{run:p.run_id,synthesis:p.synthesis,assessment:matrix.assessment,gaps:p.gaps,links})
    console.log(name,'cells',links.length,'model',facts.filter(f=>f.origin==='model').length,
      'extract',facts.filter(f=>f.origin==='extract').length,'PDFs opened',opened.size)
    expect.soft(opened.size,'Source PDFs reachable through matrix citations').toBe(files.size)
    await downloads(page,p,name)
  }

  async function downloads(page:Page,p:Project,name:string) {
    for(const ext of ['md','csv','docx','pdf']) {
      const receive=page.waitForEvent('download',{timeout:120_000})
      await page.locator('.downloads summary').click()
      const label=ext==='md'?'Markdown':ext.toUpperCase()
      await page.getByRole('button',{name:label,exact:true}).click()
      const file=await receive
      const path=join(root,name+'.'+ext)
      await file.saveAs(path)
      expect.soft(file.suggestedFilename()).toBe('PaperLens-'+p.id.slice(0,8)+'.'+ext)
      expect.soft((await readFile(path)).length,'Nonempty '+ext).toBeGreaterThan(0)
      await expect(page.locator('.toast')).toHaveCount(0)
    }
    const md=await readFile(join(root,name+'.md'),'utf8')
    expect.soft(md).toContain('PaperLens Agent 2.5')
    if(p.matrix?.dimensions?.length) expect.soft(md).toContain('证据矩阵')
    expect.soft(md).toContain(p.run_id)
    console.log(name,'downloaded Markdown, CSV, DOCX and PDF')
  }

  async function run(page:Page,name:string,topic:string,ids:string[],initial=false,full=false) {
    await save(name+'-input',{topic,ids,mode,full})
    const launched=page.waitForResponse(r=>r.request().method()==='POST' && r.url().endsWith('/run'),{timeout})
    const start=Date.now()
    await page.getByRole('button',{name:initial?'开始研究':full?'重新研究':/^(更新研究|运行研究)$/}).click()
    const response=await launched
    expect(response.ok(),await response.text()).toBe(true)
    const body=response.request().postDataJSON()
    expect(body).toMatchObject({...mode,topic})
    expect(Boolean(body.full)).toBe(full)
    const pending:Project=await response.json()
    await save(name+'-request',{body,id:pending.id,run:pending.run_id})
    await expect(page.locator('.toast')).toHaveCount(0,{timeout})
    await expect(page.getByTestId('status')).toHaveText(/已完成|运行失败/,{timeout})
    const duration=Date.now()-start
    const data:Project=await (await page.request.get('/api/research/projects/'+pending.id)).json()
    await save(name,data)
    await save(name+'-timing',{durationMs:duration,budget:data.budget,status:data.status})
    await capture(page,name)
    console.log(name,'project',data.id,'run',data.run_id,data.status,'ms',duration,'tokens',data.budget.tokens)
    expect(data.run_id).toBe(pending.run_id)
    expect(data.settings).toMatchObject(mode)
    expect(data.status,data.error).toBe('completed')
    await inspect(page,data,name,ids)
    return data
  }

  async function create(page:Page,task:MatrixCase) {
    await page.getByLabel('项目名称').fill('2.'+version.slice(-1)+' 矩阵验收 · '+task.input.join(' / '))
    await page.getByLabel('研究问题').fill(task.topic)
    await page.locator('input[type=file]').setInputFiles(await Promise.all(task.input.map(file)))
    return run(page,task.key,task.topic,task.input,true)
  }

  async function conditions(page:Page,task:MatrixCase) {
    const p=await create(page,task)
    const comparisons=p.papers.map(doc=>({
      title:doc.title,sha256:doc.digest,cells:p.matrix!.cells.filter(c=>c.paper_id===doc.id),
      claims:p.insights?.filter(item=>item.evidence_ids.some(eid=>p.evidence.some(e=>e.id===eid && e.paper_id===doc.id))),
    }))
    await save(task.key+'-conditions',{topic:p.topic,synthesis:p.synthesis,gaps:p.gaps,comparisons})
  }

  async function extend(page:Page,task:MatrixCase) {
    const ids=task.input
    const p=await create(page,task)
    await page.reload()
    await expect(page.getByLabel('继续提问或修改范围')).toHaveValue(p.topic)
    await expect(page.getByLabel('2.3 证据矩阵')).toBeChecked()
    expect(await page.getByLabel('本地增强').isChecked()).toBe(mode.strong)
    const added=task.added!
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
    const freshSupported=fresh?.filter(i=>i.status==='supported' && i.evidence_ids.some(eid=>
      next.evidence.some(e=>e.id===eid && e.paper_id===newId)
      && next.matrix!.cells.some(c=>c.paper_id===newId && c.claim_ids.includes(i.id) && c.evidence_ids.includes(eid))))
    const lost=p.insights?.filter(old=>!next.insights?.some(i=>i.id===old.id))
    await save('delta',{old:p.run_id,updated:next.run_id,unchanged,reused,fresh,freshSupported,lost,previous:p.matrix,current:next.matrix})
    console.log('Incremental unchanged sections',unchanged.length,'reused facts',reused?.length,'new paper facts',fresh?.length)
    expect.soft(fresh?.length ?? 0,'New paper used in synthesis').toBeGreaterThan(0)
    expect.soft(freshSupported?.length ?? 0,'Verified new paper statement linked to its own matrix citation').toBeGreaterThan(0)
    expect.soft(unchanged.length,'Preserve at least one unchanged original section').toBeGreaterThan(0)
    await page.getByRole('button',{name:'研究记忆'}).click()
    await page.locator('.record').filter({hasText:p.run_id}).getByRole('button',{name:'查看运行版本'}).click()
    await expect(page.locator('.archive .insight')).toHaveCount(p.insights!.length)
    for (const i of p.insights || []) await expect(page.locator('.archive')).toContainText(i.text)
    await page.locator('.archive').getByText('查看该版本证据矩阵').click()
    const archive=page.locator('.archive .matrix')
    await expect(archive.locator('td')).toHaveCount(p.matrix!.cells.length)
    const verified=new Set<string>()
    for (const c of p.matrix!.cells) {
      for (const eid of c.evidence_ids) {
        const e=p.evidence.find(row=>row.id===eid)!
        const href='/api/research/projects/'+p.id+'/revisions/'+p.run_id+'/papers/'+e.paper_id+'/pdf#page='+e.page
        await expect(archive.locator('a[href="'+href+'"]').first()).toBeVisible()
        if(!verified.has(e.paper_id)) {
          const pdf=await page.request.get(href,{timeout:120_000})
          expect(pdf.ok()).toBe(true)
          expect(digest(await pdf.body())).toBe(p.papers.find(doc=>doc.id===e.paper_id)!.digest)
          verified.add(e.paper_id)
        }
      }
    }
    await capture(page,task.key+'-archive')
    return {previous:p, current:next, reused:reused ?? []}
  }

  return {create, conditions, extend,run,save,capture,digest}
}
