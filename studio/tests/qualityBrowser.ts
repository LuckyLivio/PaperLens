import { expect, type Page } from '@playwright/test'
import { readFile, writeFile } from 'node:fs/promises'
import { readFileSync } from 'node:fs'
import { createHash } from 'node:crypto'
import { join, resolve } from 'node:path'
import {cellTarget, type Project, type Evidence, type PdfTarget} from '../src/api'

export type Source = { id:string; title:string; pages:number; sha256:string }
export const timeout = 650_000
export function browserFiles(version:'22'|'23'|'24'|'25') {
  const sources:Source[] = JSON.parse(readFileSync(resolve('tests/quality'+version+'-sources.json'),'utf8'))
  const folder = process.env.PAPERLENS_E2E_RUN || 'v'+version+'-'+Date.now()
  if (!/^[\w-]+$/.test(folder)) throw new Error('Invalid run label')
  const root = resolve('../.local/agent-browser',folder)
  const digest = (data:Buffer) => createHash('sha256').update(data).digest('hex')
  const save = (name:string,data:unknown) => writeFile(join(root,name+'.json'),JSON.stringify(data,null,2)+'\n',{flag:'wx'})
  const capture = (page:Page,name:string) => page.screenshot({path:join(root,name+'.png'),animations:'disabled'})

  async function file(id:string) {
    const path=resolve('../.local/quality'+version,id+'.pdf')
    expect(digest(await readFile(path))).toBe(sources.find(s=>s.id===id)!.sha256)
    return path
  }

  async function inspectPdf(page:Page,e:Evidence,source:Source,name:string) {
    await page.locator('.inspector .card.selected').getByRole('button',{name:'定位原文',exact:true}).click()
    await verifyHighlight(page,e,source,name+'-pdf-'+source.id)
  }

  // Exercise the original row/column reader only for unambiguous values in
  // the generated text. The review separately checks semantic attribution.
  async function inspectNumbers(page:Page,e:Evidence,source:Source,name:string,statement:string) {
    if(e.kind!=='table' || !e.cells?.length) return
    const values=new Set(statement.match(/\b\d+(?:\.\d+)?\b/g))
    const rows=e.cells.slice(1).flatMap((row,r)=>row.flatMap((value,c)=>{
      const target=cellTarget(e,r+1,c)
      return target && c>0 && values.has(value.trim()) ? [{value,target,r,c}] : []
    }))
    for(const {value,target,r,c} of rows) {
      if(rows.filter(row=>row.value===value).length!==1) continue
      const tr=page.locator('.inspector .card.selected .table-preview tbody tr').nth(r)
      const button=tr.locator('td').nth(c-1).locator('button')
      await expect(button).toHaveText(value)
      await button.click()
      await verifyHighlight(page,target,source,name+'-cell-'+source.id+'-'+r+'-'+c)
    }
  }

  async function verifyHighlight(page:Page,e:PdfTarget,source:Source,name:string) {
    const mark=page.getByTestId('highlight')
    await expect(mark).toBeVisible({timeout:120_000})
    await expect(page.locator('.pdf-tools span')).toHaveText(e.page+' / '+source.pages)
    const box=await mark.evaluate(el=>{
      const parent=el.parentElement!.getBoundingClientRect(),r=el.getBoundingClientRect()
      return [(r.x-parent.x)/parent.width,(r.y-parent.y)/parent.height,
        (r.right-parent.x)/parent.width,(r.bottom-parent.y)/parent.height]
    })
    expect(e.bbox).toHaveLength(4)
    e.bbox.forEach((v,i)=>expect(box[i]).toBeCloseTo(v,3))
    if(e.contextBoxes?.length) await expect(page.locator('.context-box')).toHaveCount(e.contextBoxes.length)
    await capture(page,name)
    await page.getByRole('button',{name:'关闭原文'}).click()
    await expect(page.getByRole('dialog',{name:'PDF 原文'})).toHaveCount(0)
  }

  async function identify(page:Page,p:Project,ids:string[]) {
    const files=new Map<string,Source>()
    for (const paper of p.papers) {
      const pdf=await page.request.get('/api/research/projects/'+p.id+'/papers/'+paper.id+'/pdf',{timeout:120_000})
      expect(pdf.ok()).toBe(true)
      const hash=digest(await pdf.body())
      const source=sources.find(s=>s.sha256===hash)!
      expect(source,hash).toBeDefined()
      expect(paper.digest).toBe(hash)
      files.set(paper.id,source)
    }
    expect([...files.values()].map(f=>f.id).sort()).toEqual([...ids].sort())
    return files
  }
  return {root, save, capture, file, inspectPdf, inspectNumbers, verifyHighlight, identify, sources, digest}
}
