import { expect, test } from '@playwright/test'
import { readFile } from 'node:fs/promises'
import { resolve } from 'node:path'
import { canReread, type Insight, type Project } from '../src/api'

// Exercise the guard against a saved, pre-reread response. No live API calls.
test('single-claim eligibility requires original evidence, conflicting votes and remaining budget',async()=>{
  const label=process.env.PAPERLENS_E2E_AUDIT25
  test.skip(!label,'Requires an original 2.5 acceptance folder')
  if(!label || !/^[\w-]+$/.test(label)) throw new Error('Invalid input label')
  const p:Project=JSON.parse(await readFile(resolve('../.local/agent-browser',label,'removed.json'),'utf8'))
  const eligible=p.insights!.filter(i=>canReread(p,i))
  expect(eligible.length).toBeGreaterThan(0)
  const i=eligible[0]
  expect(canReread(p,{...i,nli:0.8,contradiction:0.099})).toBe(true)
  for(const changes of [
    {origin:'extract'}, {edited:true}, {editor:true}, {editor:undefined}, {status:'conflict'},
    {nli:0.799}, {nli:null}, {contradiction:null}, {contradiction:0.10}, {locator:false},
    {evidence_ids:[]}, {evidence_ids:[...i.evidence_ids,...i.evidence_ids]}, {dependencies:[]}, {passages:[]},
  ] satisfies Partial<Insight>[]) expect(canReread(p,{...i,...changes})).toBe(false)
  expect(canReread({...p,status:'running'},i)).toBe(false)
  expect(canReread({...p,settings:{...p.settings,composer:'2.4'}},i)).toBe(false)
  expect(canReread({...p,strong:{...p.strong!,status:'fallback'}},i)).toBe(false)
  expect(canReread({...p,strong:{...p.strong!,rereads:2}},i)).toBe(true)
  expect(canReread({...p,strong:{...p.strong!,rereads:3}},i)).toBe(false)
  expect(canReread({...p,papers:[]},i)).toBe(false)
  expect(canReread({...p,evidence:[]},i)).toBe(false)
})
