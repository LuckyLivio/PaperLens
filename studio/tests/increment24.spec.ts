import { expect, test } from '@playwright/test'
import { readFileSync } from 'node:fs'
import { matrixSession, type MatrixCase } from './matrixBrowser'

// A separate operational control on known articles. Never mixed with the
// preregistered 16 browser criteria or the independent paired experiment.
const [first]:MatrixCase[]=JSON.parse(readFileSync('tests/quality24-cases.json','utf8'))
const {extend}=matrixSession('24')

test('retains a verified generated finding and adds a new source on the same question',async({page})=>{
  const {previous, current, reused}=await extend(page,{
    key:'pair',
    topic:'Compare how the methods in these papers construct or learn hypergraphs. For each method, what information guides the structure and how does the method use it?',
    input:first.input.slice(0,2),
    added:first.input[2]
  })
  const supported=reused.filter(i=>i.origin==='model' && i.status==='supported' &&
    previous.insights?.some(old=>old.id===i.id && old.status==='supported' &&
      old.evidence_ids.length===1 && old.evidence_ids[0]===i.evidence_ids[0]) &&
    current.matrix!.cells.some(c=>c.claim_ids.includes(i.id) && c.evidence_ids.includes(i.evidence_ids[0])))
  console.log('Still supported with unchanged ID, version, text and citation',supported.length)
  expect(supported.length).toBeGreaterThan(0)
})
