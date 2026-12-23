// Run after Playwright. Output only run metadata, checksums and measured counts.
import { createHash } from 'node:crypto'
import { readFile, writeFile } from 'node:fs/promises'
import { resolve, join } from 'node:path'

const name = process.env.PAPERLENS_E2E_RUN
if (!name || !/^[\w-]+$/.test(name)) throw new Error('Set PAPERLENS_E2E_RUN to the completed run label.')
const root = resolve('../.local/agent-browser',name)
const read = file => readFile(join(root,file))
const hash = data => createHash('sha256').update(data).digest('hex')
const files = ['retrieval','incremental','pretraining','negation','local-revision','resumed',
  'cancelled','source-added','source-replaced']
if (process.env.PAPERLENS_LIVE === '1') files.push('public-search')
const summary = { folder:'.local/agent-browser/'+name, snapshots:{}, downloads:{} }
const snapshots = {}
for (const key of files) {
  const bytes = await read(key+'.json')
  const p = snapshots[key] = JSON.parse(bytes)
  const steps = p.trace.filter(t => t.run_id===p.run_id)
  summary.snapshots[key] = {
    sha256:hash(bytes), project:p.id, run:p.run_id, at:p.updated_at, status:p.status,
    provider:p.provider, ranker:p.settings.ranker,
    nodes:steps.map(t => t.node), tokens:p.budget.tokens, calls:p.budget.calls,
    decisions:steps.filter(t => ['planner','retrieval','evidence_agent'].includes(t.node)).map(t => t.detail),
    papers:p.papers.map(d => d.access), section_versions:p.sections.map(s => s.version),
    evidence:p.evidence.length, claims:p.claims.map(c => c.status), charts:p.charts.length,
  }
}
for (const ext of ['csv','md','pdf','docx']) {
  const file = await read('report.'+ext)
  summary.downloads[ext] = { bytes:file.length, sha256:hash(file) }
}
summary.reused_sections = snapshots.retrieval.sections.filter(s =>
  snapshots.incremental.sections.some(after => s.id===after.id && s.version===after.version &&
    JSON.stringify(after.claim_ids)===JSON.stringify(s.claim_ids))).length
summary.dpr_table = snapshots.retrieval.charts.filter(c => /p\.12 · Top-/i.test(c.title))
summary.browser_inputs_sha256 = hash((await readFile(resolve('tests/sources.json'),'utf8')).replaceAll('\r\n','\n'))
await writeFile(join(root,'summary.json'),JSON.stringify(summary,null,2)+'\n')
console.log('Saved to',join(root,'summary.json'))
