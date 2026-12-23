// Download only the two public ACL documents pinned in the browser acceptance manifest.
import { mkdir, readFile, writeFile } from 'node:fs/promises'
import { createHash } from 'node:crypto'
import { join, resolve } from 'node:path'
import { setTimeout } from 'node:timers/promises'

const items = JSON.parse(await readFile(new URL('./synthesis-sources.json',import.meta.url),'utf8'))
const root = resolve('../.local/agent-demos')
await mkdir(root,{recursive:true})
for (const item of items.filter(row => ['BLEURT','COMET'].includes(row.name))) {
  const url = new URL(item.origin)
  if (url.origin!=='https://aclanthology.org' || !/^\/2020\.[a-z-]+\.\d+\.pdf$/.test(url.pathname)) {
    throw new Error('Malformed ACL identifier')
  }
  const target = join(root,item.name+'.pdf')
  let existing = true
  const bytes = await readFile(target).catch(async error => {
    if (error.code!=='ENOENT') throw error
    existing = false
    const res = await fetch(url,{redirect:'error',signal:AbortSignal.timeout(30000)})
    if (!res.ok) throw new Error('ACL returned HTTP '+res.status)
    return Buffer.from(await res.arrayBuffer())
  })
  if (createHash('sha256').update(bytes).digest('hex')!==item.sha256) throw new Error('File differs from the pinned source: '+item.name)
  if (!existing) {
    await writeFile(target,bytes,{flag:'wx'})
    await setTimeout(1200)
  }
  console.log(item.name,item.sha256)
}
