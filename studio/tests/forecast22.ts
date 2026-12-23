import type { Insight, Project } from '../src/api'

type Manifest = { id:string; sha256:string }[]
type VisibleFact = Insight & { passages?:string[] }

// A number elsewhere in the paragraph may be a prediction horizon or a baseline.
// Check the local field/value relation in the displayed text and selected quote.
export function inputLengths(text:string) {
  const phrase = /\b(?:input(?: sequence| window)? length|input window|look[ -]?back(?: window)?(?: length)?)\b(?:\s+(?:L|of|to|is|was|at|set|as|equals?)){0,4}\s*[=:]?\s*(\d+)\b(?!\.\d)/gi
  const preceding = /\b(\d+)(?:[- ](?:step|point|sample)s?)?\s+(?:input|look[ -]?back)\s+(?:window|length)\b/gi
  const clean = text.normalize('NFKC').replace(/[‐‑–−]/g,'-').replace(/\s+/g,' ')
  return [phrase,preceding].flatMap(pattern=>[...clean.matchAll(pattern)].map(m=>Number(m[1])))
}

export function checkWindows(p:Project,sources:Manifest) {
  return [
    {source:'lin24n',method:'SparseTSF',length:720,other:/\bSAMformer\b/i},
    {source:'ilbert24a',method:'SAMformer',length:512,other:/\bSparseTSF\b/i},
  ].map(({source,method,length,other})=>{
    const digest=sources.find(s=>s.id===source)!.sha256
    const paper=p.papers.find(d=>d.digest===digest)
    const evidence=(p.insights || []).flatMap((fact:VisibleFact)=>{
      if (!paper || fact.status!=='supported' || !['model','extract'].includes(fact.origin)) return []
      if (fact.evidence_ids.length!==1 || fact.dependencies?.length!==1 || fact.dependencies[0]!==paper.id) return []
      const e=p.evidence.find(e=>e.id===fact.evidence_ids[0] && e.paper_id===paper.id)
      const quote=fact.passages?.[0]
      if (!e?.page || !quote || !e.text.includes(quote)) return []
      if (other.test(fact.text) || ![fact.text,quote].every(t=>inputLengths(t).includes(length))) return []
      if (method==='SparseTSF') {
        // The comparison with FITS and the ablation grid alone do not establish a default.
        if (!/\bSparseTSF\b/i.test(quote) || ![fact.text,quote].every(t=>/\bdefaults?\b/i.test(t))) return []
      } else if (!/\b(?:all time series|all our experiments|we use|by default|SAMformer)\b/i.test(quote)) {
        return []
      }
      return [{fact:fact.id,evidence:e.id,page:e.page}]
    })
    return {source,method,length,evidence}
  })
}
