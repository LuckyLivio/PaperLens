export const states = {
  idle: '待运行', queued: '排队中', running: '研究中', pausing: '正在暂停',
  paused: '已暂停', cancelled: '已取消', failed: '运行失败', completed: '已完成',
}
export const verdicts = {
  supported: '有证据支持', conflict: '存在冲突', insufficient: '证据不足', unchecked: '未核验',
}
export const origins = { model: '模型归纳', extract: '原文摘录', calculation: '表格复算', gap: '证据缺口' }
export const access = { metadata: '仅元数据', abstract: '仅摘要', fulltext: '全文' }
export const sourceNames = { arxiv: 'arXiv', crossref: 'Crossref', pubmed: 'PubMed' }
export const dimensions = {
  method: '方法', dataset: '数据集', result: '结果', limitation: '局限', conclusion: '结论',
}
export const nodeName = (name: string) => ({
  planner: '规划研究', retrieval: '文献检索', evidence_agent: '证据排序',
  analysis_agent: '跨文献分析', writing: '报告编写', verification: '逐条核验',
  synthesis: '综合写作', insights: '综合结论', synthesis_verification: '核查综合结论',
  supervisor: '评估证据缺口', visualization: '汇总图表', pause: '暂停',
  recovery: '恢复检查点', checkpoint: '检查点',
} as Record<string,string>)[name] || name
export type Status = keyof typeof states
export type Control = 'pause' | 'cancel' | 'retry' | 'resume'
export type Enhancement = { available:boolean; model:string; info:string; default:boolean; composer?:string }
export const accuracyProfiles = {
  'accuracy-30a': '历史 · 30A',
  'accuracy-31d': '表格计算 · 31D',
  'accuracy-40a': '多要点覆盖 · 40A',
  'accuracy-40b': '父段恢复与复算 · 40B',
  'accuracy-40c': '跨篇取证与复算 · 40C',
  'accuracy-40d': '默认 · 跨篇取证与原句复核 · 40D',
  'accuracy-40g': '前提核对与原文引证 · 40G',
  'accuracy-40i': '分表定位与多级表头读数 · 40I',
}
type AccuracyProfile = keyof typeof accuracyProfiles | 'accuracy-26a' | 'accuracy-31a' | 'accuracy-31b' |
  'accuracy-31c' | 'accuracy-40p' | 'accuracy-40r' | 'accuracy-40e' | 'accuracy-40f' | 'accuracy-40h' | 'accuracy-40j' | 'accuracy-40k' | 'accuracy-40l' | 'accuracy-40m' | 'accuracy-40n' | 'accuracy-40o'
export type StageUsage = {
  name:string; input:number; output:number; final_tokens:number; reasoning_tokens?:number
  seconds:number; finish:string
}
export type AspectLink = { aspect:string; claim_ids:string[]; state:'linked'|'open' }
export type EnhancementResult = {
  model:string; seconds:number; status:'ready'|'fallback'; info:string
  stages?:StageUsage[]; aspects?:string[]; coverage?:AspectLink[]
  rereads?:number; reread_tokens?:number
}
export type Settings = {
  online: boolean
  adaptive: boolean
  model: boolean
  generative: boolean
  quality: boolean
  matrix: boolean
  strong: boolean
  accuracy_profile?: AccuracyProfile
  review: boolean
  ranker: 'paperrank' | 'v2b' | 'bm25'
  sources: (keyof typeof sourceNames)[]
}
export type Run = Settings & { topic: string; section?: string; full?: boolean }
export type Summary = {
  id: string; title: string; topic: string; status: Status; updated_at: string; paper_count: number
}
export type Paper = {
  id: string; title: string; year: string; source: string; url: string; access: keyof typeof access
  doi?: string; license?: string; authors?: string[]; external_id?: string
  digest?:string; parser?:{name:string; version:string; pages:number}
  abstract: string; has_pdf: boolean; version: number
}
export type LibraryItem = Paper & { project_id: string; project_title: string }
export type ReaderItem = { id:string; name:string; pages:number; parser:string }
export type Evidence = {
  id: string; paper_id: string; text: string; page: number; bbox: number[]; score: number
  kind: 'text' | 'table' | 'abstract'; version: number
  parser?:string; reader_block?:string
  table_number?: string; cells?: string[][]; cell_bboxes?: number[][][]; header_bboxes?: number[][][]
  caption?: string; caption_bbox?: number[]
  context_refs?: { table_number:string; page:number; bbox:number[]; text:string }[]
}
export type PdfTarget = Evidence & { contextBoxes?: number[][] }
export function cellTarget(e: Evidence, row: number, col: number): PdfTarget | undefined {
  const bbox = e.cell_bboxes?.[row]?.[col]
  if (!bbox || bbox.length!==4) return
  const headers = e.header_bboxes?.[col] ?? []
  const label = e.cell_bboxes?.[row]?.[0]
  return { ...e, bbox, contextBoxes:[...headers, ...(label && col>0 ? [label] : [])] }
}
export type Claim = {
  id: string; text: string; evidence_ids: string[]; status: keyof typeof verdicts; reason: string; version: number
  facet?: string
}
export type Insight = {
  id: string; version: number; title: string; text: string; evidence_ids: string[]
  status: Exclude<keyof typeof verdicts, 'unchecked'>; reason: string
  origin: keyof typeof origins; locator: boolean; scope: string; changed: boolean
  nli?: number | null; dependencies?: string[]; missing?: string; edited?: boolean
  kind?: string; verification_status?: 'SUPPORTED'|'PARTIALLY_SUPPORTED'|'INSUFFICIENT'|'CONTRADICTED'
  repaired_from?: string
  bindings?: { paper_id:string; evidence_id:string; page:number; supporting_quote:string }[]
  editor?: boolean | null; contradiction?: number | null
  second_opinion?: {
    run_id:string; seconds:number; tokens:number; vote:boolean; valid:boolean
    previous:{ reason:string; version:number }
  }
  passages?: string[]
  coordinate?: {
    eid: string; scope: string; names: string[]; values: number[]; raw: string[]; rows: number[]; column: number
  }
}
export const insightVerdict = (item: Insight) => {
  if (item.verification_status==='PARTIALLY_SUPPORTED') return '部分支持'
  if (item.status!=='supported') return verdicts[item.status]
  if (item.origin==='extract') return '引文已核对'
  if (item.origin==='model') return '自动核验通过'
  if (item.origin==='calculation') return '原表复算通过'
  return verdicts[item.status]
}
const claims:Record<string,string> = { reported:'文献报告', joint:'共同发现', difference:'研究差异',
  inference:'据原文推断', incomparable:'不可直接比较', correction:'前提核对', measurement:'原表数值' }
export const insightOrigin = (item: Insight) => item.edited ? '人工修订' : claims[item.kind ?? ''] ?? origins[item.origin]
export const editableInsight = (item:Insight) => item.origin==='model' && item.scope!=='同表对照'
export type DataPoint = {
  label: string; value: number; evidence_id: string; evidence_ids?: string[]; row?: number; col?: number
}
export type Chart = {
  id: string; title: string; unit: string; version: number
  values: DataPoint[]
}
export type MatrixCell = {
  paper_id:string; dimension:string
  status:'supported' | 'extract' | 'insufficient' | 'conflict'
  claim_ids:string[]; evidence_ids:string[]; reason:string
}
export type Matrix = {
  id:string; version:number; assessment:string; papers:string[]
  leads?: string[]; lead_dimension?: string
  dimensions:{ id:string; label:string; query:string }[]
  cells:MatrixCell[]
}
export type Project = Summary & {
  error: string; plan: string[]; run_id: string; settings: Settings & {composer?:string}
  papers: Paper[]; evidence: Evidence[]; claims: Claim[]; charts: Chart[]
  insights?: Insight[]; gaps?: string[]; matrix?: Matrix | null
  strong?: EnhancementResult | null
  sections: { id: string; title: string; claim_ids: string[]; version: number }[]
  comparison: ({ paper_id: string } & Record<keyof typeof dimensions, string>)[]
  trace: { node: string; run_id: string; detail: string; ms: number; tokens: number; cost: number | null; at: string }[]
  history: { run_id: string; topic: string; status: Status; at: string }[]
  budget: { calls: number; max_calls: number; tokens: number; max_tokens: number; retries: number }
  warnings: string[]; synthesis?: string; active_node?: string; provider?: string; attempted?: string[]
}

export function syncComposer(settings:Settings, composer?:string): Settings {
  if (settings.strong && composer==='2.6') settings.accuracy_profile ??= 'accuracy-40d'
  else {
    delete settings.accuracy_profile
    if (settings.ranker==='v2b') settings.ranker='paperrank'
  }
  return settings
}
export function defaults(enhancement?:Enhancement): Settings {
  const strong = enhancement?.available===true && enhancement.default===true
  return syncComposer({ online: false, adaptive: false, model:false, generative:true, quality:true, matrix:true,
    strong, review:false, ranker:'paperrank', sources:['arxiv','crossref','pubmed'] }, enhancement?.composer)
}
export const orderedSynthesis = (p:Project) => p.strong?.status==='ready' && !!p.insights?.length
export function canReread(p:Project,i:Insight) {
  if (p.status!=='completed' || !['2.5','2.6'].includes(p.settings?.composer ?? '') || p.strong?.status!=='ready' ||
      (p.strong.rereads ?? 0)>=3 || i.second_opinion || i.origin!=='model' || i.edited ||
      i.editor!==false || i.status!=='insufficient' || !i.locator ||
      !((i.nli ?? 0)>=0.8 && (i.contradiction ?? 1)<0.10) ||
      i.dependencies?.length!==1 || i.evidence_ids.length!==1 || !i.passages?.[0]) return false
  const source=p.evidence.find(e=>e.id===i.evidence_ids[0])
  return !!source && source.paper_id===i.dependencies[0] && source.text.includes(i.passages[0])
    && p.papers.some(paper=>paper.id===source.paper_id)
}
export function settingsFor(p: { settings?: Partial<Project['settings']> }, enhancement?:Enhancement): Settings {
  const { online, adaptive, model, ranker, sources } = { ...defaults(), ...p.settings }
  // Older projects retain their original run mode until explicitly upgraded.
  const generative = p.settings?.generative === true
  const quality = generative && p.settings?.quality === true
  const matrix = quality && p.settings?.matrix === true
  return syncComposer({ online, adaptive, model, ranker, sources:[...sources], generative, quality, matrix,
    strong:matrix && p.settings?.strong===true, accuracy_profile:p.settings?.accuracy_profile ?? 'accuracy-30a',
    review:generative && !quality && p.settings?.review===true }, enhancement ? enhancement.composer : p.settings?.composer)
}
export const inFlight = (s: Status) => ['queued', 'running', 'pausing'].includes(s)
export const isLocked = (s: Status) => inFlight(s) || s === 'paused'
export const dateTime = (iso: string) => iso && new Date(iso).toLocaleString('zh-CN', { hour12: false })
export const sourceLink = (url: string) => /^https?:\/\//i.test(url) ? url : undefined
export const message = (error: unknown) =>
  error instanceof TypeError && /Failed to fetch|Load failed|NetworkError/i.test(error.message)
    ? '连接本地服务失败，请检查网络和服务后重试。'
    : error instanceof Error ? error.message : '请求失败，请检查本地服务。'

const path = (id: string) => '/api/research/projects/' + encodeURIComponent(id)
const paper = (id: string, pid: string) => path(id) + '/papers/' + encodeURIComponent(pid)
const post = (data?: unknown): RequestInit => data
  ? { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(data) }
  : { method: 'POST' }

async function request(url: string, options: RequestInit = {}) {
  const response = await fetch(url, { cache: 'no-store', ...options })
  if (!response.ok) {
    if (options.body instanceof FormData && response.status === 422) {
      throw new Error('PDF 导入失败。请选择带文字层的未加密 PDF，最多 150 页、48 MiB。扫描件可在单篇阅读使用 MinerU。')
    }
    const detail = (await response.json().catch(() => ({}))).detail
    const description = Array.isArray(detail) ? detail.map(d => d.msg).join(' / ') : detail
    throw new Error(typeof description === 'string' ? description : '本地服务返回 HTTP ' + response.status)
  }
  return response
}
async function json<T>(url: string, options?: RequestInit): Promise<T> {
  return (await request(url, options)).json()
}
export const api = {
  enhancement: () => json<Enhancement>('/api/research/strong', { signal:AbortSignal.timeout(5000) }),
  list: () => json<Summary[]>('/api/research/projects'),
  library: () => json<LibraryItem[]>('/api/research/library'),
  reader: () => json<ReaderItem[]>('/api/research/reader'),
  addReader: (id:string, digest:string) =>
    json<Project>(path(id) + '/reader/' + encodeURIComponent(digest),post({})),
  project: (id: string) => json<Project>(path(id)),
  revision: (id: string, rid: string) => json<Project>(path(id) + '/revisions/' + encodeURIComponent(rid)),
  archivedPdf: (id: string, rid: string, pid: string, page: number) =>
    path(id) + '/revisions/' + encodeURIComponent(rid) + '/papers/' + encodeURIComponent(pid) + '/pdf#page=' + page,
  create: (topic: string, title?: string) => json<Project>('/api/research/projects', post({ topic, title })),
  upload: (id: string, file: File, replace?: string) => {
    const data = new FormData()
    data.set('file', file)
    return replace ? json<Project>(paper(id,replace), { method:'PUT', body:data }) :
      json<Project>(path(id) + '/papers', { method: 'POST', body: data })
  },
  remove: (id: string, pid: string) => json<Project>(paper(id, pid), { method: 'DELETE' }),
  pdf: (id: string, pid: string) => paper(id, pid) + '/pdf',
  run: (id: string, args: Run) => json<Project>(path(id) + '/run', post(args)),
  control: (id: string, action: Control) => json<Project>(path(id) + '/' + action, post()),
  edit: (id: string, cid: string, text: string) => json<Project>(path(id) + '/claims/' +
    encodeURIComponent(cid), { ...post({ text }), method: 'PATCH' }),
  editInsight: (id:string, cid:string, text:string) => json<Project>(path(id) + '/insights/' +
    encodeURIComponent(cid), { ...post({text}), method:'PATCH' }),
  reread: (id:string,cid:string) => json<Project>(path(id) + '/insights/' + encodeURIComponent(cid) + '/reread',post()),
  events: (id: string) => new EventSource(path(id) + '/events'),
  async download(id: string, format: string) {
    const response = await request(path(id) + '/export/' + format)
    const anchor = document.createElement('a')
    anchor.href = URL.createObjectURL(await response.blob())
    anchor.download = 'PaperLens-' + id.slice(0, 8) + '.' + format
    document.body.append(anchor)
    anchor.click()
    anchor.remove()
    setTimeout(() => URL.revokeObjectURL(anchor.href), 30000)
  },
}
