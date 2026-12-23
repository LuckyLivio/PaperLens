<script setup lang="ts">
import { computed, nextTick, ref, watch } from 'vue'
import { CircleHelp, Combine, LocateFixed, Pencil } from '@lucide/vue'
import { api, canReread, cellTarget, editableInsight, insightOrigin, insightVerdict, orderedSynthesis, origins, sourceLink, type Insight, type Paper, type PdfTarget, type Project } from './api'
import WriterStages from './WriterStages.vue'

const props = defineProps<{
  project: Project; focus?: string; archived?: boolean; locked?:boolean
  revise?:(id:string,text:string)=>Promise<boolean|undefined>
  reread?:(id:string)=>Promise<boolean|undefined>
}>()
defineEmits<{ select: [string, string?]; pdf: [Paper,PdfTarget] }>()
const editing = ref('')
const draft = ref('')
watch(() => props.project.run_id,() => { editing.value = ''; draft.value = '' })
const editable = (i:Insight) => !props.archived && !!props.revise && props.project.status==='completed' && editableInsight(i)
async function submit(item:Insight) {
  const text = draft.value.trim()
  if (!editable(item) || props.locked || !text || text===item.text || text.length>650) return
  if (await props.revise!(item.id,text)) editing.value = ''
}
const papers = computed(() => new Map(props.project.papers.map(p => [p.id,p])))
const evidence = computed(() => new Map(props.project.evidence.map((e,i) => [
  e.id, { ...e, number:i+1, paper:papers.value.get(e.paper_id) },
])))
const unresolved = computed(() => {
  const listed=new Set(props.project.insights?.filter(i=>i.origin==='gap').map(i=>i.text.trim()))
  return [...new Set((props.project.gaps ?? []).filter(q=>q && !listed.has(q.trim())))]
})
function cells(item: Insight) {
  const location = item.coordinate
  if (props.archived || !location || !item.evidence_ids.includes(location.eid)) return []
  const source = evidence.value.get(location.eid)
  const paper = source?.paper
  if (!source || !paper?.has_pdf || !location.rows?.length) return []
  return location.rows.flatMap((row,i) => {
    const target = cellTarget(source,row,location.column)
    const text = source.cells?.[row]?.[location.column]
    if (!target || !text || text.trim()!==location.raw?.[i]) return []
    return [{ paper, target, name:location.names[i], text, row }]
  })
}
const items = computed(() => (props.project.insights ?? []).map(item => {
  const references=[...new Set(item.evidence_ids)].map(id => ({ id, card:evidence.value.get(id) }))
  // The writing node gives each source a fresh letter in first-citation order per insight.
  const lettered = item.origin==='model' && item.scope!=='同表对照' &&
    /\bPaper\s+[A-Z]\b/.test(item.text) && references.every(r=>r.card?.paper)
  const aliases = lettered ? [...new Set(references.map(r=>r.card!.paper!))].map((paper,index)=>({
    paper, label:'Paper '+String.fromCharCode(65+index),
    citations:references.filter(ref=>ref.card?.paper_id===paper.id),
  })) : []
  const showScope = item.scope && item.scope!==aliases.map(a=>a.paper.title).join(' / ')
  const source = references[0]?.card?.paper
  const order = props.project.matrix?.papers ?? props.project.papers.map(p=>p.id)
  const number = source ? order.indexOf(source.id)+1 : 0
  const short = source?.title.replace(/\.pdf$/i,'').split(/[:：]/)[0]?.trim() || source?.title
  return {
    ...item, cells:cells(item), references, aliases, showScope, source, number, short,
    documents:[...new Set(item.dependencies ?? [])].map(id => ({ id, paper:papers.value.get(id) })),
  }
}))
const groups = computed(() => {
  const rows=items.value
  if (orderedSynthesis(props.project)) {
    // The export synopsis repeats these statements. Keep writer order and
    // the original citation buttons, including after a manual correction.
    const main=rows.filter(i=>i.status==='supported' && i.origin!=='gap' && i.number
      && (props.project.settings?.composer==='2.6'
        ? i.bindings?.length===i.references.length && i.references.every(({id,card},n)=>
            !!card?.paper && i.bindings?.[n]?.evidence_id===id && i.bindings[n]?.paper_id===card.paper_id)
        : i.references.every(r=>r.card?.paper_id===i.source?.id)))
    return [
      { kind:'ordered', heading:'', rows:main },
      { kind:'additional', heading:'待核验、冲突与缺口', rows:rows.filter(i=>!main.includes(i)) },
    ].filter(g=>g.rows.length)
  }
  const fallback=[{ kind:'all', heading:'', rows }]
  const matrix=props.project.matrix
  if (!matrix?.leads?.length) return fallback
  const dimension=matrix.dimensions?.find(d=>d.id===matrix.lead_dimension)
  if (!dimension) return fallback
  // A removed source or an unsupported edit must never appear as a checked comparison.
  const leadIds=new Set(matrix.leads)
  const main=rows.filter(item=>leadIds.has(item.id) && item.status==='supported' && item.number
    && item.references.every(r=>r.card?.paper_id===item.source?.id)
    && matrix.cells.some(c=>c.paper_id===item.source?.id && c.dimension===dimension.id && c.claim_ids.includes(item.id))
  ).sort((a,b)=>a.number-b.number)
  if (new Set(main.map(i=>i.number)).size<2) return fallback
  const selected=new Set(main.map(i=>i.id))
  const extra=rows.filter(i=>!selected.has(i.id))
  return [
    { kind:'lead', heading:dimension.label+' · 逐篇对照', rows:main },
    { kind:'additional', heading:'补充依据与缺口', rows:extra },
  ].filter(g=>g.rows.length)
})
const report = ref<HTMLElement>()
const coverage = computed(() => {
  const links=props.project.strong?.coverage
  if (!links?.length) return []
  // Do not present a link from a previous revision as fresh support after an edit.
  const current = groups.value.flatMap(g=>g.rows).filter(item=>
    item.status==='supported' && item.origin!=='gap' && !item.edited &&
    item.references.length && item.references.every(r=>r.card?.paper))
  return links.map(link => ({
    aspect:link.aspect,
    matches:link.state==='linked' ? current.filter(i=>link.claim_ids.includes(i.id)) : [],
  }))
})
const openCount = computed(() => coverage.value.filter(c=>!c.matches.length).length)
function jump(id:string) {
  const rows = report.value?.querySelectorAll<HTMLElement>('[data-insight-id]') ?? []
  const target = Array.from(rows).find(row=>row.dataset.insightId===id)
  target?.focus({preventScroll:true})
  target?.scrollIntoView({block:'center'})
}
const available = (item:Insight) => !props.archived && !!props.reread && canReread(props.project,item)
async function checkAgain(item:Insight) {
  if (props.locked || editing.value || !available(item)) return
  if (await props.reread!(item.id)) {
    await nextTick()
    jump(item.id)
  }
}
const summary = computed(() => [...Object.values(origins),'人工修订'].flatMap(label => {
  const group = items.value.filter(i => (i.edited ? '人工修订' : origins[i.origin])===label)
  if (!group.length) return []
  if (label===origins.gap || label===origins.extract) return [label+' '+group.length+' 条']
  return [label+'通过 '+group.filter(i=>i.status==='supported').length+'/'+group.length]
}).join(' · '))
function locatorText(item: Insight) {
  const refs = item.evidence_ids.map(id => evidence.value.get(id))
  if (!refs.length) return '无出处'
  if (refs.every(e => e?.kind==='abstract')) return '仅摘要'
  if (refs.some(e => !e)) return '引用不完整'
  if (!item.locator) return '未完整定位'
  if (refs.some(e => e?.kind==='abstract')) return '含摘要引文'
  return '原文可定位'
}
</script>

<template>
  <div v-if="project.strong?.status" class="enhancement-result" :class="project.strong.status">
    <span class="tag" :class="project.strong.status==='ready' ? 'supported' : 'insufficient'">
      {{ project.strong.status==='ready' ? '本地增强' : '增强已回退' }}
    </span>
    <span>{{ project.strong.model }}</span>
    <span v-if="Number.isFinite(project.strong.seconds)">{{ project.strong.seconds.toFixed(1) }} 秒</span>
    <small v-if="project.strong.info">{{ project.strong.info }}</small>
    <WriterStages :stages="project.strong.stages"/>
    <small v-if="project.strong.rereads">单句复核另计 · 已用 {{ project.strong.rereads }}/3 次 · {{ project.strong.reread_tokens }} tokens</small>
    <details class="aspect-links" v-if="coverage.length">
      <summary>问题核对 · {{ coverage.length }} 项<span v-if="openCount">{{ openCount }} 项未关联</span></summary>
      <small>按关键词关联自动核验通过的结论。请逐项核对是否答全。人工修订后需自行复核。</small>
      <ol>
        <li v-for="({aspect,matches},i) in coverage" :key="i">
          {{ aspect }}
          <span v-if="!matches.length">未关联</span>
          <button v-for="(item,k) in matches" :key="item.id" class="text"
            :title="item.text" @click="jump(item.id)">
            结论 {{ k+1 }}{{ item.number ? ' · P'+item.number : '' }}
          </button>
        </li>
      </ol>
    </details>
  </div>
  <section v-if="items.length || unresolved.length" ref="report" class="insights" aria-label="综合研究结论">
    <div v-if="items.length" class="head">
      <h2><Combine/>综合结论</h2>
      <small title="自动核验仍可能有误，请结合原文复核。">{{ summary }}</small>
    </div>
    <small v-if="items.some(item=>item.origin==='model')">自动核验可能漏掉归因和条件错误。请逐篇核对研究对象、实验条件和结论。</small>
    <div v-for="group in groups" :key="group.kind" :class="group.kind">
      <h3 v-if="group.heading">{{ group.heading }}</h3>
      <div v-for="(item,k) in group.rows" :key="item.id" class="insight" tabindex="-1"
        :class="{ chosen: focus && item.evidence_ids.includes(focus) }" :data-insight-id="item.id">
        <div class="head">
          <template v-if="group.kind==='ordered' && item.documents.length>1">
            <strong>{{ insightOrigin(item) }}</strong>
            <template v-for="d in item.documents" :key="d.id">
              <button v-if="d.paper && !archived" class="text page-label" :title="d.paper.title"
                @click="$emit('select','',d.id)">P{{ project.papers.findIndex(p=>p.id===d.id)+1 }}</button>
              <span v-else class="page-label">P{{ project.papers.findIndex(p=>p.id===d.id)+1 }}</span>
            </template>
          </template>
          <template v-else-if="(group.kind==='lead' || group.kind==='ordered') && item.source">
            <strong class="paper-no">P{{ item.number }}</strong>
            <span v-if="archived" class="paper-label" :title="item.source.title">{{ item.short }}</span>
            <button v-else class="paper-label" :title="item.source.title"
              @click="$emit('select','',item.source.id)">{{ item.short }}</button>
            <template v-if="group.kind==='ordered'">
              <button v-if="!archived" class="text page-label" @click="$emit('select',item.references[0].id)">
                {{ item.references[0].card?.page ? 'p. '+item.references[0].card.page : '摘要' }}
              </button>
              <span v-else class="page-label">{{ item.references[0].card?.page ? 'p. '+item.references[0].card.page : '摘要' }}</span>
            </template>
          </template>
          <strong v-else>{{ item.title || '结论 ' + (k+1) }}</strong>
          <span class="tag" :class="item.status">{{ insightVerdict(item) }}</span>
        </div>
        <p :class="{ quote:item.origin==='extract' }">{{ item.text }}
          <template v-if="!archived && !item.aliases.length">
            <button class="cite" v-for="{id,card} in item.references" :key="id"
              :class="{ chosen: focus===id }" :disabled="!card"
              :title="card ? card.paper?.title + (card.page ? ' · p.'+card.page : ' · 摘要') : '引用已失效'"
              @click="$emit('select',id)">[{{ card?.number ?? '?' }}]</button>
          </template>
        </p>
        <template v-if="item.aliases.length">
          <small>字母按本条引用中的论文顺序排列</small>
          <div class="aliases">
            <div v-for="{paper,label,citations} in item.aliases" :key="paper.id">
              <strong>{{ label }}</strong>
              <span v-if="archived">{{ paper.title }}</span>
              <button v-else class="text source-name" :title="paper.title" @click="$emit('select','',paper.id)">{{ paper.title }}</button>
              <template v-if="!archived">
                <button class="cite" v-for="{id,card} in citations" :key="id" :class="{ chosen: focus===id }"
                  :title="paper.title + (card?.page ? ' · p.'+card.page : ' · 摘要')" @click="$emit('select',id)">[{{ card?.number }}]</button>
              </template>
            </div>
          </div>
        </template>
        <small v-if="item.showScope && !(['lead','ordered'].includes(group.kind) && item.source?.title.startsWith(item.scope))"
          class="boundary"><b>适用范围</b> {{ item.scope }}</small>
        <div v-if="item.cells.length" class="byline">
          <button v-for="cell in item.cells" :key="cell.row" class="text" title="定位单元格与表头" @click="$emit('pdf',cell.paper,cell.target)">
            <LocateFixed/>{{ cell.name }} · {{ cell.text }}
          </button>
        </div>
        <small v-if="item.missing" class="missing"><b>缺失条件</b> {{ item.missing }}</small>
        <div class="byline">
          <span :class="{ 'human-edit':item.edited }">{{ insightOrigin(item) }}</span>
          <span v-if="item.repaired_from">补证后复核</span>
          <span class="locator"><LocateFixed/>{{ locatorText(item) }}</span>
          <span v-if="typeof item.nli==='number' && Number.isFinite(item.nli)"
            title="模型对证据与结论之间蕴涵关系的评分，未校准为概率。">语义支持分 {{ item.nli.toFixed(3) }}</span>
          <span>v{{ item.version }}{{ item.changed ? item.version>1 ? ' · 本轮更新' : ' · 本轮新增' : '' }}</span>
          <button v-if="available(item)" type="button" class="text" :disabled="locked || !!editing"
            title="额外本地调用，最多 3 条，不修改历史快照" @click="checkAgain(item)">单句复核</button>
          <button v-if="editable(item) && editing!==item.id" class="text" :disabled="locked || !!editing"
            @click="draft=item.text; editing=item.id"><Pencil/>人工修订</button>
        </div>
        <small v-if="available(item)">单句复核将额外调用一次本地模型，本轮最多 3 条，不修改历史快照。</small>
        <div v-if="item.second_opinion" class="second-opinion" role="status">
          <b>单句复核 · {{ !item.second_opinion.valid ? '无有效投票' : item.second_opinion.vote ? '模型同意' : '模型未确认' }}</b>
          · {{ item.second_opinion.seconds.toFixed(2) }} 秒 · {{ item.second_opinion.tokens }} tokens
          <div>{{ item.reason }}</div>
          <small>原判 v{{ item.second_opinion.previous.version }} · {{ item.second_opinion.previous.reason }}</small>
        </div>
        <form v-if="editable(item) && editing===item.id" class="edit-insight" @submit.prevent="submit(item)">
          <textarea aria-label="修订综合结论" v-model="draft" rows="5" maxlength="650" :disabled="locked"/>
          <small>使用原引用重新核验陈述，保留运行时的历史版本。{{ draft.length }} / 650</small>
          <div class="row">
            <button class="primary" :disabled="locked || !draft.trim() || draft.trim()===item.text || draft.length>650">保存并核验</button>
            <button type="button" :disabled="locked" @click="editing=''">取消</button>
          </div>
        </form>
        <details class="rationale" :open="item.status!=='supported'">
          <summary>核验依据</summary>
          <small>{{ item.reason || '未提供核验说明' }}</small>
          <small v-if="item.nli!=null">语义支持分衡量文本之间的蕴涵关系，未校准为概率。</small>
          <div v-for="{id,paper} in (item.aliases.length ? [] : item.documents)" :key="id">
            <button v-if="paper && !archived" class="text" @click="$emit('select','',id)">{{ paper.title }}</button>
            <small v-else>{{ paper?.title || '缺少文献 · '+id }}</small>
          </div>
          <small>结论 ID · {{ item.id }}</small>
        </details>
        <template v-if="archived">
          <details class="archive-source" v-for="{id,card} in item.references" :key="id">
            <summary>[{{ card?.number ?? '?' }}] {{ card?.paper?.title || '引用已失效' }}</summary>
            <template v-if="card">
              <p>{{ card.text }}</p>
              <a v-if="card.page && card.paper?.has_pdf" target="_blank" rel="noreferrer"
                :href="api.archivedPdf(project.id,project.run_id,card.paper_id,card.page)">打开此版本 PDF · p.{{ card.page }}</a>
              <a v-else-if="card.paper && sourceLink(card.paper.url)" :href="card.paper.url" target="_blank" rel="noreferrer">查看摘要来源</a>
            </template>
          </details>
        </template>
      </div>
    </div>
    <div v-if="unresolved.length" class="open-questions">
      <h2><CircleHelp/>未解决的问题</h2>
      <ul><li v-for="question in unresolved" :key="question">{{ question }}</li></ul>
    </div>
  </section>
</template>

<style scoped>
.enhancement-result { display:flex; align-items:center; flex-wrap:wrap; gap:4px 9px; margin:10px 0;
  font-size:12px; color:var(--muted); overflow-wrap:anywhere }
.enhancement-result small { flex-basis:100%; white-space:pre-line }
.enhancement-result.fallback small { color:#8b4d18 }
.aspect-links { flex-basis:100% }
.aspect-links summary { color:var(--accent) }
.aspect-links summary::before { content:'＋'; width:14px }
.aspect-links[open] summary::before { content:'−' }
.aspect-links span { color:#8b4d18; margin-left:5px }
.aspect-links ol { margin:4px 0; padding-left:22px; color:var(--ink); line-height:1.7 }
.aspect-links li { margin-bottom:4px }
.aspect-links button { margin-left:6px }
.ordered { margin-top:10px }
.ordered .page-label { font-size:12px; white-space:nowrap }
.insights { margin:18px 0 26px }
.insights h2 { font-size:16px }
.insights h2 svg { color:var(--accent) }
.lead { margin-top:15px; border:1px solid #d9e0f4; border-radius:9px; overflow:hidden }
.lead h3 { margin:0; padding:10px 15px; color:#314378; background:#f0f4ff }
:is(.lead,.ordered) .insight { padding:12px 15px 10px }
:is(.lead,.ordered) .insight.chosen { margin-inline:0; border-radius:0; box-shadow:inset 3px 0 var(--accent) }
:is(.lead,.ordered) .insight:last-child { border-bottom:none }
:is(.lead,.ordered) .insight .head { align-items:center; gap:8px }
:is(.lead,.ordered) .paper-no { font-size:12px; color:var(--accent); font-weight:720; flex:none }
:is(.lead,.ordered) .paper-label { display:block; min-width:0; margin-right:auto; font-weight:620;
  color:var(--ink); font-size:14px; overflow:hidden; text-overflow:ellipsis; white-space:nowrap }
:is(.lead,.ordered) button.paper-label:hover { color:var(--accent); text-decoration:underline }
:is(.lead,.ordered) .insight p { font-size:14px; line-height:1.7 }
:is(.lead,.ordered) .byline { margin-top:6px }
.additional h3 { margin:24px 0 0; font-size:15px }
@media (max-width:640px) {
  .insights>.head { align-items:flex-start; flex-direction:column; gap:3px }
  :is(.lead,.ordered) .insight { padding:11px }
  :is(.lead,.ordered) .insight .head { flex-wrap:wrap; gap:5px 7px }
  :is(.lead,.ordered) .paper-label { max-width:calc(100% - 32px); white-space:normal; text-align:left; overflow-wrap:anywhere }
}
.insight { padding:16px 0 14px; border-bottom:1px solid var(--line) }
.insight.chosen { background:#f4f6ff; margin-inline:-12px; padding-inline:12px; border-radius:6px }
.insight .head { align-items:flex-start; font-size:15px }
.insight strong { overflow-wrap:anywhere }
.insight p { margin:6px 0; line-height:1.8; white-space:pre-line; font-size:15px }
.insight p.quote { border-left:3px solid #cbd3ec; padding-left:12px; color:#455576; font-size:14px }
.aliases { display:flex; flex-wrap:wrap; gap:5px 16px; margin:4px 0 8px }
.aliases>div { display:flex; align-items:center; gap:4px; flex-wrap:wrap; font-size:12px; color:var(--muted); min-width:0 }
.source-name { white-space:normal; text-align:left; overflow-wrap:anywhere }
.boundary,.missing { margin:4px 0; color:#445475; font-size:13px }
.boundary b,.missing b { margin-right:5px; font-size:12px }
.missing { color:#8b4d18 }
.byline { display:flex; gap:3px 14px; flex-wrap:wrap; margin-top:9px; font-size:12px; color:var(--muted) }
.locator { display:flex; gap:4px; align-items:center }
.locator svg { height:13px; width:13px }
.byline button { margin-left:auto }
.byline button + button { margin-left:0 }
.second-opinion { background:#f2f5fd; padding:8px 12px; margin-top:8px; color:#34477c; font-size:13px }
.human-edit { color:#724991; font-weight:620 }
.edit-insight { margin:10px 0; padding:12px; border:1px solid var(--line); border-radius:8px; background:white }
.edit-insight small { margin:6px 0 10px }
.rationale { font-size:12px; color:var(--accent); margin:4px 0 0 }
.rationale summary::after { content:'＋' }
.rationale[open] summary::after { content:'−' }
.rationale button,.archive-source summary { white-space:normal; overflow-wrap:anywhere; text-align:left }
.rationale button { padding:3px 0 }
.open-questions { padding:14px 16px; background:#fff8ef; border-left:3px solid #d9974a; margin-top:15px }
.open-questions h2,.open-questions h2 svg { color:#7b461c; font-size:14px }
.open-questions ul { margin:6px 0 0; padding-left:20px; font-size:13px }
</style>
