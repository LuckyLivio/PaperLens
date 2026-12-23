<script setup lang="ts">
import { computed, onBeforeUnmount, ref, watch } from 'vue'
import { init, use, type ECharts, type EChartsCoreOption } from 'echarts/core'
import { BarChart, GraphChart } from 'echarts/charts'
import { GridComponent, TooltipComponent } from 'echarts/components'
import { SVGRenderer } from 'echarts/renderers'
import { LocateFixed } from '@lucide/vue'
import { cellTarget, insightVerdict, verdicts, type DataPoint, type Paper, type PdfTarget, type Project } from './api'

use([BarChart, GraphChart, GridComponent, TooltipComponent, SVGRenderer])
const props = defineProps<{ project: Project; view: 'charts' | 'graph' }>()
const emit = defineEmits<{ select: [eid: string, pid?: string]; pdf: [paper:Paper, evidence:PdfTarget] }>()
const host = ref<HTMLDivElement>()
const selection = ref('')
const project = computed(() => props.project)
const ids = (v: { evidence_id: string; evidence_ids?: string[] }) => v.evidence_ids ?? [v.evidence_id]
const charts = computed(() => project.value.charts.filter(c => c.values.length >= 2 &&
  c.values.every(v => Number.isFinite(v.value) && ids(v).every(id => project.value.evidence.some(e => e.id === id)))))
const chart = computed(() => charts.value.find(c => c.id === selection.value) ?? charts.value[0])
function chartCell(point: DataPoint) {
  const e = props.project.evidence.find(e => e.id===point.evidence_id)
  const paper = props.project.papers.find(p => p.id===e?.paper_id)
  if (!paper?.has_pdf || !e?.cells || !e.cell_bboxes) return
  const measured = props.project.insights?.find(item => item.coordinate?.eid===e.id &&
    item.coordinate?.scope && chart.value.title.endsWith(item.coordinate.scope))?.coordinate
  if (measured) {
    const i = measured.names.indexOf(point.label)
    const row = measured.rows[i]
    const cell = cellTarget(e,row,measured.column)
    if (cell && measured.values[i]===point.value && measured.raw[i]===e.cells[row]?.[measured.column]?.trim()) {
      return { paper, cell }
    }
    return
  }
  // Match a unique row and column when the source contains no explicit indices.
  const rows = e.cells.flatMap((r,i) => r[0]===point.label ? [i] : [])
  const cols = e.cells[0].flatMap((label,i) => chart.value.title.endsWith(' · '+label) ? [i] : [])
  const row = point.row ?? (rows.length === 1 ? rows[0] : -1)
  const col = point.col ?? (cols.length === 1 ? cols[0] : -1)
  if (row<=0 || col<0 || Number(e.cells[row]?.[col]?.replace(/%$/, ''))!==point.value) return
  const cell = cellTarget(e,row,col)
  if (cell) return { paper, cell }
}
function locate(point: DataPoint) {
  const target = chartCell(point)
  if (target) emit('pdf',target.paper,target.cell)
}
const sections = computed(() => project.value.insights?.length ? [
  { id:'summary', title:'综合结论', claim_ids:[] as string[] }, ...project.value.sections,
] : project.value.sections)
const section = computed(() => sections.value.find(s => s.id === selection.value) ?? sections.value[0])
const overview = computed(() => section.value?.id==='summary')
const graph = computed(() => {
  const p = project.value
  const current = section.value
  const claims = overview.value ? p.insights ?? [] : p.claims.filter(c => current?.claim_ids.includes(c.id))
  const claimed = p.evidence.filter(e => claims.some(c => c.evidence_ids.includes(e.id)))
  const evidence = overview.value ? claimed : p.evidence.filter(e => claimed.includes(e) || (e.kind==='table' &&
    claimed.some(c => c.paper_id===e.paper_id) && charts.value.some(c => c.values.some(v => ids(v).includes(e.id)))))
  const papers = p.papers.filter(d => evidence.some(e => e.paper_id === d.id))
  const figures = overview.value ? [] : charts.value.filter(c => c.values.some(v => evidence.some(e => ids(v).includes(e.id))))
  const rows = Math.max(2, papers.length, evidence.length, claims.length + figures.length)
  const link = (source: string, target: string) => ({ source, target })
  const edges = [
    ...evidence.map(e => link(e.paper_id, e.id)),
    ...claims.flatMap(c => c.evidence_ids.filter(id => evidence.some(e => e.id===id)).map(id => link(id,c.id))),
    ...figures.flatMap(c => [...new Set(c.values.flatMap(ids))].filter(id => evidence.some(e => e.id === id)).map(id => link(id,c.id))),
    ...claims.map(c => link(c.id, current.id)),
  ]
  const columns = [
    papers.map(p => ({ id:p.id, label:'P'+(project.value.papers.indexOf(p)+1), text:p.title, pid:p.id, eid:'' })),
    evidence.map(e => ({ id:e.id, label:'E'+(p.evidence.indexOf(e)+1), text:e.text, eid:e.id, pid:'' })),
    [
      ...claims.map((c,i) => ({ id:c.id, label:overview.value ? 'I'+(i+1) : 'C'+(p.claims.indexOf(c)+1),
        text:('origin' in c ? insightVerdict(c) : verdicts[c.status])+' · '+c.text, eid:c.evidence_ids.find(id => evidence.some(e => e.id===id)) ?? '', pid:'' })),
      ...figures.map(f => ({ id:f.id, label:'F'+(p.charts.indexOf(f)+1), text:f.title,
        eid:f.values.flatMap(ids).find(id => evidence.some(e => e.id===id))!, pid:'' })),
    ],
    current ? [{ id:current.id, label:overview.value ? 'R' : 'S'+(p.sections.findIndex(s => s.id===current.id)+1), text:current.title,
      eid:evidence[0]?.id, pid:'' }] : [],
  ]
  const nodes = columns.flatMap((col,x) => col.map((node, y) => ({
    id:node.id, name:node.label, text:node.text, eid:node.eid, pid:node.pid,
    x: x*160, y:((y+0.5)/col.length - 0.5)*rows*62,
    itemStyle: { color:['#263559','#5269cb','#87539a','#b06136'][x] },
  })))
  return { nodes, edges, rows, linked: evidence.length > 0 }
})
const ready = computed(() => props.view==='graph' ? !!section.value && graph.value.linked : !!chart.value)
const height = computed(() => props.view==='graph' ? Math.max(340, graph.value.rows*62+60) :
  Math.max(300, (chart.value?.values.length ?? 0)*42 + 48))
const option = computed<EChartsCoreOption>(() => {
  const base = { animation:false, tooltip:{ renderMode:'richText', confine:true } }
  if (props.view==='graph') return {
    ...base, tooltip:{ ...base.tooltip, formatter: (p:{ data:{ text?:string } }) =>
      (p.data.text||'').slice(0,190).match(/.{1,42}/gu)?.join('\n') ?? '' },
    series:[{
      type:'graph', layout:'none', preserveAspect:true, left:35, right:35, top:38, bottom:38,
      data:graph.value.nodes, links:graph.value.edges, edgeSymbol:['none','arrow'], edgeSymbolSize:[0,7],
      symbolSize:40, label:{ show:true, color:'white', fontWeight:600 },
      lineStyle:{ color:'#a0adc7', width:1.3, opacity:.85, curveness:.05 },
      emphasis:{ focus:'adjacency' },
    }],
  }
  const c = chart.value
  if (!c) return {}
  return {
    ...base, grid:{ top:16, bottom:36, left:135, right:75 },
    xAxis:{ type:'value', minInterval:c.unit==='条' ? 1 : undefined, splitLine:{ lineStyle:{ color:'#e6eaf3' } } },
    yAxis:{ type:'category', inverse:true, data:c.values.map(v => v.label), axisTick:{ show:false },
      axisLabel:{ width:115, overflow:'truncate' } },
    series:[{ type:'bar', name:c.unit, data:c.values.map(v => v.value), barMaxWidth:26,
      label:{ show:true, position:'right' }, itemStyle:{ color:'#5269cb', borderRadius:3 } }],
  }
})
let instance: ECharts | undefined
let resize: ResizeObserver | undefined
function dispose() { resize?.disconnect(); instance?.dispose(); instance=undefined }
watch([host,option], () => {
  if (!host.value || !ready.value) return dispose()
  if (!instance) {
    instance = init(host.value, undefined, { renderer:'svg' })
    resize = new ResizeObserver(() => instance?.resize())
    resize.observe(host.value)
    instance.on('click', p => {
      if (props.view==='charts') emit('select',chart.value.values[p.dataIndex].evidence_id)
      else if (p.dataType==='node') {
        const item = graph.value.nodes[p.dataIndex]
        if (item.eid || item.pid) emit('select',item.eid,item.pid)
      }
    })
  }
  instance.setOption(option.value, true)
}, { flush:'post' })
onBeforeUnmount(dispose)
</script>

<template>
  <h1>{{ view==='graph' ? '证据图谱' : '数据图表' }}</h1>
  <template v-if="view==='graph'">
    <p class="hint">{{ overview ? '连线表示引用依赖，支持程度见下方核验结果。' : '按章节展示文献、证据、结论或图表的依赖。' }}点击节点查看来源。</p>
    <select v-if="section" aria-label="选择章节" :value="section.id" @change="selection=($event.target as HTMLSelectElement).value">
      <option v-for="s in sections" :key="s.id" :value="s.id">{{ s.title }}</option>
    </select>
    <div v-if="ready" class="legend"><span>文献 P</span><span>证据 E</span>
      <span>{{ overview ? '综合结论 I' : '结论 C / 图表 F' }}</span><span>{{ overview ? '报告 R' : '章节 S' }}</span></div>
    <p v-else class="placeholder">本节还没有证据连接。</p>
  </template>
  <template v-else-if="chart">
    <select aria-label="选择图表" :value="chart.id" @change="selection=($event.target as HTMLSelectElement).value">
      <option v-for="c in charts" :key="c.id" :value="c.id">{{ c.title }}</option>
    </select>
    <p class="hint">单位为{{ chart.unit }} · v{{ chart.version }} · 点击数据或引用编号查看证据。</p>
  </template>
  <p v-else class="placeholder">暂无足够的可比数据，未绘图。</p>
  <div v-if="ready" ref="host" :style="{height:height+'px'}" data-testid="plot"/>
  <template v-if="view==='graph' && overview">
    <div v-for="(item,i) in project.insights" :key="item.id" class="data-row graph-insight">
      <strong>I{{ i+1 }}</strong><span>{{ item.title }}{{ item.edited ? ' · 人工修订' : '' }}</span><b class="tag" :class="item.status">{{ insightVerdict(item) }}</b>
      <template v-for="(e,j) in project.evidence" :key="e.id">
        <button v-if="item.evidence_ids.includes(e.id)" class="cite" @click="emit('select',e.id)">[{{ j+1 }}]</button>
      </template>
    </div>
  </template>
  <template v-if="view==='charts' && chart">
    <div v-for="(v,i) in chart.values" :key="i" class="data-row">
      <span>{{ v.label }}</span><strong>{{ v.value }} {{ chart.unit==='原表数值' ? '' : chart.unit }}</strong>
      <button class="cite" v-for="id in ids(v)" :key="id" @click="emit('select',id)">[{{ project.evidence.findIndex(e => e.id === id)+1 }}]</button>
      <button v-if="chartCell(v)" class="text chart-cell" :title="'定位原表单元格 · '+v.label" @click="locate(v)"><LocateFixed/>原表</button>
    </div>
  </template>
</template>
