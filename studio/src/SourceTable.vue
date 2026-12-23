<script setup lang="ts">
import { computed, ref, watch } from 'vue'
import { cellTarget, type Evidence, type Insight, type Paper, type PdfTarget } from './api'
const props = defineProps<{ evidence: Evidence; paper: Paper; selection:number; insights:Insight[] }>()
defineEmits<{ pdf: [target: PdfTarget] }>()
const grid = ref<HTMLElement>()
const sources = computed(() => props.insights.flatMap(({coordinate:c}) =>
  c?.eid===props.evidence.id && c.rows?.every((r,i) =>
    props.evidence.cells?.[r]?.[c.column]?.trim()===c.raw?.[i]) ? [c] : []))
const quoted = (r:number,c:number) => sources.value.some(s => c===s.column && s.rows.includes(r))
watch([() => props.selection,grid], ([selection,host]) => {
  if (!selection || !host) return
  const hit = host.querySelector<HTMLElement>('td.quoted')
  if (!hit) return
  const header = host.querySelector('th')
  const left = header?.offsetWidth ?? 0
  const top = header?.offsetHeight ?? 0
  host.scrollTo(Math.max(0,hit.offsetLeft-left),Math.max(0,hit.offsetTop-top-30))
}, {flush:'post'})
</script>

<template>
  <div class="table-preview">
    <div class="grid" ref="grid">
      <table :aria-label="'证据表格 ' + (evidence.table_number || '')">
        <thead><tr>
          <th v-for="(label,i) in evidence.cells?.[0]" :key="i" scope="col">{{ label }}</th>
        </tr></thead>
        <tbody>
          <tr v-for="(cells,r) in evidence.cells?.slice(1)" :key="r">
            <component v-for="(text,c) in cells" :is="c===0 ? 'th' : 'td'" :key="c" :class="{quoted:quoted(r+1,c)}">
              <button v-if="paper.has_pdf && cellTarget(evidence,r+1,c)" :title="'定位原文 · '+text"
                @click="$emit('pdf',cellTarget(evidence,r+1,c)!)">{{ text }}</button>
              <template v-else>{{ text }}</template>
            </component>
          </tr>
        </tbody>
      </table>
    </div>
    <small v-if="paper.has_pdf && evidence.cell_bboxes?.length">点击单元格，查看对应数值与行列标题。</small>
    <details v-if="evidence.caption">
      <summary>原始表注</summary>
      <p>{{ evidence.caption }}</p>
      <button v-if="paper.has_pdf && evidence.caption_bbox?.length" class="text"
        @click="$emit('pdf',{...evidence,bbox:evidence.caption_bbox})">查看表注 · p.{{ evidence.page }}</button>
    </details>
    <details v-for="(ref,i) in evidence.context_refs" :key="i">
      <summary>关联表 {{ ref.table_number }} · p.{{ ref.page }}</summary>
      <p>{{ ref.text }}</p>
      <button v-if="paper.has_pdf" class="text" @click="$emit('pdf',{...evidence,page:ref.page,bbox:ref.bbox})">定位关联表注</button>
    </details>
    <details><summary>表格文本</summary><blockquote>{{ evidence.text }}</blockquote></details>
  </div>
</template>

<style scoped>
.grid { position:relative; max-height:245px; overflow:auto; border:1px solid var(--line); border-radius:5px }
.quoted { background:#ffecbd; font-weight:650 }
.quoted button { color:#68400d }
table { width:max-content; min-width:100%; font-size:12px; line-height:1.5; font-variant-numeric:tabular-nums }
td,th { vertical-align:middle; text-align:right; padding:6px; min-width:54px; max-width:142px }
thead th { max-width:100px; white-space:normal }
th:first-child { text-align:left; max-width:100px }
td button,th button { color:var(--accent); text-align:inherit; white-space:normal; display:inline; font-size:12px }
td button:hover,th button:hover { text-decoration:underline }
td button { min-height:auto }
small { margin-top:4px }
details { margin-top:6px }
details p { font-size:12px; line-height:1.6 }
</style>
