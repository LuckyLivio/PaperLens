<script setup lang="ts">
import { computed } from 'vue'
import { api, sourceLink, type Matrix, type Project } from './api'

const props = defineProps<{ project:Project; matrix:Matrix; focus?:string; archived?:boolean }>()
defineEmits<{ select:[eid:string,pid?:string] }>()
const labels = {supported:'核验支持', extract:'原文摘录', insufficient:'证据不足', conflict:'存在冲突'}
const papers = computed(() => props.matrix.papers.map(id => ({
  id, paper:props.project.papers.find(p => p.id===id),
})))
const rows = computed(() => {
  const refs = new Map(props.project.evidence.map((e,i) => [e.id,{ ...e, number:i+1 }]))
  const claims = new Map(props.project.insights?.map(insight => [insight.id,insight]))
  const cells = new Map(props.matrix.cells.map(c => [[c.paper_id,c.dimension].join('/'),c]))
  return props.matrix.dimensions.map(d => ({
    ...d, columns:papers.value.map(({id,paper}) => {
      const cell = cells.get([id,d.id].join('/'))
      // Never resolve a historical or removed source against another document.
      const evidence = (cell?.evidence_ids ?? []).flatMap(eid => {
        const ref = refs.get(eid)
        if (!paper || ref?.paper_id!==id) return []
        const href = ref.page && paper.has_pdf
          ? api.archivedPdf(props.project.id,props.project.run_id,id,ref.page)
          : sourceLink(paper.url)
        return [{ ...ref, href }]
      })
      const items = (cell?.claim_ids ?? []).flatMap(cid => {
        const item = claims.get(cid)
        if (!item) return []
        return [{ ...item, first:evidence.find(e => item.evidence_ids.includes(e.id)) }]
      })
      const incomplete = !paper || !cell || cell.evidence_ids.length!==evidence.length
        || cell.claim_ids.length!==items.length || (['supported','extract'].includes(cell.status) && !evidence.length)
      return { id,cell,items,evidence,incomplete,chosen:evidence.some(e => e.id===props.focus) }
    }),
  }))
})
</script>

<template>
  <div class="matrix">
    <div class="head"><h2>证据矩阵</h2><small>v{{ matrix.version }}</small></div>
    <p v-if="matrix.assessment" class="synthesis">{{ matrix.assessment }}</p>
    <p class="hint">{{ archived ? '点击引用打开对应版本的来源。' : '点击结论或引用核对原文，展开维度查看研究子问题。' }}</p>
    <div class="table-scroll">
      <table aria-label="证据矩阵">
        <thead><tr><th scope="col">维度</th>
          <th v-for="({id,paper},index) in papers" :key="id" scope="col">
            <button v-if="paper && !archived" class="doc-title" @click="$emit('select','',id)">
              P{{ index+1 }} · {{ paper.title }}
            </button>
            <span v-else>P{{ index+1 }} · {{ paper?.title || '文献已移除' }}</span>
          </th>
        </tr></thead>
        <tbody><tr v-for="row in rows" :key="row.id">
          <th scope="row">
            <details v-if="row.query"><summary>{{ row.label }}</summary><small>{{ row.query }}</small></details>
            <span v-else>{{ row.label }}</span>
          </th>
          <td v-for="{id,cell,items,evidence,chosen,incomplete} in row.columns" :key="id"
            :class="{chosen}" :data-paper="id" :data-dimension="row.id" :data-status="cell?.status">
            <span v-if="incomplete" class="tag insufficient">{{ cell ? '来源不完整' : '未评估' }}</span>
            <span v-else-if="cell" class="tag" :class="cell.status">{{ labels[cell.status] }}</span>
            <template v-for="item in items" :key="item.id">
              <button v-if="item.first && !archived" class="matrix-text" :data-claim="item.id"
                @click="$emit('select',item.first.id)">{{ item.text }}</button>
              <p v-else class="matrix-text">{{ item.text }}</p>
            </template>
            <p v-if="!items.length && evidence[0]" class="matrix-text">{{ evidence[0].text }}</p>
            <template v-for="ref in evidence" :key="ref.id">
              <button v-if="!archived" class="cite" :data-eid="ref.id" :class="{chosen:focus===ref.id}"
                :title="ref.id" @click="$emit('select',ref.id)">[{{ ref.number }}] {{ ref.page ? 'p. '+ref.page : '摘要' }}</button>
              <a v-else-if="ref.href" class="cite" :href="ref.href" target="_blank" rel="noreferrer">
                [{{ ref.number }}] {{ ref.page ? 'p. '+ref.page : '摘要' }}
              </a>
              <small v-else>{{ ref.id }}</small>
            </template>
            <small v-if="incomplete">请更新研究后再核对。</small>
            <template v-if="cell?.reason">
              <small v-if="cell.status==='insufficient' || cell.status==='conflict'">{{ cell.reason }}</small>
              <details v-else><summary>判断依据</summary><small>{{ cell.reason }}</small></details>
            </template>
          </td>
        </tr></tbody>
      </table>
    </div>
  </div>
</template>

<style scoped>
.matrix { margin:12px 0 28px; color:#263552 }
.synthesis { margin:10px 0 }
.table-scroll { background:white; border:1px solid var(--line); border-radius:8px }
thead th:not(:first-child) { width:275px; min-width:195px }
tbody th { min-width:88px; max-width:155px }
th .doc-title { margin:0; line-height:1.55 }
th details small { display:block; line-height:1.5; font-weight:400; width:130px; overflow-wrap:anywhere }
td { line-height:1.65; min-width:195px }
td.chosen { box-shadow:inset 0 0 0 2px var(--accent); background:#f8faff }
td small,td details { display:block; margin-top:8px; font-size:12px }
.matrix-text { margin:8px 0 6px; max-height:none; overflow:visible; line-height:1.65; overflow-wrap:anywhere }
button.matrix-text:hover { color:var(--accent) }
.cite { margin:3px 4px 0 0; font-size:11px }
@media (max-width:650px) {
  th,td { padding:8px }
  tbody th { min-width:68px }
}
</style>
