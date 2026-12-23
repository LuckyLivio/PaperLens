<script setup lang="ts">
import { computed, nextTick, ref, watch } from 'vue'
import { ArrowUpRight, BookOpen, LocateFixed, Search, Trash2, X } from '@lucide/vue'
import { access, sourceLink, verdicts, type Evidence, type Paper, type Project } from './api'
const props = defineProps<{ project: Project; locked: boolean; focus: string; paper: string }>()
const emit = defineEmits<{
  select: [eid: string, pid?: string]; remove: [pid: string]; close: []; pdf: [paper: Paper, e?: Evidence]
}>()
const term = ref('')
const pane = ref<HTMLElement>()
const library = computed(() => !!props.paper)
const publications = computed(() => new Map(props.project.papers.map(p => [p.id, p])))
const match = (s: string) => s.toLowerCase().includes(term.value.toLowerCase())
const papers = computed(() => props.project.papers.filter(p => match(p.title + ' ' + p.source)))
const cards = computed(() => props.project.evidence.map((e, i) => ({
  e, i, doc: publications.value.get(e.paper_id), claims: props.project.claims.filter(c => c.evidence_ids.includes(e.id)),
})).filter(c => match(c.e.text + ' ' + c.doc?.title)))
watch([() => props.focus, () => props.paper], async () => {
  term.value = ''
  await nextTick()
  const target = pane.value?.querySelector('.selected')
  if (target) target.scrollIntoView({ block: 'nearest' })
  else pane.value?.scrollTo(0,0)
})
</script>

<template>
  <nav class="tabs">
    <button :aria-pressed="!library" @click="emit('select','')">证据 <b>{{ project.evidence.length }}</b></button>
    <button :aria-pressed="library" @click="emit('select','','all')">文献 <b>{{ project.papers.length }}</b></button>
    <button class="mobile" aria-label="收起证据" @click="emit('close')"><X/></button>
  </nav>
  <label class="filter"><Search/><input type="search" v-model="term" :placeholder="library ? '筛选文献' : '筛选证据或来源'"/></label>
  <div ref="pane" class="cards">
    <template v-if="library">
      <p class="hint">补充或移除后，运行研究以同步报告。</p>
      <div class="card" v-for="p in papers" :key="p.id" :class="{ selected: paper===p.id }">
        <div class="meta"><span class="tag">{{ access[p.access] }}</span>{{ p.source }} {{ p.year }} · v{{ p.version }}</div>
        <h3>{{ p.title }}</h3>
        <details v-if="p.abstract"><summary>查看摘要</summary><p>{{ p.abstract }}</p></details>
        <div class="row">
          <button class="text" v-if="p.has_pdf" @click="emit('pdf',p)"><BookOpen/>打开 PDF</button>
          <a class="text" v-if="sourceLink(p.url)" :href="p.url" target="_blank" rel="noreferrer">来源<ArrowUpRight/></a>
          <button class="remove" :disabled="locked" title="移除文献" @click="emit('remove',p.id)"><Trash2/></button>
        </div>
      </div>
      <div v-if="!papers.length" class="placeholder">没有匹配的文献</div>
    </template>
    <template v-else>
      <div class="card" v-for="{ e,i,doc,claims } in cards" :key="e.id" :class="{ selected: focus===e.id }">
        <div class="meta"><b>[{{ i+1 }}]</b>
          <span class="tag">{{ e.kind==='table' ? '表格' : e.kind==='abstract' ? '仅摘要' : '正文' }}</span>
          <span v-if="e.page">p. {{ e.page }}</span>
          <small :title="e.id">排序分 {{ e.score.toFixed(3) }}</small>
        </div>
        <button class="doc-title" @click="emit('select','',e.paper_id)">{{ doc?.title || e.paper_id }}</button>
        <blockquote>{{ e.text }}</blockquote>
        <div v-for="c in claims" :key="c.id" class="caption"><span class="tag" :class="c.status">{{ verdicts[c.status] }}</span> {{ c.reason }}</div>
        <div class="row" v-if="doc">
          <button class="text" v-if="doc.has_pdf && e.page" @click="emit('pdf',doc,e)"><LocateFixed/>定位原文</button>
          <a class="text" v-if="sourceLink(doc.url)" :href="doc.url" target="_blank" rel="noreferrer">来源<ArrowUpRight/></a>
          <small>v{{ e.version }}</small>
        </div>
      </div>
      <div v-if="!cards.length" class="placeholder">{{ term ? '没有匹配的证据' : '尚未提取证据' }}</div>
    </template>
  </div>
</template>
