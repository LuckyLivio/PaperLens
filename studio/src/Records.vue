<script setup lang="ts">
import { computed, ref } from 'vue'
import { ArrowUpRight } from '@lucide/vue'
import { api, dateTime, dimensions, states, verdicts, message, nodeName, inFlight, orderedSynthesis, type Project } from './api'
import Insights from './Insights.vue'
import WriterStages from './WriterStages.vue'
import EvidenceMatrix from './EvidenceMatrix.vue'
const props = defineProps<{ project: Project; view: 'trace' | 'history' | 'compare'; focus:string }>()
defineEmits<{ select: [eid: string, pid?: string]; topic: [topic: string] }>()
const selected = ref('')
const revision = ref<Project>()
const reading = ref('')
const error = ref('')
async function openRevision(id: string) {
  error.value = ''
  if (revision.value?.run_id===id) { revision.value=undefined; return }
  reading.value = id
  try { revision.value=await api.revision(props.project.id,id) }
  catch (e) { error.value=message(e) }
  finally { reading.value='' }
}
const showCurrent = computed(() => !selected.value || selected.value===props.project.run_id)
const trace = computed(() => props.project.trace.filter(t => !selected.value || t.run_id === selected.value))
const runs = computed(() => [...new Set(props.project.trace.map(t => t.run_id))].reverse())
const evidence = (id: string) => props.project.evidence.find(e => e.id === id)
const title = (id: string) => props.project.papers.find(p => p.id === id)?.title
</script>

<template>
  <template v-if="view==='compare'">
    <h1>文献比较</h1>
    <template v-if="project.matrix?.dimensions?.length">
      <EvidenceMatrix :project="project" :matrix="project.matrix" :focus="focus" @select="(eid,pid) => $emit('select',eid,pid)"/>
      <h2 class="article-heading" v-if="project.comparison.length">逐篇原文摘录</h2>
    </template>
    <p class="hint" v-if="project.comparison.length">点击摘录查看来源。空白项表示未提取到对应证据。</p>
    <div class="table-scroll" v-if="project.comparison.length">
      <table>
        <thead><tr><th>比较维度</th><th v-for="c in project.comparison" :key="c.paper_id">
          <button class="doc-title" @click="$emit('select','',c.paper_id)">{{ title(c.paper_id) }}</button>
        </th></tr></thead>
        <tbody><tr v-for="(label,key) in dimensions" :key="key">
          <th>{{ label }}</th>
          <td v-for="c in project.comparison" :key="c.paper_id">
            <button v-if="evidence(c[key])" @click="$emit('select',c[key])">{{ evidence(c[key])?.text }}</button>
            <small v-else>—</small>
          </td>
        </tr></tbody>
      </table>
    </div>
    <p v-else-if="!project.matrix?.dimensions?.length" class="placeholder">暂无比较结果。</p>
  </template>
  <template v-else-if="view==='history'">
    <h1>研究记忆</h1>
    <p class="hint">可将历史问题填入研究范围，使用当前文献重新研究。</p>
    <p v-if="error" class="warn">{{ error }}</p>
    <div class="record" v-for="(h,i) in [...project.history].reverse()" :key="i">
      <div class="meta"><span class="tag" :class="h.status">{{ states[h.status] || h.status }}</span>{{ dateTime(h.at) }}</div>
      <h3>{{ h.topic }}</h3><small>{{ h.run_id }}</small>
      <div class="row">
        <button class="text" @click="$emit('topic',h.topic)">使用此问题<ArrowUpRight/></button>
        <button v-if="h.status==='completed'" class="text" :disabled="!!reading" @click="openRevision(h.run_id)">
          {{ reading===h.run_id ? '正在读取' : revision?.run_id===h.run_id ? '收起版本' : '查看运行版本' }}
        </button>
      </div>
      <div v-if="revision && revision.run_id===h.run_id" class="archive">
        <details v-if="revision.matrix?.dimensions?.length">
          <summary>查看该版本证据矩阵</summary>
          <EvidenceMatrix :project="revision" :matrix="revision.matrix" archived/>
        </details>
        <Insights :project="revision" archived/>
        <p class="synthesis" v-if="revision.synthesis && !orderedSynthesis(revision)">{{ revision.synthesis }}</p>
        <section v-for="s in revision.sections" :key="s.id">
          <h3>{{ s.title }} · v{{ s.version }}</h3>
          <div v-for="c in revision.claims.filter(c => s.claim_ids.includes(c.id))" :key="c.id">
            <p>{{ c.text }}</p>
            <span class="tag" :class="c.status">{{ verdicts[c.status] }}</span>
            <small>{{ c.reason }}</small>
            <details v-for="e in revision.evidence.filter(e => c.evidence_ids.includes(e.id))" :key="e.id">
              <summary>{{ e.page ? 'p. '+e.page : '摘要' }} · {{ e.id }}</summary>
              <p>{{ e.text }}</p>
              <a v-if="e.page" target="_blank" rel="noreferrer"
                :href="api.archivedPdf(project.id,h.run_id,e.paper_id,e.page)">打开此版本 PDF · p.{{ e.page }}</a>
            </details>
          </div>
        </section>
      </div>
    </div>
    <div v-if="!project.history.length" class="placeholder">暂无历史任务</div>
  </template>
  <template v-else>
    <h1>运行 Trace</h1>
    <div class="hint writer-status" v-if="project.settings?.strong && showCurrent">
      <template v-if="project.status==='completed' && project.strong?.status">
        写作模型 · {{ project.strong.model }}
        <span v-if="project.strong.status==='fallback'" class="tag insufficient">已回退</span>
        <small v-if="project.strong.info">{{ project.strong.info }}</small>
        <WriterStages :stages="project.strong.stages" expanded/>
        <small v-if="project.strong.rereads">单句复核另计 · {{ project.strong.rereads }} 次 · {{ project.strong.reread_tokens }} tokens</small>
      </template>
      <template v-else>本地增强 · {{ inFlight(project.status) && project.active_node ? nodeName(project.active_node) : states[project.status] }}</template>
    </div>
    <p class="hint" v-else-if="project.provider && showCurrent">本轮规划 · {{ project.provider }}</p>
    <details v-if="project.attempted?.length && showCurrent">
      <summary>本轮公开检索式 ({{ project.attempted.length }})</summary>
      <p v-for="(q,i) in project.attempted" :key="i">{{ q }}</p>
    </details>
    <select v-model="selected" aria-label="按任务筛选"><option value="">全部任务</option>
      <option v-for="rid in runs" :key="rid" :value="rid">{{ rid }}</option>
    </select>
    <div v-for="(t,i) in [...trace].reverse()" :key="i" class="record">
      <div class="head"><h3>{{ t.node }}</h3><small>{{ dateTime(t.at) }}</small></div>
      <p>{{ t.detail }}</p>
      <small>{{ t.ms.toFixed(1) }} ms · {{ t.tokens }} tokens · 成本 {{ t.cost ?? '未计价' }}<br/>{{ t.run_id }}</small>
    </div>
    <div v-if="!trace.length" class="placeholder">暂无运行记录</div>
  </template>
</template>
