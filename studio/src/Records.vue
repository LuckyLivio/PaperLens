<script setup lang="ts">
import { computed, ref } from 'vue'
import { ArrowUpRight } from '@lucide/vue'
import { dateTime, dimensions, states, type Project } from './api'
const props = defineProps<{ project: Project; view: 'trace' | 'history' | 'compare' }>()
defineEmits<{ select: [eid: string, pid?: string]; topic: [topic: string] }>()
const selected = ref('')
const trace = computed(() => props.project.trace.filter(t => !selected.value || t.run_id === selected.value))
const runs = computed(() => [...new Set(props.project.trace.map(t => t.run_id))].reverse())
const evidence = (id: string) => props.project.evidence.find(e => e.id === id)
const title = (id: string) => props.project.papers.find(p => p.id === id)?.title
</script>

<template>
  <template v-if="view==='compare'">
    <h1>文献比较</h1>
    <p class="hint">点击摘录查看来源。空白项表示未提取到对应证据。</p>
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
    <p v-else class="placeholder">暂无比较结果。</p>
  </template>
  <template v-else-if="view==='history'">
    <h1>研究记忆</h1>
    <p class="hint">可将历史问题填入研究范围，使用当前文献重新研究。</p>
    <div class="record" v-for="(h,i) in [...project.history].reverse()" :key="i">
      <div class="meta"><span class="tag" :class="h.status">{{ states[h.status] || h.status }}</span>{{ dateTime(h.at) }}</div>
      <h3>{{ h.topic }}</h3><small>{{ h.run_id }}</small>
      <button class="text" @click="$emit('topic',h.topic)">使用此问题<ArrowUpRight/></button>
    </div>
    <div v-if="!project.history.length" class="placeholder">暂无历史任务</div>
  </template>
  <template v-else>
    <h1>运行 Trace</h1>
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
