<script setup lang="ts">
import { computed, ref } from 'vue'
import { ChartColumn, FileSearch, Pencil, RotateCw, ShieldCheck, Table2 } from '@lucide/vue'
import { orderedSynthesis, verdicts, type Claim, type Paper, type PdfTarget, type Project } from './api'
import Insights from './Insights.vue'

const props = defineProps<{
  project: Project; locked: boolean; focus: string
  revise: (cid: string, text: string, insight?:boolean) => Promise<boolean | undefined>
  reread:(cid:string)=>Promise<boolean | undefined>
}>()
defineEmits<{ select: [string,string?]; run: [string]; charts: []; compare: []; pdf: [Paper,PdfTarget] }>()
const editing = ref('')
const draft = ref('')
const claims = computed(() => new Map(props.project.claims.map(c => [c.id,c])))
const sections = computed(() => props.project.sections.map(s => ({
  ...s, items: s.claim_ids.map(id => claims.value.get(id)).filter((c): c is Claim => !!c),
})))
const supported = computed(() => props.project.claims.filter(c => c.status === 'supported').length)
const published = computed(() => props.project.sections.length && props.project.status !== 'completed'
  ? [...props.project.history].reverse().find(h => h.status==='completed')?.topic : '')
const number = (id: string) => props.project.evidence.findIndex(e => e.id === id) + 1
async function submit() {
  if (await props.revise(editing.value, draft.value.trim())) editing.value = ''
}
</script>

<template>
  <article>
    <h1>{{ published || project.topic }}</h1>
    <template v-if="project.matrix?.dimensions?.length">
      <p v-if="project.synthesis && !orderedSynthesis(project)" class="synthesis">{{ project.synthesis }}</p>
      <div class="report-stats">
        <button class="text" @click="$emit('compare')"><Table2/>查看证据矩阵</button>
        {{ project.matrix.papers.length }} 篇文献 · {{ project.matrix.dimensions.length }} 个维度
      </div>
    </template>
    <Insights :project="project" :focus="focus" :locked="locked || !!editing" :revise="(id,text) => revise(id,text,true)" :reread="reread"
      @select="(eid,pid) => $emit('select',eid,pid)" @pdf="(p,e) => $emit('pdf',p,e)"/>
    <h2 v-if="sections.length && (project.insights?.length || project.gaps?.length)" class="article-heading">逐篇原文摘录</h2>
    <p v-if="project.synthesis && !project.matrix?.dimensions?.length && !orderedSynthesis(project)" class="synthesis">{{ project.synthesis }}</p>
    <div class="report-stats" v-if="project.claims.length">
      <ShieldCheck/>{{ supported }} / {{ project.claims.length }} 条摘录有证据支持
      <button v-if="project.charts.length" class="text" @click="$emit('charts')"><ChartColumn/>查看图表 ({{ project.charts.length }})</button>
    </div>
    <div v-if="!sections.length && !project.insights?.length && !project.gaps?.length" class="placeholder"><FileSearch/>尚未生成报告</div>
    <section class="report-section" v-for="(section, i) in sections" :key="section.id">
      <div class="head">
        <h2><span>{{ String(i+1).padStart(2,'0') }}</span>{{ section.title }}</h2>
        <button class="text" :title="'v' + section.version + ' · 以上次运行参数重做本节'" :disabled="locked || !!editing" @click="$emit('run',section.id)"><RotateCw/>重做本节</button>
      </div>
      <small v-if="!section.items.length">暂无可用结论。</small>
      <div v-for="c in section.items" :key="c.id" class="claim" :class="{ selected: focus && c.evidence_ids.includes(focus) }">
        <form v-if="editing===c.id" @submit.prevent="submit">
          <textarea v-model="draft" aria-label="修改结论" rows="6"/>
          <div class="row">
            <button class="primary" :disabled="locked || !draft.trim()">保存并核验</button>
            <button type="button" class="secondary" @click="editing=''">取消</button>
          </div>
        </form>
        <template v-else>
          <p><span v-if="c.facet" class="facet">{{ c.facet }}</span>{{ c.text }}
            <button class="cite" v-for="eid in c.evidence_ids" :key="eid" :class="{ chosen: focus===eid }"
              :disabled="!number(eid)" :title="eid" @click="$emit('select',eid)">[{{ number(eid) || '?' }}]</button>
          </p>
          <div class="claim-line">
            <details>
              <summary><span class="tag" :class="c.status">{{ verdicts[c.status] }}</span>
                <small>核验依据 · v{{ c.version }}</small></summary>
              <small>{{ c.reason || '暂无说明' }}<br/>{{ c.id }}</small>
            </details>
            <button class="text" :disabled="locked || !!editing" @click="draft=c.text;editing=c.id"><Pencil/>编辑</button>
          </div>
        </template>
      </div>
    </section>
  </article>
</template>
