<script setup lang="ts">
import { computed, defineAsyncComponent, nextTick, ref, watch } from 'vue'
import {
  Activity, ArrowLeft, BookOpen, ChartColumn, ChevronDown, Download, FilePlus2, FileText, History, ListChecks,
  LoaderCircle, Network, Pause, PanelLeft, PanelRight, Play, RotateCw, Square, Table2, X,
} from '@lucide/vue'
import { api, dateTime, settingsFor, inFlight, isLocked, nodeName, states, type Control, type PdfTarget, type Paper, type Project, type Enhancement } from './api'
import Scope from './Scope.vue'
import Inspector from './Inspector.vue'
import Report from './Report.vue'
import Records from './Records.vue'
import ReaderPicker from './ReaderPicker.vue'

const PdfDialog = defineAsyncComponent(() => import('./PdfDialog.vue'))
const Visualization = defineAsyncComponent(() => import('./Visualization.vue'))
const props = defineProps<{
  project: Project; busy: boolean; enhancement:Enhancement
  save: (label: string, request: () => Promise<Project | void>) => Promise<boolean | undefined>
  upload: (id: string, files: File[]) => Promise<Project | undefined>
}>()
const id = props.project.id
const active = computed(() => inFlight(props.project.status))
const locked = computed(() => isLocked(props.project.status) || props.busy)
const topic = ref(props.project.topic)
const savedOptions = () => settingsFor(props.project, props.enhancement)
const options = ref(savedOptions())
watch(() => props.project.run_id, () => {
  topic.value = props.project.topic
  options.value = savedOptions()
})
const full = ref(false)
const panel = ref<'left' | 'right' | ''>('')
const focus = ref('')
const selection = ref(0)
const paper = ref('')
const pdf = ref<{ paper: Paper; evidence?: PdfTarget }>()
const input = ref<HTMLInputElement>()
const replacement = ref<HTMLInputElement>()
const replacing = ref('')
const downloads = ref<HTMLDetailsElement>()
const center = ref<HTMLElement>()
const tabs = [
  ['report', '研究报告', FileText], ['compare', '文献比较', Table2],
  ['charts', '图表', ChartColumn], ['graph', '证据图谱', Network],
  ['history', '研究记忆', History], ['trace', 'Trace', Activity],
] as const
const tab = ref<typeof tabs[number][0]>('report')
const runTrace = computed(() => props.project.trace.filter(t => t.run_id === props.project.run_id))
const valid = computed(() => topic.value.trim() && (options.value.online ? options.value.sources.length : props.project.papers.length))
function go(name: typeof tab.value) {
  tab.value = name
  panel.value = ''
  center.value?.scrollTo(0, 0)
}
function select(evidenceId = '', paperId = '') {
  selection.value++
  focus.value = evidenceId
  paper.value = paperId
  panel.value = 'right'
}
function run(section?: string) {
  const args = section
    ? { ...savedOptions(), topic: props.project.topic, section }
    : { ...options.value, topic: topic.value.trim(), full: full.value }
  props.save('正在启动任务', () => api.run(id, args)).then(ok => {
    if (ok) { full.value = false; go('report') }
  })
}
function control(action: Control) {
  props.save('正在提交任务操作', () => api.control(id, action))
}
async function upload() {
  const files = Array.from(input.value?.files ?? [])
  if (!files.length) return
  input.value!.value = ''
  const saved = await props.save('正在准备文件', () => props.upload(id, files))
  if (saved) select('', props.project.papers.at(-1)?.id)
}
async function addReader(digest:string) {
  const existing = new Set(props.project.papers.map(p => p.id))
  const saved = await props.save('正在导入单篇库的解析结果',() => api.addReader(id,digest))
  if (saved) {
    const added = props.project.papers.find(p => !existing.has(p.id))
    select('',added?.id ?? props.project.papers.find(p => digest.startsWith(p.id))?.id ?? 'all')
  }
}
function remove(pid: string) {
  if (!confirm('从本项目移除该文献及相关证据？')) return
  props.save('正在移除文献', () => api.remove(id, pid)).then(ok => { if (ok) select('', 'all') })
}
async function replace() {
  const file = replacement.value?.files?.[0]
  if (!file) return
  replacement.value!.value = ''
  if (!confirm('用 ' + file.name + ' 替换这篇文献？相关证据和章节需重新生成。')) return
  const pid = replacing.value
  const saved = await props.save('更新文献版本', () => api.upload(id,file,pid))
  if (saved) select('',pid)
}
function download(format: string) {
  downloads.value!.open = false
  props.save('导出 ' + format.toUpperCase(), () => api.download(id, format))
}
async function revise(cid: string, text: string, insight = false) {
  const saved = await props.save('保存并核验引用', () => insight ? api.editInsight(id,cid,text) : api.edit(id,cid,text))
  await nextTick()
  return saved
}
function reread(cid:string) {
  return props.save('正在本地复核单句及原始引文', () => api.reread(id,cid))
}
</script>

<template>
  <main class="desk">
    <div class="project-strip">
      <a href="#" class="back"><ArrowLeft/>全部项目</a>
      <h1 :title="project.title">{{ project.title }}</h1>
      <span class="tag" :class="project.status" data-testid="status"><LoaderCircle v-if="active" class="spin"/>{{ states[project.status] }}</span>
      <div class="row controls">
        <button class="mobile" @click="panel='left'" aria-label="显示计划"><PanelLeft/></button>
        <button class="mobile" @click="panel='right'" aria-label="显示证据"><PanelRight/></button>
        <ReaderPicker :locked="locked" @add="doc => addReader(doc.id)"/>
        <button class="secondary" :disabled="locked" @click="input?.click()"><FilePlus2/>补充 PDF</button>
        <input type="file" ref="input" hidden accept="application/pdf,.pdf" multiple @change="upload"/>
        <input type="file" ref="replacement" hidden accept="application/pdf,.pdf" aria-label="替换 PDF" @change="replace"/>
        <details class="downloads" ref="downloads" v-if="project.sections.length && project.status==='completed'" @keydown.esc="downloads!.open=false">
          <summary class="primary"><Download/>导出<ChevronDown/></summary>
          <div class="option-body">
            <button v-for="ext in ['md','pdf','docx','csv']" :key="ext" @click="download(ext)" :disabled="busy">{{ ext === 'md' ? 'Markdown' : ext.toUpperCase() }}</button>
          </div>
        </details>
      </div>
    </div>
    <div v-if="panel" class="shade" @click="panel=''"/>
    <div class="columns">
      <aside class="planner" :class="{ expanded: panel==='left' }">
        <div class="head"><h2><BookOpen/>研究范围</h2><button class="mobile" aria-label="收起计划" @click="panel=''"><X/></button></div>
        <fieldset :disabled="locked">
          <textarea rows="4" maxlength="512" v-model="topic" aria-label="继续提问或修改范围"/>
          <Scope v-model="options" :enhancement="enhancement"/>
          <label v-if="project.sections.length" class="full"><input type="checkbox" v-model="full"/>全量重新生成</label>
        </fieldset>
        <div class="row controls">
          <button v-if="!isLocked(project.status)" class="primary" :disabled="!valid || busy" @click="run()">
            <Play/>{{ project.sections.length ? (full ? '重新研究' : '更新研究') : '运行研究' }}
          </button>
          <button v-if="active" class="secondary" :disabled="project.status==='pausing' || busy" @click="control('pause')"><Pause/>暂停</button>
          <button v-if="project.status==='paused'" class="primary" :disabled="busy" @click="control('resume')"><Play/>继续</button>
          <button v-if="isLocked(project.status)" class="secondary" :disabled="busy" @click="control('cancel')"><Square/>取消</button>
          <button v-if="project.status==='failed'" class="secondary" :disabled="busy" @click="control('retry')"><RotateCw/>重试</button>
        </div>
        <small v-if="!valid && !locked">请补充文献，或开启联网并选择来源。</small>
        <div class="divider"/>
        <h2><ListChecks/>任务计划</h2>
        <ol class="plan" v-if="project.plan.length"><li v-for="(task,i) in project.plan" :key="i">{{ task }}</li></ol>
        <small v-else>运行后显示计划。</small>
        <div class="divider"/>
        <div class="head"><h2><Activity/>执行记录</h2><button class="text" @click="go('trace')">全部</button></div>
        <div v-if="active && project.active_node" class="step current">
          <LoaderCircle class="spin"/><strong>{{ nodeName(project.active_node) }}</strong><small>执行中</small>
        </div>
        <div v-for="(item,i) in runTrace.slice(-6).reverse()" :key="i" class="step">
          <i/><strong :title="item.node">{{ nodeName(item.node) }}</strong><small>{{ (item.ms / 1000).toFixed(2) }} s</small>
        </div>
        <small v-if="!runTrace.length">暂无节点记录</small>
        <small v-if="project.budget" class="usage">工具 {{ project.budget.calls }}/{{ project.budget.max_calls }} · 重试 {{ project.budget.retries }}<br/>
          Tokens {{ project.budget.tokens }}/{{ project.budget.max_tokens }}</small>
      </aside>

      <section class="middle">
        <nav class="tabs">
          <button v-for="[name,title,icon] in tabs" :key="name" :aria-pressed="tab===name" @click="go(name)">
            <component :is="icon"/>{{ title }}
          </button>
        </nav>
        <div class="content" ref="center">
          <div class="warn" v-if="project.error" role="alert">{{ project.error }}</div>
          <details v-if="project.warnings.length" class="warn">
            <summary>运行提示 · {{ project.warnings.length }}</summary>
            <p v-for="(warning, i) in project.warnings" :key="i">{{ warning }}</p>
          </details>
          <p v-if="active" class="activity"><LoaderCircle class="spin"/>{{ project.sections.length ? '正在更新研究，下方保留上次报告。' : '任务运行中，可关闭页面后继续查看。' }}</p>
          <small v-if="project.sections.length" class="eyebrow">{{ project.papers.length }} 篇文献　/　{{ project.evidence.length }} 条证据　/　{{ dateTime(project.updated_at) }}</small>
          <Report v-if="tab==='report'" :project="project" :locked="locked" :focus="focus" :revise="revise" :reread="reread" @select="select" @run="run" @charts="go('charts')" @compare="go('compare')" @pdf="(p,e) => pdf={paper:p,evidence:e}"/>
          <Visualization v-else-if="tab==='graph' || tab==='charts'" :project="project" :view="tab" @select="select" @pdf="(p,e) => pdf={paper:p,evidence:e}"/>
          <Records v-else :project="project" :focus="focus" :view="tab" @select="select" @topic="topic=$event;panel='left'"/>
        </div>
      </section>

      <div class="inspector" :class="{ expanded: panel==='right' }">
        <Inspector :project="project" :locked="locked" :focus="focus" :paper="paper" :selection="selection"
          @select="select" @close="panel=''" @pdf="(p,e) => pdf={paper:p,evidence:e}" @remove="remove"
          @replace="replacing=$event;replacement?.click()"/>
      </div>
    </div>
    <PdfDialog v-if="pdf" :project-id="id" :paper="pdf.paper" :evidence="pdf.evidence" @close="pdf=undefined"/>
  </main>
</template>
