<script setup lang="ts">
import { computed, ref, watch } from 'vue'
import { ArrowRight, ArrowUpRight, BookCopy, FileText, FolderClock, FolderPen, LoaderCircle, Paperclip, Search, X } from '@lucide/vue'
import { access, api, dateTime, defaults, message, states, type LibraryItem, type ReaderItem, type Run, type Summary, type Enhancement } from './api'
import Scope from './Scope.vue'
import ReaderPicker from './ReaderPicker.vue'

const props = defineProps<{ list: Summary[]; busy: boolean; enhancement:Enhancement }>()
const emit = defineEmits<{ launch: [Run, File[], string[], string?] }>()
const settings = ref(defaults(props.enhancement))
const files = ref<File[]>([])
const reader = ref<ReaderItem[]>([])
const topic = ref('')
const title = ref('')
const input = ref<HTMLInputElement>()
const term = ref('')
const library = ref<LibraryItem[]>([])
const view = ref<'projects' | 'library'>('projects')
const loading = ref(false)
const error = ref('')
const warning = ref('')
const canRun = computed(() => topic.value.trim() && (settings.value.online ? settings.value.sources.length : files.value.length + reader.value.length))
const projects = computed(() => props.list.filter(p => (p.title + ' ' + p.topic).toLowerCase().includes(term.value.toLowerCase())))
const papers = computed(() => library.value.filter(p => (p.title + ' ' + p.project_title).toLowerCase().includes(term.value.toLowerCase())))

watch(view, async (value) => {
  term.value = ''
  if (value !== 'library') return
  loading.value = true
  error.value = ''
  try { library.value = await api.library() }
  catch (e) { error.value = message(e) }
  finally { loading.value = false }
})
function add(selection: FileList | null) {
  warning.value = ''
  for (const file of Array.from(selection || [])) {
    if (!/\.pdf$/i.test(file.name) || file.size > 48 * 1024 * 1024) warning.value = '请使用 48 MiB 以内的 PDF。'
    else if (!files.value.some(f => f.name === file.name && f.size === file.size && f.lastModified === file.lastModified)) {
      files.value.push(file)
    }
  }
  if (input.value) input.value.value = ''
}
function launch() {
  if (canRun.value && !props.busy) emit('launch', { ...settings.value, topic: topic.value.trim() }, files.value, reader.value.map(d=>d.id), title.value.trim() || undefined)
}
function choose(doc:ReaderItem) {
  warning.value = reader.value.some(d=>d.id===doc.id) ? '已选择这篇文献。' : ''
  if (!warning.value) reader.value.push(doc)
}
</script>

<template>
  <main class="home">
    <section class="hero">
      <svg class="orbits" viewBox="0 0 520 200" fill="none" aria-hidden="true">
        <g transform="translate(292 112) rotate(-15)" stroke="currentColor">
          <ellipse v-for="n in 20" :key="n" rx="191" ry="51" :transform="'rotate(' + n*3 + ')'" stroke-width=".75" opacity=".36"/>
          <circle cx="102" cy="-33" r="4" fill="currentColor"/>
          <circle cx="-116" cy="0" r="5" fill="white"/>
          <circle cx="151" cy="93" r="3" fill="currentColor"/>
        </g>
      </svg>
      <h1>新建研究</h1>
      <p>用中文或英文提问，比较多篇论文，核对结论的适用条件与出处。</p>
    </section>
    <div class="composer" @drop.prevent="add($event.dataTransfer?.files ?? null)" @dragover.prevent>
      <label class="project-name"><FolderPen/><input v-model="title" placeholder="项目名称（选填）" maxlength="240" aria-label="项目名称"/></label>
      <textarea v-model="topic" placeholder="输入研究问题，可指定要比较的方法、数据集或实验条件" aria-label="研究问题" rows="3" maxlength="512" @keydown.ctrl.enter="launch"/>
      <div class="filelist" v-if="files.length || reader.length">
        <button v-for="(doc,i) in reader" :key="doc.id" :disabled="busy" :aria-label="'取消选择 '+doc.name"
          @click="reader.splice(i,1); warning=''">
          <BookCopy/><span>{{ doc.name }} · {{ doc.parser }}</span><X/>
        </button>
        <button v-for="(file, i) in files" :key="i" @click="files.splice(i,1)">
          <FileText/><span>{{ file.name }}</span><X/>
        </button>
      </div>
      <p v-if="warning" class="warn">{{ warning }}</p>
      <div class="compose-controls">
        <input ref="input" hidden type="file" accept="application/pdf,.pdf" multiple @change="add(input!.files)"/>
        <button class="secondary" @click="input?.click()"><Paperclip/>导入 PDF</button>
        <ReaderPicker :locked="busy" creating @add="choose"/>
        <Scope v-model="settings" :enhancement="enhancement"/>
        <button class="primary" :disabled="!canRun || busy" @click="launch">开始研究<ArrowRight/></button>
      </div>
    </div>
    <small class="hint">
      {{ !settings.online ? '本地模式 · 可选择英文 PDF 或复用单篇库中的 MinerU 解析结果。' : !settings.sources.length ? '请至少选择一个文献来源。' : '可同时使用本地 PDF 和公开文献。' }}
    </small>
    <div class="home-tabs">
      <nav>
        <button :aria-pressed="view === 'projects'" @click="view='projects'"><FolderClock/>历史项目 <b>{{ list.length }}</b></button>
        <button :aria-pressed="view === 'library'" @click="view='library'"><BookCopy/>资料库</button>
      </nav>
      <label class="filter"><Search/><input type="search" v-model="term" :placeholder="view === 'library' ? '搜索文献或项目' : '搜索项目'"/></label>
    </div>
    <section v-if="view === 'projects'" class="directory">
      <a v-for="p in projects" :key="p.id" :href="'#project/' + p.id" class="item">
        <span class="file-icon"><FileText/></span>
        <div><strong>{{ p.title }}</strong><small>{{ p.paper_count }} 篇文献 · {{ dateTime(p.updated_at) }}</small></div>
        <span class="tag" :class="p.status">{{ states[p.status] }}</span><ArrowUpRight/>
      </a>
      <div v-if="!projects.length" class="placeholder"><FolderClock/>{{ term ? '没有匹配的项目' : '开始研究后，可以在这里继续上次的任务。' }}</div>
    </section>
    <section v-else class="directory">
      <div v-if="loading" class="placeholder"><LoaderCircle class="spin"/>读取资料库</div>
      <p v-else-if="error" class="warn">{{ error }}</p>
      <div v-else-if="!papers.length" class="placeholder"><BookCopy/>{{ term ? '没有匹配的文献' : '项目中的文献会在这里按所属项目汇总。' }}</div>
      <a v-for="p in papers" :key="p.id + p.project_id" :href="'#project/' + p.project_id" class="item">
        <span class="file-icon"><BookCopy/></span>
        <div><strong>{{ p.title }}</strong><small>{{ p.source }} · {{ p.project_title }}</small></div>
        <span class="tag">{{ access[p.access] }}</span><ArrowUpRight/>
      </a>
    </section>
  </main>
</template>
