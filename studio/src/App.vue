<script setup lang="ts">
import { onMounted, onBeforeUnmount, ref, watch } from 'vue'
import { ArrowUpRight, BookOpen, FlaskConical, LoaderCircle, Microscope, TriangleAlert, X } from '@lucide/vue'
import Home from './Home.vue'
import Workspace from './Workspace.vue'
import { api, inFlight, message, type Project, type Run, type Summary, type Enhancement } from './api'

function outsideMenu(event: Event) {
  document.querySelectorAll<HTMLDetailsElement>('details.options[open],details.downloads[open]').forEach(menu => {
    if (!menu.contains(event.target as Node)) menu.open = false
  })
}
const project = ref<Project>()
const list = ref<Summary[]>([])
const loading = ref(false)
const busy = ref('')
const error = ref('')
const disconnected = ref(false)
const enhancement = ref<Enhancement>({ available:false, default:false, model:'', info:'' })
let epoch = 0

async function route() {
  const current = ++epoch
  const id = /^#project\/([\w-]+)$/.exec(location.hash)?.[1]
  project.value = undefined
  loading.value = true
  disconnected.value = false
  error.value = ''
  try {
    const capability = api.enhancement().catch(e => ({
      available:false, default:false, model:'', info:'无法读取本地增强配置。'+message(e),
    }))
    const [data, config] = await Promise.all([id ? api.project(id) : api.list(), capability])
    if (epoch !== current) return
    enhancement.value = config
    if (Array.isArray(data)) list.value = data
    else project.value = data
  } catch (e) {
    if (epoch === current) error.value = message(e)
  } finally {
    if (epoch === current) loading.value = false
  }
}
onMounted(() => {
  window.addEventListener('hashchange', route)
  // Closing the inline settings on pointerdown moves the Run button before its click.
  document.addEventListener('click',outsideMenu)
  route()
})
onBeforeUnmount(() => {
  window.removeEventListener('hashchange', route)
  document.removeEventListener('click',outsideMenu)
})

// SSE is an invalidation signal. On reconnect always fetch the canonical snapshot.
watch(() => project.value && inFlight(project.value.status) ? project.value.id : undefined,
  (id, _, onCleanup) => {
    if (!id) return
    const stream = api.events(id)
    let reading = false
    let active = true
    async function refresh() {
      if (reading || busy.value) return
      reading = true
      const start = epoch
      try {
        const data = await api.project(id!)
        if (active && epoch === start && !busy.value) project.value = data
      } catch {
        if (active) disconnected.value = true
      } finally {
        reading = false
      }
    }
    stream.onopen = () => { disconnected.value = false; refresh() }
    stream.onerror = () => { disconnected.value = true }
    stream.onmessage = refresh
    const timer = setInterval(refresh, 3500)
    onCleanup(() => {
      active = false
      disconnected.value = false
      clearInterval(timer)
      stream.close()
    })
  })

async function save(label: string, request: () => Promise<Project | void>) {
  if (busy.value) return
  const current = ++epoch
  busy.value = label
  error.value = ''
  try {
    const result = await request()
    if (result && current === epoch) project.value = result
    return !!result && current === epoch
  } catch (e) {
    if (current === epoch) error.value = message(e)
    return false
  } finally {
    busy.value = ''
  }
}

async function upload(id: string, files: File[]) {
  let last: Project | undefined
  for (const [index, file] of files.entries()) {
    busy.value = '导入 PDF ' + (index + 1) + ' / ' + files.length + ' · ' + file.name
    last = await api.upload(id, file)
    if (project.value?.id === id) project.value = last
  }
  return last
}

function launch(args: Run, files: File[], reader:string[], title?: string) {
  save('正在创建研究项目', async () => {
    const data = await api.create(args.topic,title)
    history.pushState(null, '', '#project/' + data.id)
    project.value = data
    for (const [i,digest] of reader.entries()) {
      busy.value = '导入单篇库文献 ' + (i+1) + ' / ' + reader.length
      const updated = await api.addReader(data.id,digest)
      if (project.value?.id===data.id) project.value = updated
    }
    if (files.length) await upload(data.id, files)
    busy.value = '正在启动任务'
    return api.run(data.id, args)
  })
}
</script>

<template>
  <header class="mast">
    <a href="#" class="brand" aria-label="PaperLens 首页">
      <svg class="mark" viewBox="0 0 34 34" aria-hidden="true">
        <rect fill="currentColor" width="34" height="34" rx="9"/>
        <g stroke="white" fill="none" stroke-width="1.8" stroke-linejoin="round" stroke-linecap="round">
          <path d="M7 12l10-5 10 5-10 5zM7 17l10 5 10-5M7 22l10 5 10-5"/>
        </g>
      </svg>PaperLens <small>Agent 2.6</small>
    </a>
    <nav>
      <a href="#" aria-current="page"><Microscope/>深度研究</a>
      <a href="/"><BookOpen/>单篇阅读<ArrowUpRight class="exit"/></a>
      <a href="/#lab"><FlaskConical/>模型实验室<ArrowUpRight class="exit"/></a>
    </nav>
    <span class="connection" :class="{ offline: disconnected }">
      <i/>{{ disconnected ? '事件流重连中' : '本地工作区' }}
    </span>
  </header>
  <div v-if="busy" class="toast" role="status"><LoaderCircle class="spin"/> {{ busy }}</div>
  <div v-if="error" class="toast fail" role="alert">
    <TriangleAlert/>{{ error }}<button v-if="!project" @click="route">刷新</button>
    <button aria-label="关闭提示" @click="error=''"><X/></button>
  </div>
  <div v-if="loading" class="placeholder"><LoaderCircle class="spin"/>读取项目中</div>
  <Workspace v-else-if="project" :key="project.id" :project="project" :busy="!!busy" :enhancement="enhancement" :save="save" :upload="upload"/>
  <Home v-else :list="list" :busy="!!busy" :enhancement="enhancement" @launch="launch"/>
</template>
