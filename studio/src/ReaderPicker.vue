<script setup lang="ts">
import { computed, ref } from 'vue'
import { LibraryBig, LoaderCircle, Plus, Search, X } from '@lucide/vue'
import { api, message, type ReaderItem } from './api'

defineProps<{ locked:boolean; creating?:boolean }>()
const emit = defineEmits<{ add:[doc:ReaderItem] }>()
const picker = ref<HTMLDialogElement>()
const rows = ref<ReaderItem[]>([])
const term = ref('')
const loading = ref(false)
const error = ref('')
const choices = computed(() => {
  const query = term.value.trim().toLowerCase()
  return rows.value.filter(p => p.id.startsWith(query) || p.name.toLowerCase().includes(query))
})

async function open() {
  if (loading.value) return
  term.value = ''
  error.value = ''
  loading.value = true
  if (!picker.value?.open) picker.value?.showModal()
  try { rows.value = await api.reader() }
  catch (e) { error.value = message(e) }
  finally { loading.value = false }
}
function add(doc:ReaderItem) {
  picker.value?.close()
  emit('add',doc)
}
</script>

<template>
  <button class="text reader-open" title="从单篇库添加" aria-label="从单篇库添加" :disabled="locked || loading" @click="open">
    <LibraryBig/><span>从单篇库添加</span>
  </button>
  <dialog ref="picker" class="reader-picker" aria-label="从单篇库添加">
    <div class="head">
      <h2><LibraryBig/>从单篇库添加</h2>
      <button aria-label="关闭单篇库" @click="picker?.close()"><X/></button>
    </div>
    <p class="hint">仅显示已完成 MinerU 解析的 PDF。{{ creating ? '选择后点击开始研究即可导入。' : '添加后可手动更新研究。' }}</p>
    <label class="filter"><Search/><input type="search" autofocus v-model="term" placeholder="筛选单篇库文献" aria-label="筛选单篇库文献"/></label>
    <div class="results">
      <div v-if="loading" class="placeholder" role="status"><LoaderCircle class="spin"/>读取单篇库中</div>
      <div v-else-if="error" class="warn" role="alert">{{ error }} <button class="text" @click="open">重试</button></div>
      <div v-else-if="!rows.length" class="placeholder">暂无已解析的文献。<a href="/" class="text" target="_blank" rel="noreferrer">前往单篇阅读</a></div>
      <div v-else-if="!choices.length" class="placeholder">没有匹配的文献</div>
      <div v-for="doc in choices" v-else class="head entry" :key="doc.id">
        <div><strong>{{ doc.name }}</strong><small>{{ doc.parser }} · {{ doc.pages }} 页 · {{ doc.id.slice(0,8) }}</small></div>
        <button class="secondary" :disabled="locked" :aria-label="'添加 '+doc.name" @click="add(doc)"><Plus/>添加</button>
      </div>
    </div>
  </dialog>
</template>

<style scoped>
.reader-picker { width:min(480px,94vw); height:fit-content; max-height:80dvh; padding:20px; background:white }
.results { margin-top:14px; overflow:auto }
.entry { padding:12px 0; border-top:1px solid var(--line); font-size:13px; overflow-wrap:anywhere }
.entry small { margin-top:3px }
.reader-open { min-height:28px; font-size:13px; padding-inline:4px }
.compose-controls .reader-open { min-height:37px }
@media(max-width:700px) {
  .project-strip .reader-open span { display:none }
  .reader-open svg.lucide { width:17px; height:17px }
}
</style>
