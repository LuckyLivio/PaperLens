<script setup lang="ts">
import { computed, onMounted, onBeforeUnmount, ref, watch } from 'vue'
import { ChevronLeft, ChevronRight, ExternalLink, LoaderCircle, Minus, Plus, X } from '@lucide/vue'
import { AnnotationMode, getDocument, GlobalWorkerOptions, type PDFDocumentProxy, type RenderTask } from 'pdfjs-dist'
import workerUrl from 'pdfjs-dist/build/pdf.worker.min.mjs?url'
import { api, message, type PdfTarget, type Paper } from './api'

GlobalWorkerOptions.workerSrc = workerUrl
const props = defineProps<{ projectId: string; paper: Paper; evidence?: PdfTarget }>()
defineEmits<{ close: [] }>()
const url = api.pdf(props.projectId, props.paper.id)
const dialog = ref<HTMLDialogElement>()
const canvas = ref<HTMLCanvasElement>()
const viewer = ref<HTMLElement>()
const page = ref(props.evidence?.page || 1)
const total = ref(0)
const zoom = ref(1)
const loading = ref(true)
const error = ref('')
function boxStyle(box?: number[]) {
  if (props.evidence?.page !== page.value || !box || box.length !== 4 ||
    box.some(x => !Number.isFinite(x) || x < 0 || x > 1)) return
  const [x, y, r, b] = box
  if (r <= x || b <= y) return
  return { left: x*100+'%', top: y*100+'%', width: (r-x)*100+'%', height: (b-y)*100+'%' }
}
const location = computed(() => boxStyle(props.evidence?.bbox))
const contexts = computed(() => props.evidence?.contextBoxes?.map(boxStyle).filter(Boolean) ?? [])
const task = getDocument({ url, enableXfa: false, cMapUrl:'/pdf-assets/cmaps/', cMapPacked:true,
  standardFontDataUrl:'/pdf-assets/standard_fonts/', iccUrl:'/pdf-assets/iccs/' })
let pdf: PDFDocumentProxy | undefined
let painting: RenderTask | undefined
let generation = 0
onMounted(async () => {
  dialog.value?.showModal()
  try {
    pdf = await task.promise
    total.value = pdf.numPages
    await render()
  } catch (e) { error.value = message(e); loading.value = false }
})
async function render() {
  if (!pdf || !canvas.value || !viewer.value) return
  const token = ++generation
  painting?.cancel()
  loading.value = true
  error.value = ''
  try {
    const sheet = await pdf.getPage(page.value)
    if (token !== generation) return
    const base = sheet.getViewport({ scale: 1 })
    const width = Math.min(960, viewer.value.clientWidth - 48) * zoom.value
    const scale = Math.min(width / base.width, 2900 / base.height)
    const ratio = Math.min(devicePixelRatio, 2)
    const viewport = sheet.getViewport({ scale: scale * ratio })
    canvas.value.width = viewport.width
    canvas.value.height = viewport.height
    canvas.value.style.width = viewport.width / ratio + 'px'
    painting = sheet.render({ canvas: canvas.value, viewport, annotationMode: AnnotationMode.DISABLE })
    await painting.promise
    const [left, top] = location.value ? props.evidence!.bbox : [0,0]
    const context = props.evidence?.contextBoxes?.length ? Math.min(viewer.value.clientHeight*0.5,290) : 96
    viewer.value.scrollTo(Math.max(0, left * viewport.width / ratio - 56),
      Math.max(0, top * viewport.height / ratio - context))
  } catch (e) {
    if (token === generation) error.value = message(e)
  } finally {
    if (token === generation) loading.value = false
  }
}
watch([page,zoom], render)
onBeforeUnmount(() => { generation++; painting?.cancel(); task.destroy() })
</script>

<template>
  <dialog ref="dialog" aria-label="PDF 原文" @cancel.prevent="$emit('close')">
    <div class="pdf-tools">
      <strong>{{ paper.title }}</strong>
      <button aria-label="上一页" :disabled="page<=1" @click="page--"><ChevronLeft/></button>
      <span>{{ page }} / {{ total || '—' }}</span>
      <button aria-label="下一页" :disabled="page>=total" @click="page++"><ChevronRight/></button>
      <button aria-label="缩小" :disabled="zoom<=0.5" @click="zoom-=0.25"><Minus/></button>
      <button aria-label="放大" :disabled="zoom>=2" @click="zoom+=0.25"><Plus/></button>
      <a :href="url+'#page='+page" target="_blank" rel="noreferrer" aria-label="新窗口打开 PDF"><ExternalLink/></a>
      <button aria-label="关闭原文" @click="$emit('close')"><X/></button>
    </div>
    <div class="viewer" ref="viewer">
      <p v-if="error" class="warn">{{ error }}</p>
      <LoaderCircle v-if="loading" class="spin"/>
      <div class="sheet" :style="{visibility:loading || error ? 'hidden' : 'visible'}">
        <canvas ref="canvas"/>
        <div v-for="(style,i) in contexts" :key="i" class="highlight context-box" :style="style"/>
        <div v-if="location" class="highlight" :style="location" data-testid="highlight"/>
      </div>
    </div>
  </dialog>
</template>
