<script setup lang="ts">
import { computed } from 'vue'
import { ChevronDown } from '@lucide/vue'
import type { StageUsage } from './api'

const props = defineProps<{ stages?:StageUsage[]; expanded?:boolean }>()
const capped = computed(() => props.stages?.filter(s=>s.finish==='length').length ?? 0)
const failed = computed(() => props.stages?.filter(s=>s.finish==='error').length ?? 0)
const reasons: Record<string,string> = { length:'达到上限', stop:'正常', error:'失败' }
</script>

<template>
  <details v-if="stages?.length" class="writer-stages" :open="expanded">
    <summary>
      <ChevronDown/>模型调用 · {{ stages.length }} 次
      <span v-if="capped" class="attention">{{ capped }} 次达到上限</span>
      <span v-if="failed" class="attention">{{ failed }} 次失败</span>
    </summary>
    <div class="table-scroll">
      <table aria-label="增强生成调用明细">
        <thead>
          <tr><th scope="col">步骤</th><th scope="col">输入</th><th scope="col">输出</th>
            <th scope="col">推理</th><th scope="col">终稿</th><th scope="col">耗时</th><th scope="col">结束</th></tr>
        </thead>
        <tbody>
          <tr v-for="(s,i) in stages" :key="i">
            <th scope="row">{{ s.name }}</th>
            <td>{{ s.input }}</td><td>{{ s.output }}</td>
            <td>{{ s.reasoning_tokens ?? '—' }}</td>
            <td :class="{attention:s.final_tokens===0}">{{ s.final_tokens }}</td>
            <td>{{ s.seconds.toFixed(2) }} s</td>
            <td :class="{attention:s.finish!=='stop'}" :title="s.finish">{{ reasons[s.finish] ?? s.finish }}</td>
          </tr>
        </tbody>
      </table>
    </div>
    <small>按 token 计。输出含推理。终稿指本步最终通道文本，可能含结构化标签或未通过核验的内容。横线表示未记录。</small>
  </details>
</template>

<style scoped>
.writer-stages { min-width:0; flex-basis:100%; font-size:12px; margin-block:3px; white-space:normal }
summary { color:var(--accent); flex-wrap:wrap; justify-content:flex-start }
summary svg { transform:rotate(-90deg); width:14px; height:14px }
details[open] summary svg { transform:none }
.attention { color:#8b4d18; font-weight:610 }
.table-scroll { margin:6px 0; max-height:40vh }
table { color:var(--ink); font-size:12px; text-align:right; font-variant-numeric:tabular-nums }
th,td { min-width:auto; padding:6px 8px; white-space:nowrap; font-weight:480 }
th:first-child { text-align:left; max-width:140px; white-space:normal; overflow-wrap:anywhere }
</style>
