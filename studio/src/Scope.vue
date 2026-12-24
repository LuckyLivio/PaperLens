<script setup lang="ts">
import { Globe2, HardDrive, NotebookPen, SlidersHorizontal } from '@lucide/vue'
import { accuracyProfiles, sourceNames, syncComposer, type Settings, type Enhancement } from './api'
const props = defineProps<{enhancement:Enhancement}>()
const settings = defineModel<Settings>({ required: true })
function syncWritingOptions(changed:'generative'|'review'|'quality'|'matrix'|'strong') {
  const s = settings.value
  if (!s.generative) s.review = s.quality = s.matrix = false
  else if (changed==='review' && s.review) s.quality = s.matrix = false
  else if (changed==='strong' && s.strong) { s.quality = s.matrix = true; s.review = false }
  else if (changed==='matrix' && s.matrix) { s.quality = true; s.review = false }
  else if (changed==='quality') {
    if (s.quality) s.review = false
    else s.matrix = false
  }
  if (!s.matrix) s.strong=false
  syncComposer(s, props.enhancement.composer)
}
</script>

<template>
  <section class="scope">
    <div class="row">
      <label class="switch" title="使用本地模型和已提取的证据生成跨文献综合报告">
        <input type="checkbox" v-model="settings.generative" @change="syncWritingOptions('generative')"/><NotebookPen/>综合写作
      </label>
      <label class="switch review" :class="{ inactive:!settings.generative }"
        title="需开启综合写作。选择 2.1 分项综述会关闭证据矩阵与逐事实核验。按方法、结果与局限分项撰写并核验，将增加 token 用量。">
        <input type="checkbox" v-model="settings.review" :disabled="!settings.generative"
          @change="syncWritingOptions('review')"/>分项综述
      </label>
      <label class="switch" title="证据不足时扩展检索。未开启联网时只使用本项目文献。">
        <input type="checkbox" v-model="settings.adaptive"/>自适应检索
      </label>
      <label class="switch"><input type="checkbox" v-model="settings.online"/>
        <Globe2 v-if="settings.online"/><HardDrive v-else/>联网检索
      </label>
      <details class="options" @keydown.esc="($event.currentTarget as HTMLDetailsElement).open=false">
        <summary><SlidersHorizontal/>{{ settings.ranker === 'paperrank' ? 'PaperRank' : settings.ranker === 'v2b' ? 'V2-B' : 'BM25' }}{{ settings.strong ? ' · 本地增强' : settings.matrix ? ' · 矩阵' : '' }}{{ settings.model ? ' · 模型规划' : '' }}</summary>
        <div class="option-body">
          <label>证据排序
            <select v-model="settings.ranker">
              <option value="paperrank">{{ settings.strong && enhancement.composer==='2.6' ? 'PaperRank 2.6' : 'PaperRank' }}</option>
              <option v-if="settings.strong && enhancement.composer==='2.6'" value="v2b">PaperRank V2-B</option>
              <option value="bm25">BM25</option>
            </select>
          </label>
          <label v-if="settings.strong && enhancement.composer==='2.6'">问答策略
            <select v-model="settings.accuracy_profile">
              <option v-if="settings.accuracy_profile && !(settings.accuracy_profile in accuracyProfiles)"
                :value="settings.accuracy_profile" disabled>历史 · {{ settings.accuracy_profile.split('-').at(-1)?.toUpperCase() }}</option>
              <option v-for="(label, id) in accuracyProfiles" :key="id" :value="id">{{ label }}</option>
            </select>
          </label>
          <label><input type="checkbox" v-model="settings.model"/>本地模型规划</label>
          <label title="需开启综合写作。逐项绑定事实与来源，开启时关闭 2.1 分项综述。取消勾选会同时关闭矩阵。">
            <input type="checkbox" v-model="settings.quality" :disabled="!settings.generative"
              @change="syncWritingOptions('quality')"/>2.2 逐事实核验
          </label>
          <label title="按论文和研究维度核对证据。开启时同时启用逐事实核验并关闭分项综述。取消后沿用 2.2。">
            <input type="checkbox" v-model="settings.matrix" :disabled="!settings.generative"
              @change="syncWritingOptions('matrix')"/>2.3 证据矩阵
          </label>
          <div class="enhancement">
            <label title="按本地增强模型当前配置生成，同时启用证据矩阵和逐事实核验。取消后沿用 2.3。">
              <input type="checkbox" v-model="settings.strong" :disabled="!settings.generative || (!enhancement.available && !settings.strong)"
                @change="syncWritingOptions('strong')"/>本地增强
            </label>
            <small>{{ enhancement.available ? enhancement.model : '暂不可用' }}</small>
            <small v-if="enhancement.info">{{ enhancement.info }}</small>
          </div>
        </div>
      </details>
    </div>
    <small v-if="settings.review">已切换至 2.1 分项综述，按证据分项撰写并独立核验，增加 token 用量。</small>
    <small v-if="settings.adaptive && !settings.online">缺证时仅在本项目内扩大检索。</small>
    <div v-if="settings.online" class="providers">
      <label v-for="(name, id) in sourceNames" :key="id">
        <input type="checkbox" :value="id" v-model="settings.sources"/>{{ name }}
      </label>
      <small>将向所选服务发送检索式，请勿输入敏感内容。</small>
    </div>
  </section>
</template>

<style scoped>
.enhancement { border-top:1px solid var(--line); padding-top:8px; max-width:205px }
.enhancement small { margin-left:20px; white-space:normal; line-height:1.5 }
.scope .option-body { max-height:min(370px,56vh); overflow:auto }
</style>
