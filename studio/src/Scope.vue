<script setup lang="ts">
import { Globe2, HardDrive, SlidersHorizontal } from '@lucide/vue'
import { sourceNames, type Settings } from './api'
const settings = defineModel<Settings>({ required: true })
</script>

<template>
  <section class="scope">
    <div class="row">
      <label class="switch"><input type="checkbox" v-model="settings.online"/>
        <Globe2 v-if="settings.online"/><HardDrive v-else/>联网检索
      </label>
      <details class="options" @keydown.esc="($event.currentTarget as HTMLDetailsElement).open=false">
        <summary><SlidersHorizontal/>{{ settings.ranker === 'paperrank' ? 'PaperRank' : 'BM25' }}{{ settings.adaptive ? ' · 自适应' : '' }}{{ settings.model ? ' · 模型' : '' }}</summary>
        <div class="option-body">
          <label>证据排序
            <select v-model="settings.ranker">
              <option value="paperrank">PaperRank</option><option value="bm25">BM25</option>
            </select>
          </label>
          <label><input type="checkbox" v-model="settings.adaptive"/>自适应检索（实验）</label>
          <label><input type="checkbox" v-model="settings.model"/>本地模型规划</label>
        </div>
      </details>
    </div>
    <div v-if="settings.online" class="providers">
      <label v-for="(name, id) in sourceNames" :key="id">
        <input type="checkbox" :value="id" v-model="settings.sources"/>{{ name }}
      </label>
      <small>将向所选服务发送检索式，请勿输入敏感内容。</small>
    </div>
  </section>
</template>
