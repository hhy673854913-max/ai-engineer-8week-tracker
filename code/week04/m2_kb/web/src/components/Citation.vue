<template>
  <div class="citation-list" :class="{ open }">
    <h3>检索命中 ({{ hits.length }})</h3>
    <div v-if="!hits.length" class="empty">提问后显示检索到的原文片段</div>
    <div
      v-for="h in hits"
      :key="h.n"
      :id="`cite-${h.n}`"
      class="hit"
      :class="{ active: activeN === h.n }"
      @click="$emit('select', h.n)"
    >
      <div class="hit-head">
        <span class="n">[{{ h.n }}]</span>
        <span class="title">{{ h.title || h.source }}</span>
        <span class="score">{{ h.score.toFixed(3) }}</span>
      </div>
      <div class="snippet">{{ h.snippet }}</div>
    </div>
  </div>
</template>

<script setup lang="ts">
import type { Hit } from "../api"

defineProps<{
  hits: Hit[]
  activeN: number | null
  open: boolean
}>()

defineEmits<{ select: [n: number] }>()
</script>

<style scoped>
.citation-list {
  width: 340px;
  flex-shrink: 0;
  border-left: 1px solid #e5e5e5;
  padding: 16px;
  overflow-y: auto;
  background: #fafafa;
}
.citation-list h3 {
  margin: 0 0 12px;
  font-size: 14px;
  color: #666;
}
.empty {
  color: #999;
  font-size: 13px;
  padding: 24px 0;
  text-align: center;
}
.hit {
  padding: 10px 12px;
  margin-bottom: 8px;
  border: 1px solid #e5e5e5;
  border-radius: 8px;
  background: #fff;
  cursor: pointer;
  transition: all 0.15s;
}
.hit:hover,
.hit.active {
  border-color: #4f7cff;
  box-shadow: 0 2px 8px rgba(79, 124, 255, 0.12);
}
.hit-head {
  display: flex;
  align-items: center;
  gap: 6px;
  margin-bottom: 6px;
  font-size: 13px;
}
.n {
  color: #4f7cff;
  font-weight: 600;
}
.title {
  flex: 1;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
  color: #333;
}
.score {
  font-size: 11px;
  color: #999;
  font-family: monospace;
}
.snippet {
  font-size: 12px;
  color: #555;
  line-height: 1.5;
  display: -webkit-box;
  -webkit-line-clamp: 3;
  -webkit-box-orient: vertical;
  overflow: hidden;
}

/* 移动端：抽屉式 */
@media (max-width: 768px) {
  .citation-list {
    position: fixed;
    right: -100%;
    top: 0;
    bottom: 0;
    width: 85vw;
    z-index: 20;
    transition: right 0.25s;
    box-shadow: -2px 0 12px rgba(0, 0, 0, 0.1);
  }
  .citation-list.open {
    right: 0;
  }
}
</style>
