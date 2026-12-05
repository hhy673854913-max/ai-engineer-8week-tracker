<template>
  <div class="app">
    <header class="header">
      <h1>M2 知识库问答</h1>
      <span class="tag">引用溯源 · 流式输出</span>
      <button class="toggle-cite" @click="citeOpen = !citeOpen">
        {{ citeOpen ? "收起" : "检索" }} ({{ hits.length }})
      </button>
    </header>

    <main class="main">
      <section class="chat">
        <!-- 空态 -->
        <div v-if="!messages.length" class="empty">
          <p>输入一个问题，例如：</p>
          <div class="examples">
            <button v-for="q in examples" :key="q" @click="question = q; submit()">{{ q }}</button>
          </div>
        </div>

        <!-- 消息列表 -->
        <div v-for="(m, i) in messages" :key="i" class="msg" :class="m.role">
          <div class="bubble">
            <template v-if="m.role === 'assistant'">
              <span v-html="renderAnswer(m)" />
              <span v-if="m.streaming" class="cursor">▍</span>
              <div v-if="m.refused" class="refuse">{{ m.refused }}</div>
            </template>
            <template v-else>{{ m.content }}</template>
          </div>
        </div>

        <!-- 检索骨架 -->
        <div v-if="searching" class="msg assistant">
          <div class="bubble skeleton">
            <div class="line" /><div class="line short" />
            <div class="hint">检索中…</div>
          </div>
        </div>

        <!-- 错误 -->
        <div v-if="error" class="error">
          {{ error }}
          <button @click="submit">重试</button>
        </div>
      </section>

      <Citation
        :hits="hits"
        :active-n="activeN"
        :open="citeOpen"
        @select="onSelectHit"
      />
    </main>

    <footer class="composer">
      <input
        v-model="question"
        :disabled="loading"
        placeholder="输入问题，Enter 发送"
        @keydown.enter="submit"
      />
      <button :disabled="loading || !question.trim()" @click="submit">
        {{ loading ? "思考中…" : "发送" }}
      </button>
    </footer>
  </div>
</template>

<script setup lang="ts">
import { ref, nextTick } from "vue"
import { ask, type Hit, type SseEvent } from "./api"
import Citation from "./components/Citation.vue"

interface Msg {
  role: "user" | "assistant"
  content: string
  streaming?: boolean
  refused?: string
  html?: string
}

const question = ref("")
const messages = ref<Msg[]>([])
const hits = ref<Hit[]>([])
const activeN = ref<number | null>(null)
const citeOpen = ref(false)
const loading = ref(false)
const searching = ref(false)
const error = ref("")

const examples = [
  "春节奖励什么时候发？",
  "年夜饭补贴的标准是多少？",
  "值班三薪怎么算？",
]

/** XSS 防御：先整体转义，再只还原 [n] 为角标（day-20 思考题 2） */
function escapeHtml(s: string): string {
  return s
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;")
}

function renderAnswer(m: Msg): string {
  const escaped = escapeHtml(m.content)
  return escaped.replace(
    /\[(\d+)\]/g,
    (_, n) => `<sup class="cite" data-n="${n}">[${n}]</sup>`,
  )
}

async function submit() {
  const q = question.value.trim()
  if (!q || loading.value) return

  error.value = ""
  question.value = ""
  messages.value.push({ role: "user", content: q })
  const assistant: Msg = { role: "assistant", content: "", streaming: true }
  messages.value.push(assistant)

  loading.value = true
  searching.value = true
  hits.value = []
  activeN.value = null

  try {
    await ask(q, (e: SseEvent) => {
      if (e.type === "hits") {
        hits.value = e.hits
        searching.value = false
      } else if (e.type === "delta") {
        assistant.content += e.text
      } else if (e.type === "done") {
        assistant.streaming = false
      } else if (e.type === "refuse") {
        assistant.streaming = false
        assistant.refused = e.message
      }
    })
  } catch (err: any) {
    if (err?.name !== "AbortError") {
      error.value = "网络错误，请重试"
      assistant.streaming = false
    }
  } finally {
    loading.value = false
    searching.value = false
  }
}

function onSelectHit(n: number) {
  activeN.value = n
  document.getElementById(`cite-${n}`)?.scrollIntoView({ behavior: "smooth", block: "nearest" })
}

// 点击答案里的 [n] 角标 → 打开侧栏并高亮
document.addEventListener("click", (ev) => {
  const el = (ev.target as HTMLElement).closest(".cite") as HTMLElement | null
  if (!el) return
  const n = Number(el.dataset.n)
  citeOpen.value = true
  nextTick(() => onSelectHit(n))
})
</script>

<style>
* { box-sizing: border-box; }
body { margin: 0; font-family: -apple-system, "PingFang SC", "Microsoft YaHei", sans-serif; }

.app {
  display: flex;
  flex-direction: column;
  height: 100vh;
  background: #f5f5f5;
}
.header {
  display: flex;
  align-items: center;
  gap: 12px;
  padding: 12px 20px;
  background: #fff;
  border-bottom: 1px solid #e5e5e5;
}
.header h1 { margin: 0; font-size: 18px; }
.tag { font-size: 12px; color: #999; }
.toggle-cite {
  margin-left: auto;
  padding: 6px 12px;
  border: 1px solid #ddd;
  border-radius: 6px;
  background: #fff;
  cursor: pointer;
}

.main {
  flex: 1;
  display: flex;
  overflow: hidden;
}
.chat {
  flex: 1;
  overflow-y: auto;
  padding: 20px;
}

.empty { text-align: center; color: #999; margin-top: 80px; }
.examples { display: flex; flex-direction: column; gap: 8px; align-items: center; margin-top: 16px; }
.examples button {
  padding: 8px 16px;
  border: 1px solid #ddd;
  border-radius: 16px;
  background: #fff;
  cursor: pointer;
  font-size: 13px;
}
.examples button:hover { border-color: #4f7cff; color: #4f7cff; }

.msg { display: flex; margin-bottom: 12px; }
.msg.user { justify-content: flex-end; }
.bubble {
  max-width: 70%;
  padding: 10px 14px;
  border-radius: 12px;
  line-height: 1.6;
  font-size: 14px;
  white-space: pre-wrap;
  word-break: break-word;
}
.msg.user .bubble { background: #4f7cff; color: #fff; }
.msg.assistant .bubble { background: #fff; border: 1px solid #e5e5e5; }

.cite {
  color: #4f7cff;
  cursor: pointer;
  font-weight: 600;
  padding: 0 1px;
}
.cite:hover { text-decoration: underline; }

.cursor {
  display: inline-block;
  animation: blink 0.8s step-end infinite;
}
@keyframes blink { 50% { opacity: 0; } }

.refuse {
  margin-top: 8px;
  padding: 8px;
  background: #fff7e6;
  border: 1px solid #ffd591;
  border-radius: 6px;
  color: #ad6800;
  font-size: 13px;
}

.skeleton .line {
  height: 12px;
  background: linear-gradient(90deg, #eee 25%, #f5f5f5 50%, #eee 75%);
  background-size: 200% 100%;
  animation: loading 1.2s infinite;
  border-radius: 4px;
  margin-bottom: 8px;
}
.skeleton .line.short { width: 60%; }
.skeleton .hint { font-size: 12px; color: #999; }
@keyframes loading { 0% { background-position: 200% 0; } 100% { background-position: -200% 0; } }

.error {
  text-align: center;
  padding: 12px;
  color: #cf1322;
}
.error button {
  margin-left: 8px;
  padding: 4px 12px;
  border: 1px solid #cf1322;
  background: #fff;
  color: #cf1322;
  border-radius: 4px;
  cursor: pointer;
}

.composer {
  display: flex;
  gap: 8px;
  padding: 12px 20px;
  background: #fff;
  border-top: 1px solid #e5e5e5;
}
.composer input {
  flex: 1;
  padding: 10px 14px;
  border: 1px solid #ddd;
  border-radius: 8px;
  font-size: 14px;
  outline: none;
}
.composer input:focus { border-color: #4f7cff; }
.composer button {
  padding: 0 20px;
  background: #4f7cff;
  color: #fff;
  border: none;
  border-radius: 8px;
  cursor: pointer;
  font-size: 14px;
}
.composer button:disabled { background: #ccc; cursor: not-allowed; }

@media (max-width: 768px) {
  .bubble { max-width: 85%; }
  .header h1 { font-size: 16px; }
}
</style>
