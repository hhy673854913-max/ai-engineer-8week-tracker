/**
 * SSE 客户端：解析 /api/query 的流式响应。
 *
 * 三个坑（day-20 思考题 3）：
 *  1. 跨 chunk 的半截消息 → 用 buf 缓存
 *  2. 多字节字符被切断 → TextDecoder({ stream: true })
 *  3. SSE 以 \n\n 分隔事件，不是 \n
 */

export interface Hit {
  n: number
  score: number
  source: string
  title: string
  snippet: string
}

export interface Citation {
  n: number
  source: string
  score: number
  text: string
}

export type SseEvent =
  | { type: "hits"; hits: Hit[] }
  | { type: "delta"; text: string }
  | { type: "done"; citations: Citation[] }
  | { type: "refuse"; message: string }

export function getSessionId(): string {
  let id = localStorage.getItem("m2_session_id")
  if (!id) {
    id = crypto.randomUUID()
    localStorage.setItem("m2_session_id", id)
  }
  return id
}

export async function ask(
  question: string,
  onEvent: (e: SseEvent) => void,
  signal?: AbortSignal,
): Promise<void> {
  const res = await fetch("/api/query", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ question, session_id: getSessionId() }),
    signal,
  })
  if (!res.ok || !res.body) {
    throw new Error(`HTTP ${res.status}`)
  }

  const reader = res.body.getReader()
  const decoder = new TextDecoder()
  let buf = ""

  while (true) {
    const { done, value } = await reader.read()
    if (done) break
    buf += decoder.decode(value, { stream: true })

    const parts = buf.split("\n\n")
    buf = parts.pop() ?? ""

    for (const p of parts) {
      const line = p.split("\n").find((l) => l.startsWith("data:"))
      if (!line) continue
      try {
        onEvent(JSON.parse(line.slice(5)) as SseEvent)
      } catch {
        // 忽略解析失败的单行
      }
    }
  }
}
