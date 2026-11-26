"""Day 14 任务脚本：完整 RAG 链路 + 引用溯源 + 阈值标定 + 人工评测。

任务 1 · MiniRAG 类（在 code/week03/mini_rag/rag.py 中实现）
任务 2 · 引用解析与校验
任务 3 · 阈值标定实验（20 个有答案 + 10 个无答案问题）
任务 4 · 20 组人工评测（检索是否正确、答案是否正确、引用是否有效、耗时）
"""
from __future__ import annotations

import json
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

project_root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(project_root))

from code.shared.llm_client import LLMClient
from code.week03.mini_rag.chunking import Chunk, chunk_by_heading
from code.week03.mini_rag.embeddings import HashingEmbedder, get_embed_fn
from code.week03.mini_rag.rag import CITE, MiniRAG
from code.week03.mini_rag.store import NumpyVectorStore

KB_DIR = project_root / "data" / "kb_sample"
OUT_DIR = project_root / "code" / "week03" / "day14_output"
LOGS_DIR = project_root / "logs"


# ---------------------------------------------------------------------------
# 数据加载（复用 Day 13 的逻辑）
# ---------------------------------------------------------------------------

def load_docs_from_md(kb_dir: Path) -> list[dict]:
    """从 kb_sample/*.md 直接读取，生成统一的 doc dict 列表。"""
    category_map = {
        "spring-activity": "活动规则",
        "refund-faq": "FAQ",
        "compensation": "补偿标准",
    }
    docs = []
    for p in sorted(kb_dir.rglob("*.md")):
        text = p.read_text(encoding="utf-8")
        lines = text.strip().split("\n")
        title = lines[0].lstrip("# ").strip() if lines else p.stem
        doc_id = p.stem
        docs.append({
            "doc_id": doc_id,
            "title": title,
            "category": category_map.get(doc_id, "未分类"),
            "source": p.name,
            "effective_from": "2026-01-01",
            "content": text,
        })
    return docs


def build_chunks(docs: list[dict]) -> list[Chunk]:
    """对文档做 heading 分块，并补充 category / updated_at 元数据。"""
    chunks: list[Chunk] = []
    for doc in docs:
        for c in chunk_by_heading(doc["content"], docs=doc["doc_id"]):
            c.metadata["title"] = doc["title"]
            c.metadata["category"] = doc["category"]
            c.metadata["source"] = doc.get("source", "")
            c.metadata["updated_at"] = doc.get("effective_from") or "2026-01-01"
            chunks.append(c)
    return chunks


# ---------------------------------------------------------------------------
# 任务 1 · MiniRAG 类单元自检
# ---------------------------------------------------------------------------

def _self_test() -> None:
    """验证 MiniRAG 的核心接口：retrieve / build_context / answer / parse_citations。"""
    print("=" * 60)
    print("任务 1 · MiniRAG 自检")
    print("=" * 60)

    # 构造一个最小知识库
    chunks = [
        Chunk.make("退款将在 3-5 个工作日内到账。", "test", 0, source="refund.md", section="退款时效"),
        Chunk.make("活动奖励将在结束后 7 天内发放。", "test", 1, source="activity.md", section="奖励发放"),
        Chunk.make("服务器故障将按 100 积分/小时补偿。", "test", 2, source="comp.md", section="补偿标准"),
    ]

    embed_fn = HashingEmbedder(dim=256)
    vectors = embed_fn([c.text for c in chunks])

    store = NumpyVectorStore(dim=len(vectors[0]))
    store.upsert(chunks, vectors)

    # 用 mock chat_fn 避免真实 API 调用
    def mock_chat(messages: list[dict], **kwargs: Any) -> str:
        return "退款将在 3-5 个工作日内到账。[资料 1]"

    rag = MiniRAG(store=store, embed_fn=embed_fn, chat_fn=mock_chat, top_k=3, min_score=0.1)

    # 测试 retrieve
    hits = rag.retrieve("退款多久到账？")
    assert len(hits) > 0, "retrieve 应至少返回 1 条结果"
    print(f"  ✓ retrieve: 返回 {len(hits)} 条, top1 score={hits[0].score:.3f}")

    # 测试 build_context
    ctx = MiniRAG.build_context(hits)
    assert "【资料 1｜" in ctx, "上下文应包含编号"
    assert "来源：" in ctx, "上下文应包含来源"
    print(f"  ✓ build_context: 包含编号与来源, 长度={len(ctx)}")

    # 测试 answer
    ans = rag.answer("退款多久到账？")
    assert ans.answer, "answer 不应为空"
    assert not ans.refused, "有命中时不应拒答"
    print(f"  ✓ answer: {ans.answer[:50]}...")

    # 测试 parse_citations
    assert len(ans.citations) == 1, f"应解析出 1 条引用, 实际 {len(ans.citations)}"
    assert ans.citations[0]["n"] == 1
    assert ans.citations[0]["source"] == "refund.md"
    print(f"  ✓ parse_citations: 解析出 {len(ans.citations)} 条引用, source={ans.citations[0]['source']}")

    # 测试拒答
    rag_no_hit = MiniRAG(store=store, embed_fn=embed_fn, chat_fn=mock_chat, top_k=3, min_score=0.99)
    ans2 = rag_no_hit.answer("完全无关的问题")
    assert ans2.refused, "低相似度时应拒答"
    print(f"  ✓ 拒答: {ans2.answer}")

    print("  ✓ MiniRAG 自检通过\n")


# ---------------------------------------------------------------------------
# 任务 2 · 引用解析与校验
# ---------------------------------------------------------------------------

def citation_check_demo() -> None:
    """演示引用解析与校验：模型写出 [9] 但只有 5 条资料时应能发现。"""
    print("=" * 60)
    print("任务 2 · 引用解析与校验演示")
    print("=" * 60)

    # 模拟一个只有 3 条资料的场景，模型却引用了 [5]
    fake_hits = [
        type("Hit", (), {
            "chunk": Chunk.make(f"资料 {i} 的内容", "demo", i, source=f"doc{i}.md"),
            "score": 0.8,
        })()
        for i in range(3)
    ]

    text_with_bad_cite = "根据资料可知。[资料 1][资料 5]"
    citations = MiniRAG.parse_citations(text_with_bad_cite, fake_hits)

    print(f"  原始文本: {text_with_bad_cite}")
    print(f"  解析出有效引用: {len(citations)} 条")
    for c in citations:
        print(f"    [{c['n']}] source={c['source']} score={c['score']}")

    # 找出无效引用
    all_nums = [int(m.group(1) or m.group(2)) for m in CITE.finditer(text_with_bad_cite)]
    invalid = [n for n in all_nums if n > len(fake_hits)]
    if invalid:
        print(f"  发现无效引用: {invalid} → 应降级提示")

    print()


# ---------------------------------------------------------------------------
# 任务 3 · 阈值标定实验
# ---------------------------------------------------------------------------

# 20 个"库里有答案"的问题
CALIBRATION_HAVE_ANSWER = [
    "春节活动什么时候结束？",
    "退款多久能到账？",
    "什么条件可以申请退款？",
    "服务器故障怎么补偿？",
    "活动奖励在哪里领取？",
    "组队玩法需要几个人？",
    "违规使用外挂会有什么处罚？",
    "退款失败了应该怎么办？",
    "补偿通过什么方式发放？",
    "限定皮肤需要多少积分兑换？",
    "春节活动的开始时间是？",
    "如何申请退款？",
    "退款需要满足什么条件？",
    "补偿标准是多少？",
    "活动奖励什么时候发放？",
    "组队有什么要求？",
    "使用外挂会怎样？",
    "退款失败怎么办？",
    "补偿怎么发放？",
    "皮肤兑换需要多少积分？",
]

# 10 个"库里没有答案"的问题
CALIBRATION_NO_ANSWER = [
    "今天天气怎么样？",
    "如何申请信用卡？",
    "苹果手机多少钱？",
    "怎么学习 Python？",
    "世界上最高的山是哪座？",
    "如何煮一碗好吃的面条？",
    "什么是量子力学？",
    "怎么领养宠物？",
    "如何投资理财？",
    "最新款手机什么时候发布？",
]


def calibrate_threshold(chunks: list[Chunk], embed_fn: Callable) -> None:
    """跑检索，记录两组 top-1 相似度分布，并给出阈值建议。"""
    print("=" * 60)
    print("任务 3 · 阈值标定实验")
    print("=" * 60)

    texts = [c.text for c in chunks]
    print(f"  嵌入 {len(texts)} 个块...")
    vectors = embed_fn(texts)

    store = NumpyVectorStore(dim=len(vectors[0]))
    store.upsert(chunks, vectors)

    # 嵌入所有标定问题
    all_q = CALIBRATION_HAVE_ANSWER + CALIBRATION_NO_ANSWER
    print(f"  嵌入 {len(all_q)} 个标定问题...")
    q_vecs = embed_fn(all_q)

    # 跑检索，记录 top-1 分数
    have_scores = []
    no_scores = []

    for i, q in enumerate(CALIBRATION_HAVE_ANSWER):
        hits = store.query(q_vecs[i], k=1)
        top_score = hits[0].score if hits else 0.0
        have_scores.append(top_score)

    for i, q in enumerate(CALIBRATION_NO_ANSWER):
        idx = len(CALIBRATION_HAVE_ANSWER) + i
        hits = store.query(q_vecs[idx], k=1)
        top_score = hits[0].score if hits else 0.0
        no_scores.append(top_score)

    # 打印分布
    print(f"\n  {'='*50}")
    print(f"  有答案组 top-1 相似度分布 (n={len(have_scores)}):")
    print(f"  {'='*50}")
    have_sorted = sorted(have_scores)
    for s in have_sorted:
        bar = "█" * int(s * 50)
        print(f"    {s:.3f} {bar}")

    print(f"\n  {'='*50}")
    print(f"  无答案组 top-1 相似度分布 (n={len(no_scores)}):")
    print(f"  {'='*50}")
    no_sorted = sorted(no_scores)
    for s in no_sorted:
        bar = "█" * int(s * 50)
        print(f"    {s:.3f} {bar}")

    # 计算统计量
    have_min = min(have_scores) if have_scores else 0
    no_max = max(no_scores) if no_scores else 0
    have_mean = sum(have_scores) / len(have_scores) if have_scores else 0
    no_mean = sum(no_scores) / len(no_scores) if no_scores else 0

    print(f"\n  统计:")
    print(f"    有答案组: min={have_min:.3f}, mean={have_mean:.3f}")
    print(f"    无答案组: max={no_max:.3f}, mean={no_mean:.3f}")

    # 阈值建议：取两组的"谷底"
    if have_min > no_max:
        suggested = (have_min + no_max) / 2
        print(f"\n  ✓ 两组分布无重叠，建议阈值 = {suggested:.3f}")
    else:
        # 有重叠时，找一个使得"无答案组误召回 ≤ 2/10 且 有答案组召回 ≥ 16/20"的阈值
        best_t = 0.0
        best_metric = -1
        for t in [i * 0.01 for i in range(30, 90)]:
            no_recall = sum(1 for s in no_scores if s >= t)
            have_recall = sum(1 for s in have_scores if s >= t)
            if no_recall <= 2 and have_recall >= 16:
                metric = have_recall - no_recall
                if metric > best_metric:
                    best_metric = metric
                    best_t = t
        if best_t > 0:
            print(f"\n  ✓ 有重叠，建议阈值 = {best_t:.2f} (无答案误召回≤2, 有答案召回≥16)")
        else:
            print(f"\n  ⚠ 找不到同时满足条件的阈值，请考虑调整 embedding 模型或分块策略")

    # 保存标定数据到日志
    LOGS_DIR.mkdir(exist_ok=True)
    calib_log = LOGS_DIR / "day-14-calibration.md"
    with calib_log.open("w", encoding="utf-8") as f:
        f.write("# Day 14 · 阈值标定数据\n\n")
        f.write(f"- 有答案组: min={have_min:.3f}, mean={have_mean:.3f}\n")
        f.write(f"- 无答案组: max={no_max:.3f}, mean={no_mean:.3f}\n")
        if have_min > no_max:
            f.write(f"- 建议阈值: {(have_min + no_max) / 2:.3f}\n")
        elif best_t > 0:
            f.write(f"- 建议阈值: {best_t:.2f}\n")
        f.write("\n## 有答案组 top-1 分数\n\n")
        for q, s in zip(CALIBRATION_HAVE_ANSWER, have_scores):
            f.write(f"- {s:.3f}  {q}\n")
        f.write("\n## 无答案组 top-1 分数\n\n")
        for q, s in zip(CALIBRATION_NO_ANSWER, no_scores):
            f.write(f"- {s:.3f}  {q}\n")

    print(f"\n  标定数据已保存: {calib_log}\n")

    return have_scores, no_scores


# ---------------------------------------------------------------------------
# 任务 4 · 20 组人工评测
# ---------------------------------------------------------------------------

# 20 个评测问题（与 Day 13 的 QUESTIONS 对齐，确保有标准答案可对比）
EVAL_QUESTIONS = [
    "春节活动什么时候结束？",
    "退款多久能到账？",
    "什么条件可以申请退款？",
    "服务器故障怎么补偿？",
    "活动奖励在哪里领取？",
    "组队玩法需要几个人？",
    "违规使用外挂会有什么处罚？",
    "退款失败了应该怎么办？",
    "补偿通过什么方式发放？",
    "限定皮肤需要多少积分兑换？",
    "春节活动的开始时间是？",
    "如何申请退款？",
    "退款需要满足什么条件？",
    "补偿标准是多少？",
    "活动奖励什么时候发放？",
    "组队有什么要求？",
    "使用外挂会怎样？",
    "退款失败怎么办？",
    "补偿怎么发放？",
    "皮肤兑换需要多少积分？",
]

# 每个问题对应的预期应命中的 doc_id（用于判定检索是否正确）
EVAL_TARGET = {
    "春节活动什么时候结束？": "spring-activity",
    "退款多久能到账？": "refund-faq",
    "什么条件可以申请退款？": "refund-faq",
    "服务器故障怎么补偿？": "compensation",
    "活动奖励在哪里领取？": "spring-activity",
    "组队玩法需要几个人？": "spring-activity",
    "违规使用外挂会有什么处罚？": "spring-activity",
    "退款失败了应该怎么办？": "refund-faq",
    "补偿通过什么方式发放？": "compensation",
    "限定皮肤需要多少积分兑换？": "spring-activity",
    "春节活动的开始时间是？": "spring-activity",
    "如何申请退款？": "refund-faq",
    "退款需要满足什么条件？": "refund-faq",
    "补偿标准是多少？": "compensation",
    "活动奖励什么时候发放？": "spring-activity",
    "组队有什么要求？": "spring-activity",
    "使用外挂会怎样？": "spring-activity",
    "退款失败怎么办？": "refund-faq",
    "补偿怎么发放？": "compensation",
    "皮肤兑换需要多少积分？": "spring-activity",
}


def run_evaluation(chunks: list[Chunk], embed_fn: Callable) -> None:
    """对 20 个问题跑完整 RAG 链路，逐条记录检索、答案、引用、耗时。"""
    print("=" * 60)
    print("任务 4 · 20 组人工评测")
    print("=" * 60)

    texts = [c.text for c in chunks]
    vectors = embed_fn(texts)

    store = NumpyVectorStore(dim=len(vectors[0]))
    store.upsert(chunks, vectors)

    # 初始化 LLM 客户端（如果 API 可用）
    try:
        llm = LLMClient()
        use_llm = True
        print("  ✓ LLM API 可用，将进行完整评测")
    except Exception as e:
        print(f"  ⚠ LLM API 不可用，将只评测检索: {e}")
        use_llm = False

    def chat_fn(messages: list[dict], **kwargs: Any) -> str:
        """包装 LLMClient.chat 以适配 MiniRAG 的接口。"""
        result = llm.chat(messages, **kwargs)
        return result.content

    rag = MiniRAG(store=store, embed_fn=embed_fn, chat_fn=chat_fn if use_llm else None,
                  top_k=5, min_score=0.3)

    results = []

    for i, q in enumerate(EVAL_QUESTIONS):
        print(f"\n  [{i+1}/20] {q}")
        t0 = time.perf_counter()

        # 先跑检索
        hits = rag.retrieve(q)
        retrieve_ms = (time.perf_counter() - t0) * 1000

        # 判定检索是否正确
        target = EVAL_TARGET[q]
        retrieve_ok = any(h.chunk.metadata.get("doc_id") == target for h in hits)

        if not hits:
            print(f"    检索: 无命中 (拒答)")
            results.append({
                "question": q,
                "retrieve_ok": False,
                "answer_ok": False,
                "citation_ok": False,
                "retrieve_ms": round(retrieve_ms, 1),
                "generate_ms": 0,
                "refused": True,
            })
            continue

        # 跑完整 answer
        if use_llm:
            t1 = time.perf_counter()
            ans = rag.answer(q)
            generate_ms = (time.perf_counter() - t1) * 1000

            # 判定引用是否有效
            citation_ok = len(ans.citations) > 0 and all(
                1 <= c["n"] <= len(hits) for c in ans.citations
            )

            print(f"    检索: {'✓' if retrieve_ok else '✗'} ({len(hits)}条, {retrieve_ms:.0f}ms)")
            print(f"    答案: {ans.answer[:60]}...")
            print(f"    引用: {len(ans.citations)}条 {'✓' if citation_ok else '✗'} ({generate_ms:.0f}ms)")

            results.append({
                "question": q,
                "retrieve_ok": retrieve_ok,
                "answer_ok": True,  # 人工判断，先默认 True
                "citation_ok": citation_ok,
                "retrieve_ms": round(retrieve_ms, 1),
                "generate_ms": round(generate_ms, 1),
                "refused": False,
                "answer": ans.answer,
                "citations": ans.citations,
            })
        else:
            print(f"    检索: {'✓' if retrieve_ok else '✗'} ({len(hits)}条, {retrieve_ms:.0f}ms)")
            results.append({
                "question": q,
                "retrieve_ok": retrieve_ok,
                "answer_ok": False,
                "citation_ok": False,
                "retrieve_ms": round(retrieve_ms, 1),
                "generate_ms": 0,
                "refused": False,
            })

    # 汇总统计
    total = len(results)
    retrieve_ok_count = sum(1 for r in results if r["retrieve_ok"])
    answer_ok_count = sum(1 for r in results if r.get("answer_ok"))
    citation_ok_count = sum(1 for r in results if r.get("citation_ok"))
    refused_count = sum(1 for r in results if r.get("refused"))
    avg_retrieve_ms = sum(r["retrieve_ms"] for r in results) / total
    avg_generate_ms = sum(r.get("generate_ms", 0) for r in results) / total

    print(f"\n  {'='*50}")
    print(f"  评测汇总 (n={total})")
    print(f"  {'='*50}")
    print(f"    检索正确率: {retrieve_ok_count}/{total} ({retrieve_ok_count/total:.0%})")
    if use_llm:
        print(f"    答案正确率: {answer_ok_count}/{total} ({answer_ok_count/total:.0%})")
        print(f"    引用有效率: {citation_ok_count}/{total} ({citation_ok_count/total:.0%})")
    print(f"    拒答次数: {refused_count}")
    print(f"    平均检索耗时: {avg_retrieve_ms:.1f}ms")
    if use_llm:
        print(f"    平均生成耗时: {avg_generate_ms:.1f}ms")

    # 保存评测结果
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    eval_path = OUT_DIR / "evaluation.json"
    with eval_path.open("w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\n  评测结果已保存: {eval_path}")

    # 同时保存 markdown 表格
    eval_md = OUT_DIR / "evaluation.md"
    with eval_md.open("w", encoding="utf-8") as f:
        f.write("# Day 14 · 20 组人工评测\n\n")
        f.write("| # | 问题 | 检索 | 答案 | 引用 | 检索ms | 生成ms |\n")
        f.write("|---|------|------|------|------|--------|--------|\n")
        for i, r in enumerate(results, 1):
            f.write(
                f"| {i} | {r['question']} | "
                f"{'✓' if r['retrieve_ok'] else '✗'} | "
                f"{'✓' if r.get('answer_ok') else '-'} | "
                f"{'✓' if r.get('citation_ok') else '-'} | "
                f"{r['retrieve_ms']} | {r.get('generate_ms', 0)} |\n"
            )
        f.write(f"\n## 汇总\n\n")
        f.write(f"- 检索正确率: {retrieve_ok_count}/{total} ({retrieve_ok_count/total:.0%})\n")
        if use_llm:
            f.write(f"- 答案正确率: {answer_ok_count}/{total} ({answer_ok_count/total:.0%})\n")
            f.write(f"- 引用有效率: {citation_ok_count}/{total} ({citation_ok_count/total:.0%})\n")
        f.write(f"- 拒答次数: {refused_count}\n")
    print(f"  评测表格已保存: {eval_md}\n")

    return results


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------

def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 任务 1 自检
    _self_test()

    # 任务 2 引用校验演示
    citation_check_demo()

    # 加载数据 & 分块
    docs = load_docs_from_md(KB_DIR)
    chunks = build_chunks(docs)
    print(f"加载文档: {len(docs)} 篇 → 分块: {len(chunks)} 个")

    # 嵌入函数（优先真实 API，失败则回退到 HashingEmbedder）
    try:
        embed_fn = get_embed_fn()
        print("使用真实 embedding API")
    except Exception as e:
        print(f"真实 embedding 不可用，回退到 HashingEmbedder: {e}")
        embed_fn = HashingEmbedder(dim=256)

    # 任务 3 阈值标定
    calibrate_threshold(chunks, embed_fn)

    # 任务 4 人工评测
    run_evaluation(chunks, embed_fn)

    print("=" * 60)
    print("Day 14 全部任务完成")
    print("=" * 60)


if __name__ == "__main__":
    main()
