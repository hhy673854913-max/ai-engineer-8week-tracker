"""Day 15 任务脚本：BM25 手写 + RRF 融合 + 规则重排 + 评测对比。

任务 1 · 手写 BM25，验证专名查询 BM25 强于向量
任务 2 · RRF 融合向量与 BM25 排名
任务 3 · 规则重排（零成本）+ 可选交叉编码器重排
任务 4 · 四组对比评测：纯向量 / 纯 BM25 / RRF / RRF + 重排

用法：
    python day15_task.py
"""
from __future__ import annotations

import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Sequence

# 让脚本能 import code.week03.mini_rag
project_root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(project_root))

from code.week03.mini_rag.bm25 import BM25, tokenize
from code.week03.mini_rag.chunking import Chunk, chunk_by_heading
from code.week03.mini_rag.embeddings import HashingEmbedder, get_embed_fn
from code.week03.mini_rag.evaluate import hit_at_k, mrr, recall_at_k
from code.week03.mini_rag.hybrid import rrf, rule_rerank
from code.week03.mini_rag.store import NumpyVectorStore, SearchHit

KB_DIR = project_root / "data" / "kb_sample"
OUT_DIR = project_root / "code" / "week03" / "day15_output"
LOGS_DIR = project_root / "logs"


# ---------------------------------------------------------------------------
# 数据加载（复用 Day 14 的逻辑）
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
# 任务 1 · 手写 BM25 验证
# ---------------------------------------------------------------------------

def task1_bm25_demo(chunks: list[Chunk], embed_fn: Callable) -> dict[str, Any]:
    """对比 BM25 与向量检索在专名查询上的表现差异。"""
    print("=" * 60)
    print("任务 1 · BM25 手写与验证")
    print("=" * 60)

    # 建立 BM25 索引
    bm25 = BM25(k1=1.5, b=0.75).add([c.text for c in chunks])
    print(f"  BM25 索引: {len(bm25.docs)} 文档, avgdl={bm25.avgdl:.1f}")

    # 建立向量索引
    texts = [c.text for c in chunks]
    vectors = embed_fn(texts)
    store = NumpyVectorStore(dim=len(vectors[0]))
    store.upsert(chunks, vectors)

    # 专名查询（BM25 应明显强于向量）
    special_queries = [
        "SPRING2026",
        "SPRING2026 兑换码",
        "refund-faq",
        "补偿标准",
    ]

    # 普通查询（向量应不差于 BM25）
    normal_queries = [
        "退款多久到账",
        "活动奖励在哪领",
        "服务器故障怎么办",
    ]

    results = {"special": [], "normal": []}

    def _compare(q: str, category: str) -> None:
        # BM25
        bm25_hits = bm25.search(q, k=5)
        bm25_top = bm25_hits[0] if bm25_hits else (-1, 0.0)
        bm25_doc = chunks[bm25_top[0]].metadata.get("doc_id", "?") if bm25_top[0] >= 0 else "?"

        # 向量
        q_vec = embed_fn([q])[0]
        vec_hits = store.query(q_vec, k=5)
        vec_top = vec_hits[0] if vec_hits else None
        vec_doc = vec_top.chunk.metadata.get("doc_id", "?") if vec_top else "?"

        row = {
            "query": q,
            "bm25_top_doc": bm25_doc,
            "bm25_top_score": round(bm25_top[1], 4),
            "vector_top_doc": vec_doc,
            "vector_top_score": round(vec_top.score, 4) if vec_top else 0.0,
            "bm25_wins": bm25_doc != vec_doc,
        }
        results[category].append(row)
        print(f"  [{category}] {q}")
        print(f"    BM25  top1: {bm25_doc} (score={bm25_top[1]:.3f})")
        print(f"    向量  top1: {vec_doc} (score={vec_top.score if vec_top else 0:.3f})")
        if bm25_doc != vec_doc:
            print(f"    → 两者结果不同（BM25 在专名上更可靠）")

    print("\n  --- 专名查询（BM25 应更强）---")
    for q in special_queries:
        _compare(q, "special")

    print("\n  --- 普通查询（向量应不差）---")
    for q in normal_queries:
        _compare(q, "normal")

    print()
    return results


# ---------------------------------------------------------------------------
# 任务 2 · RRF 融合验证
# ---------------------------------------------------------------------------

def task2_rrf_demo(chunks: list[Chunk], embed_fn: Callable) -> None:
    """演示 RRF 融合：向量排名 + BM25 排名 → 融合排名。"""
    print("=" * 60)
    print("任务 2 · RRF 融合演示")
    print("=" * 60)

    # 建立两路索引
    texts = [c.text for c in chunks]
    vectors = embed_fn(texts)
    store = NumpyVectorStore(dim=len(vectors[0]))
    store.upsert(chunks, vectors)
    bm25 = BM25().add(texts)

    # 一个同时适合向量和 BM25 的查询
    query = "SPRING2026 兑换码在哪输入"
    print(f"  查询: {query}")

    # 向量排名
    q_vec = embed_fn([query])[0]
    vec_hits = store.query(q_vec, k=10)
    id_to_index = {c.id: i for i, c in enumerate(chunks)}
    vector_ranking = [id_to_index[h.chunk.id] for h in vec_hits if h.chunk.id in id_to_index]

    # BM25 排名
    bm25_hits = bm25.search(query, k=10)
    bm25_ranking = [i for i, _ in bm25_hits]

    # RRF 融合
    fused = rrf([vector_ranking, bm25_ranking], k=60)

    print(f"\n  向量 top5: {[chunks[i].metadata.get('doc_id', '?') for i in vector_ranking[:5]]}")
    print(f"  BM25 top5: {[chunks[i].metadata.get('doc_id', '?') for i in bm25_ranking[:5]]}")
    print(f"  RRF  top5: {[chunks[i].metadata.get('doc_id', '?') for i, _ in fused[:5]]}")

    # 展示 RRF 分数
    print(f"\n  RRF 分数明细:")
    for doc_id, score in fused[:5]:
        chunk = chunks[doc_id]
        print(f"    {chunk.metadata.get('doc_id', '?')}: RRF={score:.4f}")

    print()


# ---------------------------------------------------------------------------
# 任务 3 · 规则重排
# ---------------------------------------------------------------------------

def task3_rerank_demo(chunks: list[Chunk], embed_fn: Callable) -> None:
    """演示规则重排：时间新鲜度 + 标题命中。"""
    print("=" * 60)
    print("任务 3 · 规则重排演示")
    print("=" * 60)

    texts = [c.text for c in chunks]
    vectors = embed_fn(texts)
    store = NumpyVectorStore(dim=len(vectors[0]))
    store.upsert(chunks, vectors)

    query = "退款多久到账"
    q_vec = embed_fn([query])[0]
    hits = store.query(q_vec, k=5)

    print(f"  查询: {query}")
    print(f"  重排前:")
    for i, h in enumerate(hits, 1):
        title = h.chunk.metadata.get("title", "?")
        print(f"    {i}. {title} | score={h.score:.3f} | doc={h.chunk.metadata.get('doc_id')}")

    # 规则重排
    reranked = rule_rerank(hits, query, w_time=0.15, w_title=0.25)

    print(f"\n  重排后 (w_time=0.15, w_title=0.25):")
    for i, h in enumerate(reranked, 1):
        title = h.chunk.metadata.get("title", "?")
        print(f"    {i}. {title} | score={h.score:.3f} | doc={h.chunk.metadata.get('doc_id')}")

    print()


# ---------------------------------------------------------------------------
# 任务 4 · 四组对比评测
# ---------------------------------------------------------------------------

# 20 个评测问题 + 对应 gold doc_id
EVAL_CASES = [
    {"q": "春节活动什么时候结束？", "gold": "spring-activity"},
    {"q": "退款多久能到账？", "gold": "refund-faq"},
    {"q": "什么条件可以申请退款？", "gold": "refund-faq"},
    {"q": "服务器故障怎么补偿？", "gold": "compensation"},
    {"q": "活动奖励在哪里领取？", "gold": "spring-activity"},
    {"q": "组队玩法需要几个人？", "gold": "spring-activity"},
    {"q": "违规使用外挂会有什么处罚？", "gold": "spring-activity"},
    {"q": "退款失败了应该怎么办？", "gold": "refund-faq"},
    {"q": "补偿通过什么方式发放？", "gold": "compensation"},
    {"q": "限定皮肤需要多少积分兑换？", "gold": "spring-activity"},
    {"q": "春节活动的开始时间是？", "gold": "spring-activity"},
    {"q": "如何申请退款？", "gold": "refund-faq"},
    {"q": "退款需要满足什么条件？", "gold": "refund-faq"},
    {"q": "补偿标准是多少？", "gold": "compensation"},
    {"q": "活动奖励什么时候发放？", "gold": "spring-activity"},
    {"q": "组队有什么要求？", "gold": "spring-activity"},
    {"q": "使用外挂会怎样？", "gold": "spring-activity"},
    {"q": "退款失败怎么办？", "gold": "refund-faq"},
    {"q": "补偿怎么发放？", "gold": "compensation"},
    {"q": "皮肤兑换需要多少积分？", "gold": "spring-activity"},
]

# 专名查询（BM25 应明显更强）
SPECIAL_CASES = [
    {"q": "SPRING2026 兑换码", "gold": "spring-activity"},
    {"q": "SPRING2026 在哪输入", "gold": "spring-activity"},
]


def _retrieve_ids(hits: list[SearchHit], k: int) -> list[str]:
    """从 SearchHit 列表提取 doc_id 列表。"""
    return [h.chunk.metadata.get("doc_id", h.chunk.id) for h in hits[:k]]


def run_comparison(chunks: list[Chunk], embed_fn: Callable) -> dict[str, Any]:
    """跑四组对比：纯向量 / 纯 BM25 / RRF / RRF + 规则重排。"""
    print("=" * 60)
    print("任务 4 · 四组对比评测")
    print("=" * 60)

    # 建索引
    texts = [c.text for c in chunks]
    vectors = embed_fn(texts)
    store = NumpyVectorStore(dim=len(vectors[0]))
    store.upsert(chunks, vectors)
    bm25 = BM25().add(texts)
    id_to_index = {c.id: i for i, c in enumerate(chunks)}

    # 合并评测集
    all_cases = EVAL_CASES + SPECIAL_CASES
    k = 5

    def _eval_group(name: str, retrieve_fn: Callable[[str], list[str]]) -> dict[str, float]:
        hits_list = []
        mrr_list = []
        recall_list = []
        for case in all_cases:
            ids = retrieve_fn(case["q"])
            gold = {case["gold"]}
            hits_list.append(hit_at_k(ids, gold, k))
            mrr_list.append(mrr(ids, gold))
            recall_list.append(recall_at_k(ids, gold, k))
        n = len(all_cases)
        result = {
            "hit_rate": round(sum(hits_list) / n, 4),
            "mrr": round(sum(mrr_list) / n, 4),
            "recall": round(sum(recall_list) / n, 4),
        }
        print(f"  {name:20s} | hit@{k}={result['hit_rate']:.2%} | MRR={result['mrr']:.4f} | Recall@{k}={result['recall']:.2%}")
        return result

    print(f"\n  评测集: {len(all_cases)} 个问题 (含 {len(SPECIAL_CASES)} 个专名查询)")
    print(f"  指标: hit@{k} / MRR / Recall@{k}")
    print()

    results = {}

    # 1. 纯向量
    def vector_only(q: str) -> list[str]:
        q_vec = embed_fn([q])[0]
        hits = store.query(q_vec, k=10)
        return _retrieve_ids(hits, k)

    results["vector"] = _eval_group("纯向量", vector_only)

    # 2. 纯 BM25
    def bm25_only(q: str) -> list[str]:
        bm25_hits = bm25.search(q, k=10)
        return [chunks[i].metadata.get("doc_id", chunks[i].id) for i, _ in bm25_hits[:k]]

    results["bm25"] = _eval_group("纯 BM25", bm25_only)

    # 3. RRF 融合
    def rrf_fused(q: str) -> list[str]:
        q_vec = embed_fn([q])[0]
        vec_hits = store.query(q_vec, k=20)
        vector_ranking = [id_to_index[h.chunk.id] for h in vec_hits if h.chunk.id in id_to_index]
        bm25_hits = bm25.search(q, k=20)
        bm25_ranking = [i for i, _ in bm25_hits]
        fused = rrf([vector_ranking, bm25_ranking])
        return [chunks[i].metadata.get("doc_id", chunks[i].id) for i, _ in fused[:k]]

    results["rrf"] = _eval_group("RRF 融合", rrf_fused)

    # 4. RRF + 规则重排
    def rrf_rerank(q: str) -> list[str]:
        q_vec = embed_fn([q])[0]
        vec_hits = store.query(q_vec, k=20)
        vector_ranking = [id_to_index[h.chunk.id] for h in vec_hits if h.chunk.id in id_to_index]
        bm25_hits = bm25.search(q, k=20)
        bm25_ranking = [i for i, _ in bm25_hits]
        fused = rrf([vector_ranking, bm25_ranking])
        # 构造 SearchHit 用于规则重排
        fused_hits = [SearchHit(chunks[i], score) for i, score in fused[:10]]
        reranked = rule_rerank(fused_hits, q, w_time=0.15, w_title=0.25)
        return _retrieve_ids(reranked, k)

    results["rrf_rerank"] = _eval_group("RRF + 规则重排", rrf_rerank)

    # 保存结果
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    LOGS_DIR.mkdir(exist_ok=True)

    # JSON
    json_path = OUT_DIR / "comparison.json"
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    # Markdown 报告
    md_path = OUT_DIR / "comparison.md"
    with md_path.open("w", encoding="utf-8") as f:
        f.write("# Day 15 · 四组检索对比\n\n")
        f.write(f"- 评测集: {len(all_cases)} 个问题 (含 {len(SPECIAL_CASES)} 个专名查询)\n")
        f.write(f"- 指标: hit@{k} / MRR / Recall@{k}\n\n")
        f.write("| 方案 | hit@5 | MRR | Recall@5 |\n")
        f.write("|------|-------|-----|----------|\n")
        for name, r in results.items():
            label = {"vector": "纯向量", "bm25": "纯 BM25", "rrf": "RRF 融合", "rrf_rerank": "RRF + 规则重排"}[name]
            f.write(f"| {label} | {r['hit_rate']:.2%} | {r['mrr']:.4f} | {r['recall']:.2%} |\n")

        # 计算提升
        v = results["vector"]["hit_rate"]
        best = max(results["rrf"]["hit_rate"], results["rrf_rerank"]["hit_rate"])
        if v > 0:
            improvement = (best - v) / v * 100
            f.write(f"\n## 结论\n\n")
            f.write(f"- 纯向量 hit@5 = {v:.2%}\n")
            f.write(f"- 最优方案 hit@5 = {best:.2%}\n")
            f.write(f"- 提升幅度: {improvement:+.1f}%\n")

    # 追加到 logs
    log_path = LOGS_DIR / "day-15.md"
    with log_path.open("a", encoding="utf-8") as f:
        f.write(f"\n## 四组对比结果\n\n")
        f.write(f"| 方案 | hit@5 | MRR | Recall@5 |\n")
        f.write(f"|------|-------|-----|----------|\n")
        for name, r in results.items():
            label = {"vector": "纯向量", "bm25": "纯 BM25", "rrf": "RRF 融合", "rrf_rerank": "RRF + 规则重排"}[name]
            f.write(f"| {label} | {r['hit_rate']:.2%} | {r['mrr']:.4f} | {r['recall']:.2%} |\n")
        f.write(f"\n")

    print(f"\n  结果已保存:")
    print(f"    JSON: {json_path}")
    print(f"    报告: {md_path}")
    print(f"    日志: {log_path}")
    print()

    return results


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------

def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 加载数据
    docs = load_docs_from_md(KB_DIR)
    chunks = build_chunks(docs)
    print(f"加载文档: {len(docs)} 篇 → 分块: {len(chunks)} 个\n")

    # 嵌入函数
    try:
        embed_fn = get_embed_fn()
        print("使用真实 embedding API\n")
    except Exception as e:
        print(f"真实 embedding 不可用，回退到 HashingEmbedder: {e}\n")
        embed_fn = HashingEmbedder(dim=256)

    # 任务 1: BM25 验证
    task1_bm25_demo(chunks, embed_fn)

    # 任务 2: RRF 融合演示
    task2_rrf_demo(chunks, embed_fn)

    # 任务 3: 规则重排演示
    task3_rerank_demo(chunks, embed_fn)

    # 任务 4: 四组对比评测
    run_comparison(chunks, embed_fn)

    print("=" * 60)
    print("Day 15 全部任务完成")
    print("=" * 60)


if __name__ == "__main__":
    main()
