"""Day 12 任务脚本：三种分块器对比 + 上下文化实验。

任务 1 · 写三种分块器（在 code/week03/mini_rag/chunking.py 中实现）
任务 2 · 切真实文档（data/kb/docs.jsonl），统计对比表
任务 3 · 上下文化实验：A 组只嵌正文，B 组嵌 标题 + section + 正文
"""
from __future__ import annotations

import json
import random
import sys
from collections import Counter
from pathlib import Path

project_root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(project_root))

from code.week03.mini_rag.chunking import (
    Chunk,
    chunk_by_heading,
    chunk_fixed,
    chunk_recursive,
)
from code.week03.mini_rag.embeddings import get_embed_fn
from code.week03.mini_rag.similarity import top_k

DATA_PATH = project_root / "data" / "kb" / "docs.jsonl"


# ---------------------------------------------------------------------------
# 任务 1 · 三种分块器单元自检
# ---------------------------------------------------------------------------

def _self_test() -> None:
    print("=" * 60)
    print("任务 1 · 三种分块器自检（边界条件）")
    print("=" * 60)

    cases = {
        "空串": "",
        "极短文本": "你好。",
        "超长无分隔符": "啊" * 1000,
        "分隔符结尾": "第一段。\n\n第二段。\n\n",
        "连续分隔符": "a\n\n\n\nb",
        "正好 size": "x" * 400,
    }
    fns = {
        "fixed": lambda t: chunk_fixed(t, size=400, overlap=60),
        "recursive": lambda t: chunk_recursive(t, size=400, overlap=60),
        "heading": lambda t: chunk_by_heading(t, max_size=600),
    }
    for name, text in cases.items():
        for fname, fn in fns.items():
            chunks = fn(text)
            # 空串允许产出 0 块；非空输入不允许空块/超长块
            if text:
                assert chunks, f"{name}/{fname}: 非空输入却零块!"
                assert all(c.text.strip() for c in chunks), f"{name}/{fname}: 空块!"
                assert all(len(c.text) <= 600 for c in chunks), f"{name}/{fname}: 超长块!"
        print(f"  ✓ {name:<12} fixed={len(fns['fixed'](text)):>2}  "
              f"recursive={len(fns['recursive'](text)):>2}  "
              f"heading={len(fns['heading'](text)):>2}")

    # 超长无分隔符时 fixed 应强制切成多块，不允许超长
    long_chunks = chunk_fixed("啊" * 1000, size=400, overlap=60)
    assert len(long_chunks) >= 3, "fixed 应把 1000 字切成 >=3 块"
    assert max(len(c.text) for c in long_chunks) <= 400
    print("  ✓ 超长无分隔符：fixed 强制切块且无超长")


# ---------------------------------------------------------------------------
# 任务 2 · 真实文档对比
# ---------------------------------------------------------------------------

def load_docs(path: Path) -> list[dict]:
    docs = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                docs.append(json.loads(line))
    return docs


def _ends_at_boundary(text: str) -> bool:
    """判断块结尾是否在句子边界（。！？；换行 或 文档末尾）。"""
    t = text.rstrip()
    return t.endswith(("。", "！", "？", "；", "\n", ":", "："))


def _boundary_stats(chunks: list[Chunk], sample: int = 20) -> tuple[int, int]:
    """抽 sample 块人工看边界是否切断句子，返回 (切断数, 抽样数)。"""
    random.seed(42)
    candidates = [c for c in chunks if len(c.text) > 30]  # 太短的看不出切断
    picked = random.sample(candidates, min(sample, len(candidates)))
    bad = sum(1 for c in picked if not _ends_at_boundary(c.text))
    return bad, len(picked)


def compare_chunkers(docs: list[dict]) -> None:
    print("\n" + "=" * 60)
    print(f"任务 2 · 对比三种分块器（{len(docs)} 篇文档）")
    print("=" * 60)

    strategies = {
        "fixed": lambda content, doc_id: chunk_fixed(content, doc_id=doc_id),
        "recursive": lambda content, doc_id: chunk_recursive(content, doc_id=doc_id),
        "heading": lambda content, doc_id: chunk_by_heading(content, docs=doc_id),
    }

    rows = []
    all_chunks: dict[str, list[Chunk]] = {}
    for name, fn in strategies.items():
        chunks: list[Chunk] = []
        for doc in docs:
            for c in fn(doc["content"], doc["doc_id"]):
                c.metadata["title"] = doc["title"]
                c.metadata["category"] = doc["category"]
                chunks.append(c)
        all_chunks[name] = chunks
        sizes = [len(c.text) for c in chunks]
        bad, sampled = _boundary_stats(chunks)
        rows.append({
            "分块器": name,
            "块数": len(chunks),
            "平均长度": round(sum(sizes) / len(sizes), 1),
            "最长块": max(sizes),
            "空块": sum(1 for s in sizes if s == 0),
            "超长块(>800)": sum(1 for s in sizes if s > 800),
            "切断比例": f"{bad}/{sampled} ({bad / sampled:.0%})" if sampled else "N/A",
        })

    # 打印对比表
    headers = list(rows[0].keys())
    widths = [max(len(str(r[h])) for r in rows + [{h: h}]) for h in headers]
    header_line = " | ".join(h.ljust(w) for h, w in zip(headers, widths))
    print("\n" + header_line)
    print("-" * len(header_line))
    for r in rows:
        print(" | ".join(str(r[h]).ljust(w) for h, w in zip(headers, widths)))

    # 边界质量抽查示例（从 fixed 和 recursive 各抽 3 个切断案例）
    print("\n--- 边界切断抽查（recursive 前 3 个非句尾块） ---")
    shown = 0
    for c in all_chunks["recursive"]:
        if shown >= 3:
            break
        if len(c.text) > 30 and not _ends_at_boundary(c.text):
            print(f"  [{c.id}] ...{c.text[-40:]!r}")
            shown += 1
    if shown == 0:
        print("  （抽样内全部在句尾结束，质量不错）")

    # 保存 heading 结果供任务 3 使用
    return all_chunks


# ---------------------------------------------------------------------------
# 任务 3 · 上下文化实验
# ---------------------------------------------------------------------------

QUESTIONS = [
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
]

# 每个问题对应的预期应命中的 doc_id（用于判定 top-5 是否命中）
QUESTION_TARGET = {
    "春节活动什么时候结束？": "activity_2026_spring",
    "退款多久能到账？": "faq_refund",
    "什么条件可以申请退款？": "faq_refund",
    "服务器故障怎么补偿？": "compensation_standard",
    "活动奖励在哪里领取？": "activity_2026_spring",
    "组队玩法需要几个人？": "activity_2026_spring",
    "违规使用外挂会有什么处罚？": "activity_2026_spring",
    "退款失败了应该怎么办？": "faq_refund",
    "补偿通过什么方式发放？": "compensation_standard",
    "限定皮肤需要多少积分兑换？": "activity_2026_spring",
}


def contextualize_experiment(chunks: list[Chunk]) -> None:
    print("\n" + "=" * 60)
    print("任务 3 · 上下文化实验（A: 正文  vs  B: 标题 + section + 正文）")
    print("=" * 60)

    # A 组：只嵌正文
    texts_a = [c.text for c in chunks]
    # B 组：标题 + section + 正文
    texts_b = [
        f"{c.metadata.get('title', '')} {c.metadata.get('section', '')}\n{c.text}".strip()
        for c in chunks
    ]

    embed = get_embed_fn()
    print("  嵌入 A 组（正文）...")
    vecs_a = embed(texts_a)
    print("  嵌入 B 组（标题+section+正文）...")
    vecs_b = embed(texts_b)
    print("  嵌入 10 个问题...")
    q_vecs = embed(QUESTIONS)

    hits_a = hits_b = 0
    for qi, q in enumerate(QUESTIONS):
        target = QUESTION_TARGET[q]
        top_a = top_k(q_vecs[qi], vecs_a, k=5)
        top_b = top_k(q_vecs[qi], vecs_b, k=5)
        hit_a = any(chunks[idx].metadata["doc_id"] == target for idx, _ in top_a)
        hit_b = any(chunks[idx].metadata["doc_id"] == target for idx, _ in top_b)
        hits_a += hit_a
        hits_b += hit_b
        mark = "  " if hit_a == hit_b else ("↑" if hit_b else "↓")
        print(f"  Q{qi + 1:>2} {mark} A={int(hit_a)}  B={int(hit_b)}  {q}")

    n = len(QUESTIONS)
    print(f"\n  top-5 命中率  A(正文)={hits_a}/{n} ({hits_a / n:.0%})  "
          f"B(上下文化)={hits_b}/{n} ({hits_b / n:.0%})")


# ---------------------------------------------------------------------------

if __name__ == "__main__":
    _self_test()

    docs = load_docs(DATA_PATH)
    print(f"\n加载文档: {DATA_PATH.name}  共 {len(docs)} 篇")
    for d in docs:
        print(f"  - {d['doc_id']:<25} {d['title']}")

    all_chunks = compare_chunkers(docs)

    # 任务 3 用 heading 分块器（元数据里有 section，最适合做上下文化）
    contextualize_experiment(all_chunks["heading"])

    print("\n" + "=" * 60)
    print("Day 12 全部任务完成")
    print("=" * 60)
