"""排查"元宵节活动规则"未命中原因。

两个嫌疑点：
1. 日期过滤：activity_2026_lantern 有效期 2026-02-12 ~ 2026-02-26，今天 2026-12-02 已过期，
   build_index 时 filter_effective 会把它滤掉 → 根本不在索引里。
2. 分数显示：verbose 打印的 h.score 是 RRF+重排混合分（~0.15），不是余弦分；
   阈值过滤用的是 metadata["_cosine"]。
"""
from __future__ import annotations

import asyncio
import json
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from code.week04.m2_kb.qa_chain import (
    DEFAULT_KB_PATH,
    DEFAULT_INDEX_DIR,
    KBDoc,
    QAService,
    filter_effective,
    load_kb_docs,
)


def check_date_filter():
    print("=" * 60)
    print("1. 日期过滤检查（今天是 %s）" % date.today())
    print("=" * 60)
    docs = load_kb_docs(DEFAULT_KB_PATH)
    print(f"docs.jsonl 总条数: {len(docs)}")
    lantern = [d for d in docs if "lantern" in d.doc_id or "元宵" in d.title]
    for d in lantern:
        print(f"  {d.doc_id} | {d.title} | 有效期 {d.effective_from} ~ {d.effective_to}")
        print(f"    is_effective(today) = {d.is_effective()}")
    kept = filter_effective(docs)
    kept_ids = {d.doc_id for d in kept}
    print(f"过滤后剩余: {len(kept)} 条")
    for d in lantern:
        print(f"  {d.doc_id} 在索引中? {'是' if d.doc_id in kept_ids else '否（已被过滤）'}")


def check_index_on_disk():
    print("\n" + "=" * 60)
    print("2. 磁盘索引检查（%s）" % DEFAULT_INDEX_DIR)
    print("=" * 60)
    chunks_file = DEFAULT_INDEX_DIR / "chunks.jsonl"
    if not chunks_file.exists():
        # 尝试 bm25 目录
        chunks_file = DEFAULT_INDEX_DIR / "bm25" / "chunks.jsonl"
    if not chunks_file.exists():
        print("  索引文件不存在，请先 --rebuild")
        return
    hit = 0
    total = 0
    for line in chunks_file.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        total += 1
        if "lantern" in line or "元宵" in line:
            hit += 1
    print(f"  索引 chunk 总数: {total}")
    print(f"  含'元宵/lantern'的 chunk 数: {hit}")
    print("  →", "元宵节文档在索引中" if hit else "元宵节文档不在索引中（被日期过滤掉了）")


def check_scores():
    print("\n" + "=" * 60)
    print("3. 实际检索分数检查")
    print("=" * 60)
    service = QAService(index_dir=DEFAULT_INDEX_DIR)
    q = "元宵节活动规则"
    hits = service._hybrid_search([q])
    print(f"  查询: {q!r}  命中 {len(hits)} 条（min_score={service.min_score}）")
    for i, h in enumerate(hits, 1):
        cos = h.chunk.metadata.get("_cosine", 0.0)
        print(f"  [{i}] 混合分={h.score:.4f}  余弦分={cos:.4f}  {h.title} ({h.chunk.metadata.get('doc_id')})")


if __name__ == "__main__":
    check_date_filter()
    check_index_on_disk()
    try:
        check_scores()
    except Exception as e:
        print(f"\n检索检查失败: {e}")
