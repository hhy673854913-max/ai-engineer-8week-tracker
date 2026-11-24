"""Day 13 任务脚本：手写 numpy 向量库 + Chroma 入库 + 语义 vs 关键词对照 + 元数据过滤。

任务 1 · 手写 NumpyVectorStore（upsert/query/delete/save/load）
任务 2 · Chroma 入库（批量 embed + upsert + 持久化）
任务 3 · 对照实验：向量检索 vs 关键词检索
任务 4 · 元数据过滤（category / updated_at）
"""
from __future__ import annotations

import json
import sys
import time
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any, Sequence

project_root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(project_root))

from code.week03.mini_rag.chunking import Chunk, chunk_by_heading
from code.week03.mini_rag.embeddings import HashingEmbedder, get_embed_fn

# 直接从 markdown 源文件读取，避免 JSONL 同步风险
KB_DIR = project_root / "data" / "kb_sample"
OUT_DIR = project_root / "code" / "week03" / "day13_output"


# ---------------------------------------------------------------------------
# 数据加载（直接从 markdown 文件）
# ---------------------------------------------------------------------------

def load_docs_from_md(kb_dir: Path) -> list[dict]:
    """从 kb_sample/*.md 直接读取，生成统一的 doc dict 列表。

    元数据从文件名和首行标题推断，避免手动维护 JSONL 的同步风险。
    """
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
        doc_id = p.stem  # 用文件名作为 doc_id，如 "spring-activity"
        docs.append({
            "doc_id": doc_id,
            "title": title,
            "category": category_map.get(doc_id, "未分类"),
            "source": p.name,
            "effective_from": "2026-01-01",  # 默认值，可后续扩展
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
            # updated_at：优先 effective_from，否则用当天日期
            c.metadata["updated_at"] = doc.get("effective_from") or date.today().isoformat()
            chunks.append(c)
    return chunks


# ---------------------------------------------------------------------------
# 任务 1 · 手写 numpy 向量库
# ---------------------------------------------------------------------------

@dataclass
class VectorRecord:
    """向量库中的一条记录，类似 Chunk 是检索的最小单元。"""
    id: str
    vector: list[float]
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class SearchHit:
    id: str
    text: str
    score: float
    metadata: dict[str, Any] = field(default_factory=dict)


class NumpyVectorStore:
    """极简向量库：numpy 矩阵存向量 + list[dict] 存元数据。

    支持 upsert / query(带 where 过滤) / delete / save / load。
    查询逻辑：先按 where 过滤候选行，再矩阵乘算 cosine 排序。
    """

    def __init__(self, dim: int, path: Path | None = None):
        self.dim = dim
        self.path = path
        self._vectors: list[list[float]] = []  # 每个向量是 list[float]，query 时转 numpy
        self._ids: list[str] = []
        self._texts: list[str] = []
        self._metadatas: list[dict[str, Any]] = []

    # ------------------------------------------------------------------
    # 写入
    # ------------------------------------------------------------------

    def upsert(self, records: Sequence[VectorRecord]) -> None:
        """插入或覆盖。同 id 覆盖写。"""
        id_to_idx = {iid: idx for idx, iid in enumerate(self._ids)}
        for rec in records:
            if len(rec.vector) != self.dim:
                raise ValueError(f"维度不匹配: 期望 {self.dim}, 实际 {len(rec.vector)}")
            if rec.id in id_to_idx:
                idx = id_to_idx[rec.id]
                self._vectors[idx] = list(rec.vector)
                self._texts[idx] = rec.text
                self._metadatas[idx] = dict(rec.metadata)
            else:
                id_to_idx[rec.id] = len(self._ids)
                self._ids.append(rec.id)
                self._vectors.append(list(rec.vector))
                self._texts.append(rec.text)
                self._metadatas.append(dict(rec.metadata))

    # ------------------------------------------------------------------
    # 查询
    # ------------------------------------------------------------------

    def _filter_indices(self, where: dict[str, Any] | None) -> list[int]:
        """根据 where 条件过滤出候选行索引。

        支持:
            {"category": "FAQ"}                      # 等值
            {"category": {"$in": ["FAQ", "活动规则"]}}  # 枚举
            {"updated_at": {"$gt": "2026-01-01"}}    # 大于
            {"updated_at": {"$lt": "2026-06-01"}}    # 小于
            {"$and": [{...}, {...}]}                  # 逻辑与
        """
        if not where:
            return list(range(len(self._ids)))

        def match(meta: dict[str, Any], cond: dict[str, Any]) -> bool:
            for key, val in cond.items():
                if key == "$and":
                    if not all(match(meta, c) for c in val):
                        return False
                    continue
                actual = meta.get(key)
                if isinstance(val, dict):
                    for op, op_val in val.items():
                        if op == "$in" and actual not in op_val:
                            return False
                        if op == "$gt" and not (actual is not None and actual > op_val):
                            return False
                        if op == "$lt" and not (actual is not None and actual < op_val):
                            return False
                        if op == "$gte" and not (actual is not None and actual >= op_val):
                            return False
                        if op == "$lte" and not (actual is not None and actual <= op_val):
                            return False
                else:
                    if actual != val:
                        return False
            return True

        return [i for i, meta in enumerate(self._metadatas) if match(meta, where)]

    def query(
        self,
        vector: Sequence[float],
        k: int = 5,
        where: dict[str, Any] | None = None,
    ) -> list[SearchHit]:
        """返回 top-k SearchHit，按 cosine 相似度降序。"""
        import numpy as np

        if len(vector) != self.dim:
            raise ValueError(f"查询维度不匹配: 期望 {self.dim}, 实际 {len(vector)}")

        candidates = self._filter_indices(where)
        if not candidates:
            return []

        q = np.asarray(vector, dtype=np.float32)
        q_norm = np.linalg.norm(q) or 1.0
        q = q / q_norm

        # 取出候选子矩阵
        mat = np.asarray([self._vectors[i] for i in candidates], dtype=np.float32)
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        mat = mat / norms

        # cosine = 归一化后的点积
        scores = mat @ q

        # argsort 降序取 top-k
        top_indices = np.argsort(-scores)[:k]

        hits: list[SearchHit] = []
        for ti in top_indices:
            orig_idx = candidates[int(ti)]
            hits.append(SearchHit(
                id=self._ids[orig_idx],
                text=self._texts[orig_idx],
                score=float(scores[int(ti)]),
                metadata=self._metadatas[orig_idx],
            ))
        return hits

    # ------------------------------------------------------------------
    # 删除
    # ------------------------------------------------------------------

    def delete(
        self,
        ids: Sequence[str] | None = None,
        where: dict[str, Any] | None = None,
    ) -> int:
        """按 ids 或 where 删除，返回删除条数。"""
        if ids is not None:
            id_set = set(ids)
            keep = [i for i, iid in enumerate(self._ids) if iid not in id_set]
        elif where is not None:
            drop = set(self._filter_indices(where))
            keep = [i for i in range(len(self._ids)) if i not in drop]
        else:
            raise ValueError("必须提供 ids 或 where 之一")

        removed = len(self._ids) - len(keep)
        self._vectors = [self._vectors[i] for i in keep]
        self._ids = [self._ids[i] for i in keep]
        self._texts = [self._texts[i] for i in keep]
        self._metadatas = [self._metadatas[i] for i in keep]
        return removed

    # ------------------------------------------------------------------
    # 持久化
    # ------------------------------------------------------------------

    def save(self, path: Path | None = None) -> None:
        """.npz 存向量 + .jsonl 存 id/text/metadata。"""
        import numpy as np  # 延迟导入，避免模块级强依赖 numpy

        # 优先用传入的 path，否则回退到实例自身配置的 self.path
        p = path or self.path
        if p is None:  # 两者都未指定，无法保存
            raise ValueError("未指定保存路径")

        p.parent.mkdir(parents=True, exist_ok=True)  # 确保目录存在，exist_ok=True 不报错
        # 有向量则转成 float32 二维数组；空库时生成 (0, dim) 占位矩阵，保持形状一致
        arr = np.asarray(self._vectors, dtype=np.float32) if self._vectors else np.zeros((0, self.dim), dtype=np.float32)
        # 以压缩格式保存向量，路径后缀替换为 .npz
        np.savez_compressed(p.with_suffix(".npz"), vectors=arr)
        # arr为二维矩阵

        # 向量存`.npz` ，元数据存`.jsonl` ，分开存储，
        # 靠行号/顺序对齐 ，不是存同一个文件里：
        
        # 元数据文件路径，后缀替换为 .jsonl
        meta_path = p.with_suffix(".jsonl")
        with meta_path.open("w", encoding="utf-8") as f:  # 文本模式写入，显式 utf-8 支持中文
            # zip 并行遍历 id / text / metadata，三者按下标一一对应
            for iid, text, meta in zip(self._ids, self._texts, self._metadatas):
                # 每条记录序列化为一个 JSON 对象 + 换行，ensure_ascii=False 保留中文原文
                f.write(json.dumps({"id": iid, "text": text, "metadata": meta}, ensure_ascii=False) + "\n")

    def load(self, path: Path | None = None) -> None:
        """从 .npz + .jsonl 恢复。"""
        import numpy as np

        p = path or self.path
        if p is None:
            raise ValueError("未指定加载路径")

        npz_path = p.with_suffix(".npz")
        meta_path = p.with_suffix(".jsonl")
        if not npz_path.exists() or not meta_path.exists():
            raise FileNotFoundError(f"找不到持久化文件: {npz_path} 或 {meta_path}")

        data = np.load(npz_path)
        arr = data["vectors"]
        self._vectors = arr.tolist()

        self._ids, self._texts, self._metadatas = [], [], []
        with meta_path.open(encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rec = json.loads(line)
                    self._ids.append(rec["id"])
                    self._texts.append(rec["text"])
                    self._metadatas.append(rec["metadata"])

    # ------------------------------------------------------------------
    # 工具
    # ------------------------------------------------------------------

    @property
    def count(self) -> int:
        return len(self._ids)

    def __len__(self) -> int:
        return self.count


# ---------------------------------------------------------------------------
# 任务 2 · Chroma 入库
# ---------------------------------------------------------------------------

def ingest_to_chroma(
    docs_dir: Path,
    collection_name: str = "kb_activity",
    persist_dir: Path | None = None,
    embed_fn=None,
) -> dict:
    """用 Chroma 入库一批 markdown 文档，返回统计信息。"""
    import chromadb

    persist_dir = persist_dir or (OUT_DIR / "chroma_db")
    # `chromadb.PersistentClient` 是 Chroma 向量数据库的持久化客户端 ，
    client = chromadb.PersistentClient(path=str(persist_dir))


#   col = client.get_or_create_collection(
#       name="kb_activity",           # 集合名（必需）	"集合名，相当于数据库里的""表"""
#       metadata={"hnsw:space": "cosine"},  # 可选：集合级配置 	集合级元数据，如 hnsw:space 指定距离度量（cosine/l2/ip）
#       embedding_function=None,      # 可选：默认嵌入函数 若提供，后续 add/query 可自动把文本转成向量
#   )
    col = client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )

    stats = {"docs": 0, "chunks": 0, "skipped": 0}
    for p in sorted(docs_dir.rglob("*.md")):
        text = p.read_text(encoding="utf-8")
        chunks = chunk_by_heading(text, docs=p.stem)
        # 过滤太短块
        chunks = [c for c in chunks if len(c.text.strip()) >= 50]
        if not chunks:
            stats["skipped"] += 1
            continue

        if embed_fn is None:
            embed_fn = get_embed_fn()
        vectors = embed_fn([c.text for c in chunks])

        col.upsert(
            ids=[c.id for c in chunks],
            documents=[c.text for c in chunks],
            embeddings=vectors,
            metadatas=[c.metadata for c in chunks],
        )
        stats["docs"] += 1
        stats["chunks"] += len(chunks)

    return stats


def query_chroma(
    query_text: str,                      # 用户查询文本（自然语言问题）
    collection_name: str = "kb_activity", # 要查询的集合名
    persist_dir: Path | None = None,      # Chroma 持久化目录，None 用默认
    n_results: int = 5,                   # 返回最相似的 top-K 条数
    where: dict | None = None,            # 元数据过滤条件，如 {"type": "qa"}
    embed_fn=None,                        # 自定义 embedding 函数，None 用默认
) -> list[dict]:
    """查询 Chroma 集合，返回 [{id, text, distance, metadata}]。"""
    import chromadb  # 延迟导入

    # 没传目录就用默认输出目录下的 chroma_db
    persist_dir = persist_dir or (OUT_DIR / "chroma_db")
    # 打开持久化客户端（数据已存在，直接读取）
    client = chromadb.PersistentClient(path=str(persist_dir))
    # 获取指定集合（必须已存在，否则报错）
    col = client.get_collection(name=collection_name)

    # 没传 embedding 函数就用项目默认的
    if embed_fn is None:
        embed_fn = get_embed_fn()
    # 把查询文本转成向量；embed_fn 输入是 list，所以包一层 [query_text]
    # 输出是 (1, dim) 的二维数组，取 [0] 得到一维向量
    q_vec = embed_fn([query_text])[0]

    # 组装查询参数，方便条件式添加 where
    kwargs: dict = {
        "query_embeddings": [q_vec],  # 查询向量，Chroma 要求 list 格式
        "n_results": n_results,       # top-K
        "include": ["documents", "metadatas", "distances"],  # 要返回的字段
    }
    if where:  # 有过滤条件才加，None 时不传
        kwargs["where"] = where

    # 执行相似度查询 Chroma 默认就是按距离从小到大排好的 。
    res = col.query(**kwargs)
    hits = []  # 整理成扁平的 dict 列表
    # res 的每个字段都是"列表的列表"：外层=查询条数（这里1），内层=结果条数
    for i in range(len(res["ids"][0])):  # 遍历第 0 个查询的 top-K 结果
        hits.append({
            "id": res["ids"][0][i],           # 命中的文档 id
            "text": res["documents"][0][i],   # 命中的原文
            "distance": res["distances"][0][i],  # 距离（越小越相似）
            "metadata": res["metadatas"][0][i],  # 元数据 dict
        })
    return hits


# ---------------------------------------------------------------------------
# 任务 3 · 对照实验：语义 vs 关键词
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

QUESTION_TARGET = {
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
}


def keyword_search(query: str, chunks: list[Chunk], k: int = 5) -> list[tuple[int, int]]:
    """最笨的关键词匹配：text.lower().count(query)，返回 [(chunk_idx, count)]。"""
    q = query.lower()
    scored = [(i, c.text.lower().count(q)) for i, c in enumerate(chunks)]
    scored = [(i, s) for i, s in scored if s > 0]
    scored.sort(key=lambda x: x[1], reverse=True)
    return scored[:k]


def semantic_vs_keyword(chunks: list[Chunk], embed_fn=None) -> None:
    """同一批问题，对比向量检索和关键词检索的 top-5 命中率。"""
    print("\n" + "=" * 60)
    print("任务 3 · 对照实验：语义检索 vs 关键词检索")
    print("=" * 60)

    if embed_fn is None:
        embed_fn = get_embed_fn()

    texts = [c.text for c in chunks]
    print(f"  嵌入 {len(texts)} 个块...")
    vectors = embed_fn(texts)
    print(f"  嵌入 {len(QUESTIONS)} 个问题...")
    q_vecs = embed_fn(QUESTIONS)

    # 构建 numpy 向量库（复用任务 1 的类）
    store = NumpyVectorStore(dim=len(vectors[0]))
    store.upsert([
        VectorRecord(id=c.id, vector=list(v), text=c.text, metadata=c.metadata)
        for c, v in zip(chunks, vectors)
    ])

    vec_hits = kw_hits = 0
    vec_total = kw_total = 0

    print(f"\n  {'问题':<30} {'向量':>6} {'关键词':>6}")
    print("  " + "-" * 46)
    for qi, q in enumerate(QUESTIONS):
        target = QUESTION_TARGET[q]

        # 向量检索
        vec_results = store.query(q_vecs[qi], k=5)
        vec_hit = any(r.metadata.get("doc_id") == target for r in vec_results)
        vec_total += 1
        vec_hits += vec_hit

        # 关键词检索
        kw_results = keyword_search(q, chunks, k=5)
        kw_hit = any(chunks[idx].metadata.get("doc_id") == target for idx, _ in kw_results)
        kw_total += 1
        kw_hits += kw_hit

        mark = "  " if vec_hit == kw_hit else ("↑" if vec_hit else "↓")
        print(f"  {q:<30} {mark} {int(vec_hit):>4} {int(kw_hit):>6}")

    n = len(QUESTIONS)
    print(f"\n  top-5 命中率:  向量={vec_hits}/{n} ({vec_hits / n:.0%})  关键词={kw_hits}/{n} ({kw_hits / n:.0%})")
    print("  结论: 口语化问题向量更强，专有关键词关键词更强 → 引出 Day 15 混合检索")


# ---------------------------------------------------------------------------
# 任务 4 · 元数据过滤
# ---------------------------------------------------------------------------

def metadata_filter_demo(chunks: list[Chunk], embed_fn=None) -> None:
    """演示 category 过滤 + 最近 90 天过滤，并对比耗时。"""
    print("\n" + "=" * 60)
    print("任务 4 · 元数据过滤实验")
    print("=" * 60)

    if embed_fn is None:
        embed_fn = get_embed_fn()

    texts = [c.text for c in chunks]
    vectors = embed_fn(texts)

    store = NumpyVectorStore(dim=len(vectors[0]))
    store.upsert([
        VectorRecord(id=c.id, vector=list(v), text=c.text, metadata=c.metadata)
        for c, v in zip(chunks, vectors)
    ])

    q_vec = embed_fn(["活动规则相关"])[0]

    filters = [
        ("无过滤", None),
        ("category=活动规则", {"category": "活动规则"}),
        ("category=FAQ", {"category": "FAQ"}),
        ("updated_at >= 2026-01-01", {"updated_at": {"$gte": "2026-01-01"}}),
        ("category=活动规则 AND updated_at>=2026-01-01", {
            "$and": [
                {"category": "活动规则"},
                {"updated_at": {"$gte": "2026-01-01"}},
            ]
        }),
    ]

    print(f"\n  {'过滤条件':<45} {'候选数':>6} {'耗时(ms)':>10}")
    print("  " + "-" * 66)
    for desc, where in filters:
        t0 = time.perf_counter()
        hits = store.query(q_vec, k=5, where=where)
        elapsed = (time.perf_counter() - t0) * 1000
        candidate_count = len(store._filter_indices(where))
        print(f"  {desc:<45} {candidate_count:>6} {elapsed:>9.2f}ms")

    print("\n  --- 过滤示例结果 (category=活动规则) ---")
    hits = store.query(q_vec, k=3, where={"category": "活动规则"})
    for i, h in enumerate(hits, 1):
        print(f"  {i}. [{h.metadata.get('category', '?')}] {h.id}  score={h.score:.3f}")
        print(f"     {h.text[:60]}...")


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------

def _numpy_store_self_test() -> None:
    """任务 1 单元自检。"""
    print("=" * 60)
    print("任务 1 · NumpyVectorStore 自检")
    print("=" * 60)

    store = NumpyVectorStore(dim=4, path=OUT_DIR / "test_store")

    # upsert
    mock_records = [
        VectorRecord(id="a", vector=[1.0, 0.0, 0.0, 0.0], text="苹果是水果", metadata={"category": "水果"}),
        VectorRecord(id="b", vector=[0.0, 1.0, 0.0, 0.0], text="香蕉是水果", metadata={"category": "水果"}),
        VectorRecord(id="c", vector=[0.5, 0.5, 0.0, 0.0], text="水果包括苹果和香蕉", metadata={"category": "综合"}),
    ]
    store.upsert(mock_records)
    assert store.count == 3
    print(f"  ✓ upsert 3 条, count={store.count}")

    # query (无过滤)
    hits = store.query([1.0, 0.0, 0.0, 0.0], k=3)
    assert hits[0].id == "a", f"期望 a, 实际 {hits[0].id}"
    print(f"  ✓ query 无过滤: top1={hits[0].id} score={hits[0].score:.3f}")

    # query (带 where)
    hits = store.query([1.0, 0.0, 0.0, 0.0], k=3, where={"category": "综合"})
    assert len(hits) == 1 and hits[0].id == "c"
    print(f"  ✓ query where category=综合: 命中 {hits[0].id}")

    # upsert 覆盖
    store.upsert([
        VectorRecord(id="a", vector=[0.0, 0.0, 1.0, 0.0], text="修改后的文本", metadata={"category": "修改"}),
    ])
    assert store.count == 3
    hits = store.query([0.0, 0.0, 1.0, 0.0], k=1)
    assert hits[0].id == "a"
    print(f"  ✓ upsert 覆盖: count 不变, 内容已更新")

    # delete by ids
    removed = store.delete(ids=["b"])
    assert removed == 1 and store.count == 2
    print(f"  ✓ delete by ids: 删除 {removed} 条, count={store.count}")

    # delete by where
    store.upsert([
        VectorRecord(id="d", vector=[0.0, 0.0, 0.0, 1.0], text="临时1", metadata={"category": "临时"}),
        VectorRecord(id="e", vector=[1.0, 1.0, 0.0, 0.0], text="临时2", metadata={"category": "临时"}),
    ])
    assert store.count == 4
    removed = store.delete(where={"category": "临时"})
    assert removed == 2 and store.count == 2
    print(f"  ✓ delete by where: 删除 {removed} 条, count={store.count}")

    # save & load
    store.save()
    store2 = NumpyVectorStore(dim=4, path=OUT_DIR / "test_store")
    store2.load()
    assert store2.count == store.count
    # 保存前重新查询，确保对比的是当前状态
    hits_before = store.query([1.0, 0.0, 0.0, 0.0], k=1)
    hits2 = store2.query([1.0, 0.0, 0.0, 0.0], k=1)
    assert hits2[0].id == hits_before[0].id
    print(f"  ✓ save/load: 恢复 {store2.count} 条, 查询结果一致")

    # 清理测试文件
    (OUT_DIR / "test_store.npz").unlink(missing_ok=True)
    (OUT_DIR / "test_store.jsonl").unlink(missing_ok=True)


def _chroma_task(chunks: list[Chunk], embed_fn) -> None:
    """任务 2: 用 Chroma 入库 + 查询。"""
    print("\n" + "=" * 60)
    print("任务 2 · Chroma 入库 + 查询")
    print("=" * 60)

    import chromadb

    persist_dir = OUT_DIR / "chroma_db"
    client = chromadb.PersistentClient(path=str(persist_dir))
    #  `M` 、`ef_construction` 用的是 Chroma 的默认值 ：
    #     参数	默认值	作用
    #   hnsw:M	16	每个节点最多连几个邻居
    #   hnsw:construction_ef	100	建索引时的搜索宽度（找邻居的候选数）
    #   hnsw:search_ef	10（查询时动态调）	查询时的搜索宽度
    #   hnsw:num_threads	CPU 核数	并行建索引
    col = client.get_or_create_collection(
        name="kb_activity",
        metadata={"hnsw:space": "cosine"},
    )

    # upsert 所有块
    texts = [c.text for c in chunks]
    print(f"  嵌入 {len(texts)} 个块...")
    t0 = time.perf_counter()
    vectors = embed_fn(texts)
    embed_time = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    col.upsert(
        ids=[c.id for c in chunks],
        documents=texts,
        embeddings=vectors,
        metadatas=[c.metadata for c in chunks],
    )
    upsert_time = (time.perf_counter() - t0) * 1000
    print(f"  ✓ 嵌入耗时 {embed_time:.0f}ms, upsert 耗时 {upsert_time:.0f}ms")
    print(f"  ✓ Chroma collection 'kb_activity' 共 {col.count()} 条")

    # 查询示例
    queries = ["退款多久到账", "组队玩法需要几个人"]
    for q in queries:
        print(f"\n  --- 查询: {q} ---")
        hits = query_chroma(q, n_results=3, embed_fn=embed_fn)
        for i, h in enumerate(hits, 1):
            print(f"  {i}. id={h['id']}  distance={h['distance']:.4f}")
            print(f"     {h['text'][:60]}...")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 任务 1 自检
    _numpy_store_self_test()

    # 加载数据 & 分块（直接从 markdown 源文件读取）
    docs = load_docs_from_md(KB_DIR)
    chunks = build_chunks(docs)
    print(f"\n加载文档: {len(docs)} 篇 → 分块: {len(chunks)} 个")

    # 嵌入函数（优先真实 API，失败则回退到 HashingEmbedder）
    try:
        embed_fn = get_embed_fn()
        print("使用真实 embedding API")
    except Exception as e:
        print(f"真实 embedding 不可用，回退到 HashingEmbedder: {e}")
        embed_fn = HashingEmbedder(dim=256)

    # 任务 2
    _chroma_task(chunks, embed_fn)

    # 任务 3
    semantic_vs_keyword(chunks, embed_fn)

    # 任务 4
    metadata_filter_demo(chunks, embed_fn)

    print("\n" + "=" * 60)
    print("Day 13 全部任务完成")
    print("=" * 60)


if __name__ == "__main__":
    main()
