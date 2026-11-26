"""Day 14 · 完整 RAG 链路：检索 → 组装上下文 → 生成 → 引用校验。

三个关键设计：
1. 相似度阈值 + 拒答，控制幻觉
2. 上下文带编号与来源，便于引用
3. 生成后校验引用编号，发现无效引用就降级
"""

from __future__ import annotations  # 允许在类型注解中使用尚未定义的类名（延迟求值）

import re  # 正则模块：用于从回答中提取 [资料 n] 引用标记
from dataclasses import dataclass, field  # dataclass：快速定义只存数据的类；field：设置带默认值的字段
from typing import Any, Callable, Sequence  # 类型注解工具：任意类型 / 可调用对象 / 只读序列

from .store import NumpyVectorStore, SearchHit  # 向量库（存取向量并检索）与检索结果的数据结构

# 引用标记正则：匹配 "[资料 2]"（允许中间有空格）或 "[2]"
# (\d+) 是捕获组，用来提取编号数字；| 表示两种写法二选一
CITE = re.compile(r"\[资料\s*(\d+)\]|\[(\d+)\]")

# 生成用的提示词模板：{context} 和 {question} 会在运行时被 .format() 替换
CONTEXT_PROMPT = """你是严谨的知识库问答助手。请只依据下面的资料回答问题。

规则：
1. 只使用资料中的信息，资料没有的内容明确说"资料未提及"；
2. 每个结论后用 [资料 n] 标注来源，n 是资料编号；
3. 如果资料与问题无关，直接回答"当前知识库没有找到相关内容"；
4. 回答控制在 200 字以内，不使用感叹号。

资料：
{context}

问题：{question}
"""


@dataclass  # 自动生成 __init__ 等方法，把它变成纯数据结构
class Answer:
    question: str  # 用户原始问题
    answer: str  # LLM 生成的回答文本
    citations: list[dict[str, Any]] = field(default_factory=list)  # 有效引用列表，默认空列表
    hits: list[SearchHit] = field(default_factory=list)  # 本次检索命中的原始结果，便于溯源
    refused: bool = False  # 是否触发了拒答（检索无结果时置 True）


class MiniRAG:
    """RAG 主类：把 向量库 + embedding 函数 + 聊天函数 组装成完整问答链路。"""

    def __init__(
        self,
        store: NumpyVectorStore,  # 向量库：内部保存所有 chunk 的向量，支持相似度查询
        embed_fn: Callable[[Sequence[str]], list[list[float]]],  # embedding 函数：文本列表 → 向量列表
        chat_fn: Callable[..., Any] | None = None,  # LLM 调用函数；为 None 时只能检索不能生成
        *,
        top_k: int = 5,  # 每次检索返回的最大条数（* 后面的参数只能用关键字传）
        min_score: float = 0.55,  # 相似度阈值：低于此分数的命中直接丢弃，防止不相关资料进入上下文
    ):
        self.store = store  # 保存向量库引用
        self.embed_fn = embed_fn  # 保存 embedding 函数
        self.chat_fn = chat_fn  # 保存 LLM 调用函数
        self.top_k = top_k  # 保存默认检索条数
        self.min_score = min_score  # 保存相似度阈值

    # -- 检索 -----------------------------------------------------------
    def retrieve(self, question: str, k: int | None = None) -> list[SearchHit]:
        """把问题向量化，去向量库找最相似的 top_k 条，再按阈值过滤。"""
        vector = self.embed_fn([question])[0]  # ① 问题文本 → embedding 向量（函数接收列表，取第 0 个结果）
        hits = self.store.query(vector, k=k or self.top_k)  # ② 用该向量在库里做相似度检索，返回分数最高的 k 条
        return [h for h in hits if h.score >= self.min_score]  # ③ 阈值过滤：相似度不够的视为无关，可能得到空列表 → 触发拒答

    # -- 上下文 ---------------------------------------------------------
    @staticmethod  # 不依赖实例状态，只是挂在类下的工具方法
    def build_context(hits: list[SearchHit]) -> str:
        """把命中结果拼成带编号和来源标注的资料文本，供提示词使用。"""
        blocks = []  # 存放每条资料的文本块
        for i, h in enumerate(hits, 1):  # 从 1 开始编号，这个编号就是 [资料 n] 中的 n
            meta = h.chunk.metadata  # 取 chunk 的元数据（来源文件、章节等）
            source = meta.get("source") or meta.get("doc_id") or "未知来源"  # 优先 source 字段，其次 doc_id，都没有就标未知
            section = meta.get("section") or ""  # 章节信息，可选
            suffix = f" § {section}" if section else ""  # 有章节就追加 "§ 章节名"
            blocks.append(f"【资料 {i}｜来源：{source}{suffix}】\n{h.chunk.text.strip()}")  # 拼成 "【资料 i｜来源：xx】\n原文"
        return "\n\n".join(blocks)  # 各资料块之间用空行分隔

    # -- 生成 -----------------------------------------------------------
    def answer(self, question: str) -> Answer:
        """主流程：检索 → （无结果则拒答）→ 调 LLM 生成 → 解析引用。"""
        hits = self.retrieve(question)  # 第一步：检索相关知识
        if not hits:
            # 没有任何相似度达标的资料：直接拒答，不调用 LLM（省钱且防幻觉）
            return Answer(question=question, answer="当前知识库没有找到相关内容。", refused=True)
        if self.chat_fn is None:
            # 没配置 LLM 函数却要求生成答案，属于用法错误，抛异常提示
            raise RuntimeError("未提供 chat_fn，只能做检索演示")

        result = self.chat_fn(
            # 把上下文和问题填入提示词模板，作为 user 消息发给模型
            [{"role": "user", "content": CONTEXT_PROMPT.format(context=self.build_context(hits), question=question)}],
            temperature=0.2,  # 低温度：让输出更确定、更少自由发挥
            max_tokens=600,  # 限制回答长度，配合提示词中"200 字以内"的要求
        )
        text = getattr(result, "content", result)  # 兼容两种返回：有 .content 属性就取它，否则认为本身就是字符串
        return Answer(question=question, answer=text, citations=self.parse_citations(text, hits), hits=hits)
        # 组装最终答案：回答文本 + 解析出的有效引用 + 原始命中结果

    @staticmethod
    def parse_citations(text: str, hits: list[SearchHit]) -> list[dict[str, Any]]:
        """强引用：只保留真实存在的编号，并把编号映射回原文。"""
        seen: set[int] = set()  # 记录已处理过的编号，用于去重
        out: list[dict[str, Any]] = []  # 有效引用列表
        for match in CITE.finditer(text):  # 在回答文本中逐个找 [资料 n] / [n] 标记
            n = int(match.group(1) or match.group(2))  # 取捕获到的编号：两种写法必有一个组为 None，or 自动选非空的
            if not 1 <= n <= len(hits) or n in seen:
                continue  # 编号超出范围（模型幻觉出的引用）或重复出现 → 跳过
            seen.add(n)  # 标记该编号已收录
            hit = hits[n - 1]  # 编号从 1 开始、列表索引从 0 开始，所以 n-1 取回对应命中
            out.append(
                {
                    "n": n,  # 引用编号
                    "source": hit.chunk.metadata.get("source") or hit.chunk.metadata.get("doc_id"),  # 来源文件名/文档 ID
                    "score": round(hit.score, 3),  # 该资料的相似度分数，保留 3 位小数
                    "text": hit.chunk.text[:160],  # 原文前 160 字，作为引用摘要
                }
            )
        return out


def check_citations(answer: str, hits: list[SearchHit]) -> list[int]:
    """返回引用了但不存在于上下文中的编号（用于降级提示）。"""
    invalid = []  # 收集无效编号
    for match in CITE.finditer(answer):  # 同样用正则扫描回答中的引用标记
        n = int(match.group(1) or match.group(2))  # 提取编号
        if not 1 <= n <= len(hits):
            invalid.append(n)  # 编号超出实际资料范围 → 是无效引用
    return sorted(set(invalid))  # 去重并排序后返回，调用方可据此提示"部分引用无法验证"
