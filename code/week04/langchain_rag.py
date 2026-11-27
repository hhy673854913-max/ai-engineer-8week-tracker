"""Day 16 · 用 LangChain 复刻 mini-RAG（可选依赖）。

对比手写版：代码短了，但抽象层变厚。运行前先装依赖：
    uv pip install -r requirements/rag.txt

用法：
    python -m code.week04.langchain_rag "退款多久到账"
"""

# 启用 PEP 563 延迟注解，允许在类型注解中使用尚未定义的类型（如 list[SearchHit]）
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any  # 供自定义 Retriever 的 pydantic 字段注解使用

# 将项目根目录加入 sys.path，确保能 import code.shared 等内部模块
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# RAG 提示词模板：约束模型只根据资料回答，并用 [资料 n] 标注来源
PROMPT = """
只依据下面的资料回答问题，并用 [资料 n] 标注来源。
资料没有的信息请回答"资料未提及"。

资料：
{context}

问题：{question}
"""


def build_scored_retriever(vectorstore, k: int = 4):
    """构建自定义检索器：把 score / rank 注入 Document.metadata。

    为什么需要它？
    - LangChain 默认的 as_retriever() 只返回 List[Document]，主动丢弃了相似度分数
      （因为 Retriever 是通用抽象，BM25/搜索API 等很多检索器没有"分数"概念）
    - 但 RAG 场景里 score 是阈值拒答、低分告警的关键依据（见 day14 手写版 min_score）
    - 补救方式：继承 BaseRetriever，用 similarity_search_with_score 拿到分数，
      再塞进每个 Document 的 metadata 里，下游照常使用

    Returns:
        一个符合 LCEL 协议的 Retriever，invoke(query) 返回 List[Document]，
        且每个 doc.metadata 里多了 score / rank 两个字段
    """
    from langchain_core.documents import Document  # noqa: F401  # 类型标注用
    from langchain_core.retrievers import BaseRetriever  # Retriever 抽象基类

    # BaseRetriever 是 pydantic BaseModel，自定义字段必须用 Field 声明
    from pydantic import Field

    class ScoredRetriever(BaseRetriever):
        """包装 vectorstore，检索时保留 score 和 rank。"""

        vectorstore: Any = Field(description="任意实现了 similarity_search_with_score 的向量库")
        k: int = Field(default=4, description="返回 top_k 条结果")

        def _get_relevant_documents(self, query: str) -> list:
            """LangChain 检索协议的唯一入口：输入 query 字符串，输出 List[Document]。

            与默认 retriever 的唯一区别：调用 similarity_search_with_score
            拿到 (doc, score) 元组，把 score / rank 写进 doc.metadata。
            """
            docs_with_scores = self.vectorstore.similarity_search_with_score(query, k=self.k)
            results = []
            for rank, (doc, score) in enumerate(docs_with_scores, 1):
                doc.metadata["score"] = round(float(score), 4)  # 相似度分数（距离越小越相似，取决于向量库实现）
                doc.metadata["rank"] = rank                     # 本次检索的名次，从 1 开始
                results.append(doc)
            return results

    return ScoredRetriever(vectorstore=vectorstore, k=k)


def build_chain(kb_dir: Path, persist_dir: Path):
    """构建完整的 RAG 链：加载文档 → 分块 → 向量化 → 检索 → 生成。

    Args:
        kb_dir: 知识库目录（包含 .md 文件）
        persist_dir: 向量库持久化目录（当前用内存模式，此参数保留备用）

    Returns:
        一个 LangChain Runnable 链，输入问题字符串，输出答案字符串
    """
    # 延迟导入：只有真正运行时才会加载这些重依赖，避免 import 时就报错
    try:
        from langchain_core.documents import Document  # LangChain 的文档对象（文本 + 元数据）
        from langchain_core.output_parsers import StrOutputParser  # 把 LLM 输出解析为纯字符串
        from langchain_core.prompts import ChatPromptTemplate  # 提示词模板（支持 {变量} 插值）
        from langchain_core.vectorstores import InMemoryVectorStore  # 内存向量库（无需持久化）
        from langchain_openai import ChatOpenAI, OpenAIEmbeddings  # OpenAI 兼容的 LLM 和 Embedding
        from langchain_text_splitters import RecursiveCharacterTextSplitter  # 递归分块器
    except ImportError as exc:  # pragma: no cover
        # 给出清晰的安装提示，而不是让用户面对原始 ImportError 困惑
        raise SystemExit(
            "缺少依赖，请先执行：uv pip install -r requirements/rag.txt\n"
            f"原始错误：{exc}"
        ) from exc

    # 导入项目内部的 LLM 客户端配置（统一管理 API key / base_url / 模型名）
    from code.shared.llm_client import get_client

    cfg = get_client().config

    # 确保持久化目录存在（当前用 InMemoryVectorStore 不需要，但保留以备切换到 Chroma）
    persist_dir.mkdir(parents=True, exist_ok=True)

    # 加载知识库：遍历 kb_dir 下所有 .md 文件，封装成 LangChain Document 对象
    # Document = page_content（文本）+ metadata（元数据，如来源文件名）
    docs = [
        Document(page_content=p.read_text(encoding="utf-8"), metadata={"source": p.name})
        for p in sorted(kb_dir.rglob("*.md"))
    ]

    # 分块：RecursiveCharacterTextSplitter 按优先级递归切分
    # separators 定义了切分优先级：先按段落（\n\n），再按行（\n），再按句号（。），再按逗号（，），最后按空格
    # chunk_size=400：每块最大 400 字符；chunk_overlap=60：相邻块重叠 60 字符，保持上下文连贯
    splits = RecursiveCharacterTextSplitter(
        chunk_size=400, chunk_overlap=60, separators=["\n\n", "\n", "。", "，", " "]
    ).split_documents(docs)

    # 创建 Embedding 模型：将文本转换为向量
    # 使用阿里云 DashScope 的 text-embedding-v2 模型（通过 OpenAI 兼容接口调用）
    # check_embedding_ctx_length=False：阿里云模型不支持自动截断，关闭该检查
    embeddings = OpenAIEmbeddings(
        model="text-embedding-v2",  # 阿里云 embedding 模型
        api_key=cfg.api_key,
        base_url=cfg.base_url,
        check_embedding_ctx_length=False,  # 阿里云模型不支持自动截断
    )

    # 创建向量库：将所有分块向量化并存储
    # 当前使用 InMemoryVectorStore（内存模式），适合演示和小规模数据
    # 生产环境建议切换到 Chroma/FAISS/Milvus，支持持久化和更大规模
    vectorstore = InMemoryVectorStore.from_documents(splits, embeddings)

    # ========== 生产环境代码（当前注释，切换时取消注释） ==========
    # from langchain_chroma import Chroma
    # vectorstore = Chroma.from_documents(
    #     splits,
    #     embeddings,
    #     collection_name="kb",
    #     persist_directory=str(persist_dir),  # 持久化到磁盘
    # )

    # 创建检索器（自定义版）：在 as_retriever 基础上保留 score / rank 到 metadata
    # 等价的默认写法：retriever = vectorstore.as_retriever(search_kwargs={"k": 4})（会丢 score）
    retriever = build_scored_retriever(vectorstore, k=4)

    # 创建 LLM：temperature=0.2 低温度，减少随机性，让回答更稳定
    llm = ChatOpenAI(model=cfg.model, api_key=cfg.api_key, base_url=cfg.base_url, temperature=0.2)

    # 创建提示词模板：PROMPT 中的 {context} 和 {question} 会被动态替换
    prompt = ChatPromptTemplate.from_template(PROMPT)

    def format_docs(ds) -> str:
        """将检索到的 Document 列表格式化为带编号的上下文字符串。

        输出格式（score 由自定义 ScoredRetriever 注入，默认 retriever 没有该字段）：
        【资料 1｜refund-faq.md｜score=0.1234】
        退款审核通过后，一般 1-3 个工作日到账...

        【资料 2｜spring-activity.md｜score=0.2345】
        ...
        """
        def fmt(i, d):
            score = d.metadata.get("score")  # 默认 retriever 没有该字段，用 get 防御
            tag = f"｜score={score}" if score is not None else ""
            return f"【资料 {i}｜{d.metadata.get('source', '')}{tag}】\n{d.page_content}"

        return "\n\n".join(fmt(i, d) for i, d in enumerate(ds, 1))

    # 构建 LCEL 链（LangChain Expression Language）
    # 用管道符 | 将各个组件串联：上一个组件的输出作为下一个组件的输入
    # 整体流程：{"context": 检索结果格式化, "question": 原样透传} → prompt → llm → 字符串解析
    return {"context": retriever | format_docs, "question": lambda x: x} | prompt | llm | StrOutputParser()
    # 等价的 RunnablePassthrough 版本 {"context": retriever | format_docs, "question": RunnablePassthrough()}
    # def chain(question: str) -> str:
    # docs = retriever.invoke(question)
    # context = format_docs(docs)
    # prompt_text = prompt.format(context=context, question=question)
    # response = llm.invoke(prompt_text)
    # return parser.parse(response)
    
def main() -> int:
    """命令行入口：解析参数，构建链，执行问答。"""
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("question", nargs="?", default="退款多久到账")  # 位置参数，默认问题
    parser.add_argument("--kb", default=str(ROOT / "data" / "kb_sample"))  # 知识库目录
    parser.add_argument("--persist", default=str(ROOT / ".chroma_kb"))  # 向量库目录（备用）
    args = parser.parse_args()

    # 构建 RAG 链并执行：invoke 输入问题字符串，输出答案字符串
    chain = build_chain(Path(args.kb), Path(args.persist))
    print(chain.invoke(args.question))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
