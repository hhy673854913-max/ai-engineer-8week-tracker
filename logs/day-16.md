# Day 16 · LangChain 快速上手

> 2026-11-30 ｜ 对应课程：[../../docs/week-04/day-16.md](../../docs/week-04/day-16.md) ｜ 用时：__ h

## 今日产出

- 代码：
- 提交：

## 学到什么（费曼式，3 条以内）

1.
2.
3.

## 卡点与解决

| 卡住的地方 | 尝试了多久 | 怎么解决的 |
| --- | --- | --- |
|     print(chain.invoke(args.question)) 是如何传递参数的 | 

chain.invoke("退款多久到账")
{"context": retriever | format_docs, "question": lambda x: x}

def chain_invoke(question: str):
    # LCEL 自动做的事
    context = format_docs(retriever.invoke(question))
    question_passthrough = (lambda x: x)(question)
    
    input_dict = {"context": context, "question": question_passthrough}
    prompt_text = prompt.format(**input_dict)
    response = llm.invoke(prompt_text)
    return StrOutputParser().parse(response)

`invoke` 是 LangChain 的统一调用接口。`args.question` 传入后，LCEL 自动把它分发给 dict 里的每个组件：`retriever` 用它检索，`lambda x: x` 原样保留，最终组合成 prompt 需要的`{"context": ..., "question": ...}` 。

 |  |

## 代码思考题回答

> 题目见课程文档的「代码思考」小节，答 2–3 题即可，写出你的判断和依据。

1.
Q:`RecursiveCharacterTextSplitter` 的 `chunk_size` 是按字符还是按 token 算？中文场景有什么坑？
A: 按 字符 算,所以中文chunk_size=400 实际只有 ~200-300 token

2.
Q:为什么 `RunnablePassthrough` 在 RAG 链里是必需的？去掉它会怎样？
A: 去掉它会导致 `question` 被 `lambda x: x` 替换，导致 prompt 中的 `question` 被重写，无法正确检索到相关文档。直接用invoke方法也可。

3.
Q:框架把检索结果封装成 `Document`，你丢失了哪些手写版里有的信息？（提示：score、距离）
A: `Document` 只包含了文档内容，没有元数据（如距离）。但是可以通过自定义 Retriever来实现保留 score / rank 到 metadata。

4.
Q:两版 hit-rate 不一致时，你的排查顺序是什么？
A:hit-rate 是 端到端指标 ——分块、embedding、检索参数、后处理、评测口径，任何一环不同都会反映到数字上。排查就是沿着链路找到 第一个分叉点 。
① 先对齐评测口径
② 对齐分块
③ 对齐 embedding 模型
④ 对齐距离度量和 top_k
⑤ 对齐检索后处理
⑥ 单点走查（终极手段）

5.
Q:
A:

## 明天第一件事

-

## 一句话复盘

>
