# Day 15 · 混合检索与重排序

> 2026-11-27 ｜ 对应课程：[../../docs/week-03/day-15.md](../../docs/week-03/day-15.md) ｜ 用时：__ h

## 今日产出

- 代码：
- 提交：

## 学到什么（费曼式，3 条以内）

1.了解什么是重排、什么是混合检索
2.了解什么是查询改写
3.查询改写方式
指代词补全：
用户说"这个"、"那个"、"它"时，用上一轮对话的实体替换：
def resolve_coreference(query: str, history: list[str]) -> str:
    """把"这个/它"替换成上一轮的关键词"""
    pronouns = ["这个", "那个", "它", "这", "那"]
    if any(p in query for p in pronouns) and history:
        last_topic = extract_entities(history[-1])  # 提取上一轮实体
        for p in pronouns:
            query = query.replace(p, last_topic)
    return query

示例
历史: "春节活动什么时候结束？"
当前: "这个能退吗？" → 改写: "春节活动能退吗？"

同义词扩展：
把口语化表达映射到知识库的标准术语：
SYNONYMS = {
    "啥时候": "什么时候 时间",
    "咋": "怎么 如何",
    "啥": "什么",
    "钱": "费用 价格 金额",
    "搞": "操作 办理",
}

时间补全：
把相对时间（"最近"、"今年"）替换为绝对时间：
from datetime import datetime, timedelta

def expand_time(query: str) -> str:
    now = datetime.now()
    if "最近" in query:
        start = (now - timedelta(days=7)).strftime("%Y-%m-%d")
        query += f" {start}之后"
    if "今年" in query:
        query += f" {now.year}年"
    return query

示例
"最近有什么活动？" → "最近有什么活动？ 2026-01-19之后"

问句转陈述句：
把问句（"最近有什么活动？"）转换为陈述句（"最近有什么活动？"）：
def question_to_statement(query: str) -> str:
    # 去掉疑问词
    query = query.replace("吗", "").replace("呢", "").replace("？", "")
    # 调整语序
    if query.startswith("怎么"):
        query = query[2:] + " 方法 步骤"
    if query.startswith("什么"):
        query = query[2:] + " 定义 说明"
    return query

示例
"最近有什么活动？" → "最近有什么活动？"

关键词提取 + 扩展
提取核心关键词，补充相关词：
def expand_keywords(query: str) -> str:
    # 提取名词/动词
    import jieba.analyse
    keywords = jieba.analyse.extract_tags(query, topK=3)
    # 补充同义词/上下位词
    expanded = keywords + [get_hypernym(k) for k in keywords]
    return " ".join(expanded)

示例
"退款多久到账？" → "退款 到账 时间 时效 处理"

def rewrite(query: str, history: list[str] = None) -> list[str]:
    """返回多个改写版本，用于多路召回"""
    variants = [query]  # 原始查询保留
    
    # 规则 1: 指代词补全
    if history:
        variants.append(resolve_coreference(query, history))
    
    # 规则 2: 同义词扩展
    variants.append(expand_synonyms(query))
    
    # 规则 3: 时间补全
    variants.append(expand_time(query))
    
    # 规则 4: 问句转陈述
    variants.append(question_to_statement(query))
    
    # 去重
    return list(set(variants))

queries = rewrite("这个能退吗？", history=["春节活动规则"])
all_hits = []
for q in queries:
    hits = retrieve(q)
    all_hits.append(hits)
fused = rrf(all_hits)  # 多路结果融合

## 卡点与解决

| 卡住的地方 | 尝试了多久 | 怎么解决的 |
| --- | --- | --- |
|  |  |  |

## 代码思考题回答

> 题目见课程文档的「代码思考」小节，答 2–3 题即可，写出你的判断和依据。

1.
Q:为什么两路检索的分数不能直接加权？举一个"加权后效果变差"的具体数值例子。
A:直接加权 = 用不同单位的数做加减法 ，结果没有意义。
向量分数是"0~1 的相对值"，BM25 是"无上界的统计分"——直接加权就像"用人民币和美元直接相加"，必须先换算（归一化）才有意义，使用RRF，算排名就是一种归一化

2.
Q:RRF 的 `k=60` 从哪来？调大调小分别有什么效果？
A:k=60 在绝大多数场景下表现稳定 ，后来成了业界默认值。

通用场景		直接用 k=60，论文验证过
只关心 top-1	可尝试 k=20-30，放大头部优势
多路检索都很可靠	可尝试 k=100-200，降低排名噪音
不确定	用 k=60，跑一遍评测，对比 hit@5

3.
Q:BM25 对中文分词的依赖体现在哪？专名没被正确切分会怎样？
A:
1. 中文没有天然空格
2. jieba 的局限性
jieba 基于词典 + 统计模型，对 新词、专名、网络用语 容易切错：
import jieba
新造词 / 专名
jieba.lcut("SPRING2026兑换码")
可能切成: ["SPRING2026", "兑换", "码"]  ✅ 正确
也可能切成: ["SPRING", "2026", "兑换", "码"]  ❌ 把专名拆散了
jieba.lcut("元宇宙活动")
可能切成: ["元", "宇宙", "活动"]  ❌ "元宇宙"是新词，被拆散

解决方案
自定义词典

import jieba

jieba.add_word("SPRING2026")
jieba.add_word("元宇宙")
jieba.add_word("限定皮肤")

4.
Q:规则重排的时间权重设 0.15 是基于什么假设？如果知识库是"经典文档、很少更新"，这个权重该怎么改？
A:时间直接设为 0（推荐），或者很小， like 0.05。新文档可以兜底

5.
Q:hit-rate@5 从 0.65 提升到 0.80，但延迟从 80ms 涨到 350ms——这个交换值得吗？判断依据是什么？
A:
判断标准	适用场景	结论
延迟预算 < 300ms	搜索引擎、实时推荐	❌ 不值得，需优化延迟
延迟预算 > 500ms	客服、文档分析	✅ 值得
错误成本高	医疗、金融	✅ 值得，精度优先
错误成本低	娱乐、社交	⚠️ 可能不值得
有 Pareto 更优方案	-	先探索替代方案

主要看是否是精度优先，以及350ms是否业务可以接受

## 明天第一件事

-

## 一句话复盘

>

## 四组对比结果

| 方案 | hit@5 | MRR | Recall@5 |
|------|-------|-----|----------|
| 纯向量 | 100.00% | 0.9773 | 100.00% |
| 纯 BM25 | 100.00% | 0.9545 | 100.00% |
| RRF 融合 | 100.00% | 0.9773 | 100.00% |
| RRF + 规则重排 | 100.00% | 0.9773 | 100.00% |

