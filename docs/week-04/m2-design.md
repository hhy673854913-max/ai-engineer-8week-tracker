# M2 设计文档：领域知识库问答系统

> **版本**：v1.0  
> **日期**：2026-12-02  
> **对应代码**：`code/week04/m2_kb/`  
> **设计依据**：Day 18 任务规格

---

## 1. 需求与非目标

### 1.1 核心需求

**用户**：运营同学 / 客服同学  
**场景**：查询游戏活动规则、奖励发放进度、参与条件、异常处理标准  
**输入**：自然语言问题（可能口语化、带专名、跨段落组合）  
**输出**：答案 + 引用原文 + 来源文件溯源  

**功能性需求**：
1. 回答必须严格基于知识库内容，禁止编造
2. 检索不到相关内容时明确拒答，并推荐相近条目
3. 支持流式输出（SSE），首字延迟 ≤ 1 秒，整体响应 ≤ 3 秒
4. 每条回答可点击引用编号回溯到原文段落

**非功能性需求**：
- 检索召回率 hit-rate@5 ≥ 0.85
- 答案正确率 ≥ 0.80（人工二分类）
- 引用有效率 ≥ 0.95
- 支持并发 10 QPS（初期）

### 1.2 非目标（明确不做）

> **设计原则**：非目标比目标更重要，防止范围蔓延。

1. **不做多轮复杂推理**：V1 仅支持单轮问答 + 简单指代消解（如"那奖励呢"），不支持多跳推理
2. **不做写操作**：仅只读查询，不支持通过对话修改活动配置或用户数据
3. **不做通用闲聊**：严格限定游戏运营领域，非领域问题直接拒答
4. **不保证实时性**：知识库更新需手动重建索引，延迟约 5 分钟

---

## 2. 架构设计

### 2.1 整体架构图

```mermaid
flowchart TD
    Q[用户提问] --> API[FastAPI /api/query]
    API --> RW{查询改写<br/>指代消解}
    RW --> FILTER[元数据过滤<br/>effective_from/to]
    FILTER --> H[混合检索<br/>向量 + BM25]
    H --> RR[规则重排<br/>标题加权 + 新鲜度]
    RR --> TH{余弦相似度<br/>≥ 0.55?}
    TH -- 否 --> NOK[拒答 + 推荐相近条目]
    TH -- 是 --> CTX[上下文组装<br/>编号 + 来源标注]
    CTX --> LLM[LLM 生成<br/>强制引用 [资料 n]]
    LLM --> VAL[引用校验<br/>解析 [资料 n]]
    VAL --> OUT[答案 + citations + trace_id]
    
    subgraph 离线数据流水线
        D[原始文档 JSONL] --> CH[分块 chunk_by_heading]
        CH --> EMB[批量嵌入 embed_batched]
        EMB --> VDB[(向量库 NumpyVectorStore)]
        CH --> BM[(BM25 索引落盘)]
    end
    
    VDB -.-> H
    BM -.-> H
```

**架构说明**：
- **FILTER 节点**：基于 `effective_from/to` 元数据先过滤过期文档，再进入检索，消灭"答旧规则"badcase
- **双索引**：向量（语义）+ BM25（关键词），RRF 融合后重排
- **拒答机制**：`min_score` 阈值过滤，低于 0.55 直接拒答，不进入 LLM 生成

### 2.2 关键设计决策

| 决策点 | 方案 | 理由 |
|--------|------|------|
| **索引更新** | 全量重建（每日定时） | 100 条数据量下全量构建 < 30s，无需增量索引复杂度 |
| **分块策略** | 按 `##` 标题分块，max_size=500 | 保持业务语义完整（一个规则段落不被截断） |
| **嵌入文本** | `标题\n分类\n正文` 拼接 | 比裸正文语义更完整，提升召回率 |
| **重排策略** | 零成本规则重排（标题命中 + 时间新鲜度） | 避免引入重排模型增加延迟，满足 P95 ≤ 3s |
| **并发控制** | `asyncio.Semaphore(5)` 批量嵌入 | 防止触发嵌入 API 的 429 限流 |

---

## 3. 数据字典（Schema）

### 3.1 知识库文档模型（KBDoc）

```python
class KBDoc(BaseModel):
    doc_id: str                    # 唯一标识，如 activity_2026_spring
    title: str                     # 文档标题，如"2026 春节活动规则"
    category: Literal[             # 业务分类
        "活动规则", 
        "玩法说明", 
        "FAQ", 
        "公告", 
        "补偿标准"
    ]
    version: str = "v1.0"          # 版本号，用于冲突追踪
    effective_from: date           # 生效日期（灵魂字段）
    effective_to: date | None      # 失效日期，None 表示长期有效
    source: str                    # 原始文件路径或 URL
    content: str                   # Markdown 正文
```

**字段说明**：
- `effective_from/to`：检索时先过滤 `today < effective_from` 或 `today > effective_to` 的文档，确保不返回过期规则
- `category`：用于规则重排时的业务加权（如补偿标准类文档在涉及"补偿"问题时提升权重）
- `content`：支持 Markdown 格式，分块时按 `##` 二级标题切分

### 3.2 检索命中模型（Hit）

```python
@dataclass
class Hit:
    chunk: Chunk          # 文本块（含 metadata）
    score: float          # RRF 融合后分数（经规则重排）
    rank_vector: int      # 向量检索原始排名
    rank_bm25: int        # BM25 检索原始排名
    
    @property
    def source(self) -> str      # 来源文件（doc_id 或原始路径）
    @property  
    def title(self) -> str       # 文档标题（用于展示）
```

### 3.3 引用模型（Citation）

```python
@dataclass
class Citation:
    n: int              # 引用编号（对应答案中的 [资料 n]）
    source: str         # 来源标识
    score: float        # 检索置信度
    text: str           # 原文片段（前 160 字符）
```

### 3.4 回答模型（Answer）

```python
@dataclass
class Answer:
    question: str               # 原始问题
    answer: str                 # LLM 生成答案
    citations: list[Citation]   # 解析后的引用列表
    hits: list[Hit]             # 检索命中的原始块
    latency_ms: int             # 端到端延迟（毫秒）
    tokens: int                 # 消耗 token 数
    cost_cny: float             # 成本（人民币）
    trace_id: str               # 追踪 ID（用于日志关联）
    refused: bool               # 是否拒答
```

---

## 4. 验收指标

| 指标 | 目标值 | 测量方法 | 关联代码 |
|------|--------|----------|----------|
| **检索召回率 hit-rate@5** | ≥ 0.85 | 30 条标注问题，统计 gold_ids 是否出现在 top-5 | `eval_manual.py` 统计 `hit` 字段 |
| **答案正确率** | ≥ 0.80 | 人工二分类（正确/错误），双人复核 | `eval_manual.py` 统计 `answer_ok` |
| **引用有效率** | ≥ 0.95 | 引用编号是否指向真实存在的 chunk | `eval_manual.py` 统计 `citation_ok` |
| **拒答准确率** | ≥ 0.80 | 20 条库外问题，统计正确拒答比例 | 检查 `refused=True` 且答案为"资料未提及" |
| **P95 延迟** | ≤ 3000 ms | 压测 100 次，统计 95 分位延迟 | `Answer.latency_ms` |
| **首字延迟** | ≤ 1000 ms | SSE 流式场景，从请求到收到第一个 delta | Web 层监控 |

**评测数据集构成**（共 30 条）：
- 直接事实型：10 条（如"春节活动奖励什么时候发"）
- 口语化表达：8 条（如"奖励咋还没到"）
- 跨段落组合：5 条（需综合多个 chunk 信息）
- 专名识别：4 条（如"SPRING2026 兑换码"）
- 拒答测试：3 条（库中不存在的内容，如"双十一活动"）

---

## 5. 风险清单与应对策略

| 风险 | 影响 | 概率 | 应对策略 | 代码实现 |
|------|------|------|----------|----------|
| **旧文档污染** | 高 | 中 | 1. `effective_from/to` 元数据过滤<br>2. 检索时先过滤再嵌入，不浪费 token | `filter_effective()` 在建索引前过滤 |
| **专名分词差** | 中 | 高 | 1. 查询改写保留专名（如 SPRING2026）<br>2. 标题命中加权（规则重排 +0.25）<br>3. BM25 补充关键词匹配 | `_rule_rerank()` 标题加权逻辑 |
| **上下文超长** | 中 | 中 | 1. 分块 max_size=500 字符<br>2. top_k=5 限制，总上下文 < 3000 字符<br>3. 超限时按 score 截断 | `chunk_by_heading(max_size=500)` |
| **并发限流（429）** | 中 | 中 | 1. 批量嵌入信号量控制并发=5<br>2. 嵌入失败自动回退 HashingEmbedder<br>3. 索引落盘，查询时无需实时嵌入 | `embed_batched(concurrency=5)` |
| **答案幻觉** | 高 | 低 | 1. Prompt 强制要求"只使用资料中的信息"<br>2. 强制引用标注 `[资料 n]`<br>3. 引用解析校验，无引用则告警 | `PROMPT` 模板 + `_parse_citations()` |
| **数据质量差** | 中 | 高 | 1. 入库前 Schema 校验（Pydantic）<br>2. 数据体检（空值/重复/分布统计）<br>3. 脱敏检查（去除用户 ID/内部链接） | `load_kb_docs()` 异常捕获 + 数据体检脚本 |
| **版本冲突** | 中 | 中 | 1. **显式说明**（默认）：检索到多版本时，Prompt 中标注版本号和生效日期，由 LLM 明确区分<br>2. **过滤策略**：对时效性强的规则（如活动时间），只保留最新版本<br>3. **加权策略**：FAQ 类新旧答案均可能正确时，新版本权重 ×1.2 | `ConflictResolver` 类（qa_chain.py:164） |

---

## 6. 数据流水线规格

### 6.1 输入数据格式（JSONL）

每行一条 JSON，必须符合 KBDoc Schema：

```json
{"doc_id":"activity_2026_spring","title":"2026 春节活动规则","category":"活动规则","version":"v1.2","effective_from":"2026-02-01","effective_to":"2026-02-14","source":"spring-activity.md","content":"# 2026 春节活动规则\n\n## 活动时间\n..."}
```

### 6.2 数据处理流程

```python
# 伪代码：数据转换脚本
def normalize(raw: dict) -> KBDoc:
    return KBDoc(
        doc_id=slugify(raw["title"]),           # 生成 URL-friendly ID
        title=raw["title"].strip(),
        category=validate_category(raw["category"]),
        version=raw.get("version", "v1.0"),
        effective_from=parse_date(raw["effective_from"]),
        effective_to=parse_date(raw["effective_to"]) if raw.get("effective_to") else None,
        source=raw["source"],
        content=clean_markdown(raw["content"]), # 去除敏感信息
    )
```

**清洗规则**：
- 去除真实用户 ID、手机号、邮箱
- 去除内部域名链接（替换为 `[内部链接]`）
- 营收数据脱敏（替换为 `X` 或区间）

### 6.3 当前数据状态

- **现有数据**：3 条（`data/kb/docs.jsonl`）
- **目标数据**：≥ 100 条，覆盖 8 个主题
- **差距**：需补充历史活动公告（40-60 条）、FAQ（20-30 条）、玩法说明（10-20 条）、补偿标准（10 条）、边界用例（10 条）

---

## 7. 接口契约

### 7.1 CLI 接口

```bash
# 构建索引
python -m code.week04.m2_kb.qa_chain --rebuild

# 单次查询
python -m code.week04.m2_kb.qa_chain "春节活动奖励什么时候发" [--rewrite] [--top-k 5]

# 批量评测
python -m code.week04.m2_kb.eval_manual --out output/m2_eval.csv
```

### 7.2 HTTP API（SSE 流式）

**Endpoint**：`POST /api/query`

**Request**：
```json
{
  "question": "春节活动奖励什么时候发",
  "session_id": "optional-session-id"
}
```

**Response Stream**（Server-Sent Events）：
```
data: {"type":"hits","hits":[{"n":1,"score":0.82,"title":"2026 春节活动规则","snippet":"..."}]}

data: {"type":"delta","text":"活动奖励将在"}

data: {"type":"delta","text":"活动结束后 7 个工作日内"}

data: {"type":"done","citations":[{"n":1,"source":"spring-activity.md","score":0.82,"text":"..."}]}
```

**拒答响应**：
```
data: {"type":"refuse","message":"当前知识库没有找到相关内容。"}
```

---

## 8. 后续扩展方向（V2 规划）

1. **增量索引**：数据量 > 1000 条时，引入增量更新而非全量重建
2. **多轮对话**：支持上下文指代消解（"那它的奖励呢？"）
3. **重排模型**：引入 BGE-Reranker 替代规则重排，提升精度（牺牲 200ms 延迟）
4. **A/B 测试**：对比不同分块策略（按段落 vs 按固定长度）的效果
5. **Badcase 自动收集**：线上拒答/低分回答自动入湖，每周人工标注迭代

---

**评审 checklist**：
- [ ] 架构图是否覆盖离线与在线两侧？
- [ ] 数据字典是否包含版本与有效期字段？
- [ ] 验收指标是否可量化、可自动化？
- [ ] 风险清单是否包含数据质量与并发场景？
