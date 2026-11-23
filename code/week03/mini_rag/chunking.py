"""Day 12 · 三种分块器：固定长度、递归字符、按 Markdown 标题。

分块是 RAG 效果的第一杠杆：块太大稀释相似度，块太小语义不完整。

三种策略怎么选：
- 固定长度分块：适合格式不敏感、只要稳定控制长度的文本。
- 递归字符分块：适合普通连续中文/英文正文，优先保留句子和段落边界。
- 按 Markdown 标题分块：适合带层级标题的文档，优先保留章节语义。
"""


from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

# 递归分块的默认分隔符，按“优先级从高到低”排列。
# 顺序很关键：排在前面的分隔符，表示“更优先保留的语义边界”。
#   \n\n = 空行，段落边界，最自然
#   \n   = 换行，句子/行边界
#   。！？ = 句末标点
#   ； ， = 句中标点（优先级低于句末，避免一句话被切碎）
#   空格 = 最后的兜底，按词切
# 类型注解 tuple[str, ...] 表示“一个元组，元素全是 str，长度不限”。
# 用元组而不用列表，是想表达“这组分隔符是固定的、不该被修改”。
DEFAULT_SEPS: tuple[str, ...] = ("\n\n", "\n", "。", "！", "？", "；", "，", " ")


@dataclass
class Chunk:
    # Chunk 是 RAG 检索/召回时的最小单元。
    # 一个 Chunk 代表“可被嵌入、可被检索的一段文本”。
    id: str
    text: str
    # 安全默认值写法：
    # metadata 是可变对象（dict），不能直接把默认值写成 metadata={}。
    # 否则多个 Chunk 实例可能共享同一个 dict，出现“改一个影响一片”的隐蔽 bug。
    # field(default_factory=dict) 的效果是：
    # 每创建一个 Chunk，都单独调用一次 dict()，生成一个全新的空字典。
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def make(cls, text: str, doc_id: str = "", index: int = 0, **metadata: Any) -> "Chunk":
        # 用 doc_id + 序号 + 内容哈希生成稳定 id。
        # 好处：同一篇文档重跑时，只要分块逻辑没变，id 基本稳定。
        # hexdigest()[:12] 生成 40 位的十六进制字符串，取前 12 位作为 id。
        digest = hashlib.sha1(f"{doc_id}:{index}:{text}".encode("utf-8")).hexdigest()[:12]
        # doc_id or 'doc' 是“短路取值”写法：
        # 如果 doc_id 为空字符串（在布尔上下文里是 False），就用 'doc' 兜底。
        # 这样即使调用时忘了传 doc_id，id 也不会变成 "#0-xxx" 这种难看的前缀。
        return cls(id=f"{doc_id or 'doc'}#{index}-{digest}", text=text, metadata={"doc_id": doc_id, "chunk_index": index, **metadata})


def _sliding(text: str, size: int, overlap: int) -> list[str]:
    # 滑动窗口分块：每次前进 step = size - overlap。
    # 这样相邻两块之间会共享 overlap 个字符，减少边界信息丢失。
    if size <= 0:
        raise ValueError("size 必须为正数")
    if overlap >= size:
        raise ValueError("overlap 必须小于 size，否则会死循环")
    if len(text) <= size:
        return [text]
    step = size - overlap
    # text[i : i + size] 是“当前窗口”。
    # 只保留非空白窗口，避免切出空块。
    return [text[i : i + size] for i in range(0, len(text), step) if text[i : i + size].strip()]


def chunk_fixed(text: str, size: int = 400, overlap: int = 60, doc_id: str = "") -> list[Chunk]:
    """固定长度 + 重叠窗口分块。

    适用文本：
    - 结构不重要、只要长度稳定的纯文本
    - 日志、监控输出、长段连续字符
    - 对边界是否切断句子不敏感的初筛场景

    示例：
        输入:
            "用户登录失败。密码错误。请重试。..."
        输出特点:
            - 每块尽量接近 size
            - 可能把一句话从中间切断

    优点：简单、可预测、实现成本低。
    缺点：不考虑语义边界，容易切断句子或术语。
    """
    # enumerate 给每个切片编号 i，作为 chunk_index。
    # Chunk.make 会把文本、doc_id、index 组装成正式的 Chunk 对象。
    return [Chunk.make(t, doc_id, i) for i, t in enumerate[str](_sliding(text, size, overlap))]


def _split_recursive(text: str, seps: tuple[str, ...], size: int) -> list[str]:
    # 递归分块核心：
    # 先尝试用“更自然”的大分隔符切，切不了再降级到小分隔符。
    # seps 的顺序就是优先级：\n\n > \n > 句号 > 其他标点 > 空格。
    if len(text) <= size:
        # 小于目标长度就不用切了，直接返回。
        return [text]
    if not seps:
        # 分隔符全部用完还超长，只能硬切，防止无限递归。
        return [text[i : i + size] for i in range(0, len(text), size)]
    # sep 取“当前要用的分隔符”，rest 是剩下的备用分隔符。
    # 这是元组解包：seps[0] 给 sep，seps[1:] 切片给 rest。
    sep, rest = seps[0], seps[1:]
    # 先按当前分隔符切分。
    parts = text.split(sep)
    if len(parts) == 1:
        # 说明当前分隔符根本没出现，换下一个更小的分隔符继续尝试。
        return _split_recursive(text, rest, size)

    out: list[str] = []
    buf = ""
    for part in parts:
        # piece 把分隔符也拼回去，尽量保留原始语义边界。
        piece = part + sep
        if len(piece) > size:
            # 单个分段已经超长，先落盘 buf，再对这个 piece 递归细分。
            if buf:
                out.append(buf)
                buf = ""
            out.extend(_split_recursive(piece, rest, size))
            continue
        # buf 是“当前累计块”，尽量把 piece 往里塞。
        if len(buf) + len(piece) <= size:
            buf += piece
        else:
            # 塞不下了，就把 buf 作为一个完整块输出，再从 piece 重新开始。
            if buf:
                out.append(buf)
            buf = piece
    if buf:
        out.append(buf)
    # 最后过滤空串，避免切出空白块。
    return [o for o in out if o.strip()]


def chunk_recursive(
    text: str,
    size: int = 400,
    overlap: int = 60,
    seps: tuple[str, ...] = DEFAULT_SEPS,
    doc_id: str = "",
) -> list[Chunk]:
    """递归字符分块：优先在段落、句号处切，实在不行再降级到更小分隔符。

    适用文本：
    - 普通中文/英文连续正文
    - 句子边界比较清晰、段落结构较自然的说明文
    - 没有稳定 Markdown 标题，但仍希望尽量保留语义边界的文档

    示例：
        输入:
            "退款多久到账？审核通过后 3-5 个工作日到账。..."
        输出特点:
            - 尽量在 "。"、"？"、"\n\n" 等边界处切
            - 如果某段太长，再尝试用更小分隔符继续拆

    优点：比固定长度更尊重语义边界。
    缺点：实现更复杂，参数更敏感，仍然可能切出边界不够自然的块。
    """
    pieces = _split_recursive(text, seps, size)
    # 先得到“语义边界优先”的初步切片 pieces。
    # 接下来做 overlap：把前一块末尾拼到后一块开头，避免跨块断句时信息丢失。
    # 补 overlap：把上一块尾部拼到下一块头部，防止边界信息丢失
    if overlap > 0 and len(pieces) > 1:
        merged = []
        for i, piece in enumerate(pieces):
            if i == 0:
                # 第一块前面没有“前一块”，直接保留。
                merged.append(piece)
            else:
                # pieces[i - 1][-overlap:] 是前一块的最后 overlap 个字符。
                # 把它接到当前块开头，形成上下文重叠。
                tail = pieces[i - 1][-overlap:]
                merged.append(tail + piece)
        pieces = merged
    # 再次过滤空白块，并生成 Chunk 对象。
    return [Chunk.make(p, doc_id, i) for i, p in enumerate(pieces) if p.strip()]


_HEADING = re.compile(r"^(#{1,3})\s+(.+)$", re.M)
# 匹配 Markdown 标题行：一到三级 # 开头，后面跟标题文本。
# re.M 让 ^ 和 $ 按“每一行”的边界匹配，而不是整篇文本的首尾。


def chunk_by_heading(markdown: str, max_size: int = 600, docs: str = "") -> list[Chunk]:
    """按 Markdown 标题切 section；section 过长再递归切。中文文档最实用。

    适用文本：
    - 带明确标题层级的 Markdown 文档
    - 产品说明、帮助文档、制度规则、知识库条目
    - 章节之间语义边界很强的内容

    示例：
        输入:
            "# 退款 FAQ\n\n## 退款多久到账\n\n审核通过后 3-5 个工作日到账。\n\n## 如何申请退款\n\n请在设置中提交申请。"
        输出特点:
            - 优先按 "## 退款多久到账"、"## 如何申请退款" 切成 section
            - 若某个 section 太长，再继续用递归字符分块拆小

    优点：最贴近文档结构，章节语义完整，最适合做上下文化。
    缺点：只适合 Markdown 或标题规则稳定的文本；如果标题混乱，效果会退化。
    """
    # 1) 先找到所有标题位置，把整篇 markdown 切成若干 section。
    matches = list(_HEADING.finditer(markdown))
    sections: list[tuple[str, str]] = []
    if not matches:
        # 没有标题时，整篇文档当成一个 section，标题为空字符串。
        sections.append(("", markdown))
    else:
        # 如果第一个标题之前还有正文，把这部分作为“无标题前言”单独保留。
        if matches[0].start() > 0:
            sections.append(("", markdown[: matches[0].start()]))
        for i, m in enumerate(matches):
            # m.group(1) 是正则第一个括号捕获的 # 号部分（如 "##"）。
            # m.group(2) 是第二个括号捕获的标题文本。
            # matches[i + 1].start() if i + 1 < len(matches) else len(markdown)
            # 是“条件表达式”：不是最后一段就取下个标题位置，是最后一段就取全文末尾。
            end = matches[i + 1].start() if i + 1 < len(matches) else len(markdown)
            sections.append((m.group(2).strip(), markdown[m.start() : end]))

    chunks: list[Chunk] = []
    for title, body in sections:
        # body 全空白就跳过，避免产生无意义空块。
        if not body.strip():
            continue
        if len(body) <= max_size:
            # section 本身不长，就直接作为一个 chunk，并把标题写进 metadata。
            chunks.append(Chunk.make(body.strip(), docs, len(chunks), section=title))
        else:
            # section 太长，就继续用递归字符分块细化。
            for sub in chunk_recursive(body.strip(), size=max_size, doc_id=docs):
                # 递归分块会把 section 标题信息丢掉，这里手动补回去。
                sub.metadata["section"] = title
                chunks.append(sub)
    return chunks


def load_markdown_dir(root: Path) -> list[Chunk]:
    # 遍历目录下所有 .md 文件，按标题分块后汇总。
    # path.stem 用文件名（不含扩展名）作为 doc_id，便于追溯来源。
    chunks: list[Chunk] = []
    for path in sorted(root.rglob("*.md")):
        doc_id = path.stem
        text = path.read_text(encoding="utf-8")
        for c in chunk_by_heading(text, docs=doc_id):
            # setdefault 只在 metadata 里还没有 source 时写入，避免覆盖已有信息。
            c.metadata.setdefault("source", str(path.relative_to(root)))
            chunks.append(c)
    return chunks


def stats(chunks: Iterable[Chunk]) -> dict[str, float]:
    # 统计分块结果的“健康度”：数量、平均长度、极端长度、空块、超长块。
    # 空块和 oversize 是最常见的两个质量红灯。
    sizes = [len(c.text) for c in chunks]
    if not sizes:
        return {"count": 0}
    return {
        "count": len(sizes),
        "avg": round(sum(sizes) / len(sizes), 1),
        "max": max(sizes),
        "min": min(sizes),
        "empty": sum(1 for s in sizes if s == 0),
        "oversize": sum(1 for s in sizes if s > 800),
    }
