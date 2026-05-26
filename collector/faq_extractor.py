"""
FAQ 提取器：从评论中挖掘可收录知识库的问答对。

两种模式：
  1. 规则模式（默认）：基于关键词匹配过滤包含问题/故障/咨询的评论
  2. LLM 模式（--use-llm）：调用大模型将评论生成标准化 FAQ

输出格式为 TXT，可直接放入 data/ 目录供 RAG 检索。
"""

import re
from dataclasses import dataclass, field


@dataclass
class Review:
    """评论/搜索结果的统一数据类。"""

    product_id: str = ""
    content: str = ""
    score: int = 0
    creation_time: str = ""
    nickname: str = ""
    user_level: str = ""
    product_color: str = ""
    after_comment: str = ""
    reply_content: str = ""
    useful_count: int = 0

    @property
    def full_text(self) -> str:
        parts = [self.content]
        if self.after_comment:
            parts.append(self.after_comment)
        if self.reply_content:
            parts.append(self.reply_content)
        return "\n".join(parts)

    @property
    def is_negative(self) -> bool:
        return self.score <= 2


# ============================================================================
# 规则模式：关键词分类
# ============================================================================

# 疑问/求助类 — 用户明确在问问题
QUESTION_KEYWORDS = [
    "怎么", "如何", "为什么", "什么原因", "怎么办", "能不能", "可以吗",
    "正常吗", "是不是坏了", "咋回事", "谁知道", "请教", "求助",
    "会不会", "行不行", "有没有", "需要吗", "要买吗", "有必要吗",
    "能用吗", "兼容吗", "支持吗", "不知道", "搞不懂", "不明白",
]

# 故障/问题类 — 用户描述了具体故障
ISSUE_KEYWORDS = [
    "故障", "坏了", "不行", "不能", "无法", "不工作", "停止",
    "卡住", "迷路", "找不到", "回不去", "充不上", "充不进",
    "报错", "异常", "失灵", "脱落", "漏水", "不出水",
    "吸力", "变小", "没劲", "不干净", "拖不干净", "扫不干净",
    "响声", "噪音", "异响", "太吵", "很响",
    "掉线", "连不上", "离线", "连不上wifi", "无法连接",
    "app", "配对", "连接失败", "不能用了",
    "缠绕", "卡住", "边刷", "主刷",
    "没反应", "开不了", "关机", "重启",
]

# 体验吐槽类 — 用户对使用体验不满意（可提炼为使用建议）
COMPLAINT_KEYWORDS = [
    "太厚", "太高", "进不去", "过不去", "翻不过", "上不去",
    "太大", "太小", "太重", "续航", "电池", "不够",
    "划痕", "刮花", "磨损", "不耐",
    "售后", "客服", "保修", "维修", "退换",
    "耗材", "贵", "不耐用", "用得快",
]

# 使用技巧类 — 用户分享了好方法
TIP_KEYWORDS = [
    "建议", "推荐", "技巧", "经验", "分享", "试了",
    "可以这样", "方法", "习惯", "设置", "模式",
    "档位", "水量", "定时", "划区", "禁区",
]


@dataclass
class FAQEntry:
    """一条 FAQ 条目。"""

    question: str
    answer: str = ""
    source: str = ""  # 来源：原始评论内容
    category: str = ""  # 分类：故障排查 / 使用方法 / 选购建议 / 维护保养


class RuleBasedFAQExtractor:
    """基于规则的 FAQ 提取器。

    从评论中识别包含问题/故障关键词的条目，自动分类并生成 FAQ。
    """

    def __init__(self):
        self._compile_patterns()

    def _compile_patterns(self):
        self.patterns = {
            "故障排查": re.compile("|".join(ISSUE_KEYWORDS)),
            "使用方法": re.compile("|".join(QUESTION_KEYWORDS)),
            "使用技巧": re.compile("|".join(TIP_KEYWORDS)),
            "售后体验": re.compile("|".join(COMPLAINT_KEYWORDS)),
        }

    def _classify(self, text: str) -> str | None:
        """根据关键词匹配分类，返回类别名或 None。"""
        for category, pattern in self.patterns.items():
            if pattern.search(text):
                return category
        return None

    def _extract_question(self, review: Review) -> str:
        """从评论中提取/推断问题。

        策略：
          1. 如果评论本身包含疑问句，直接取疑问句部分
          2. 否则根据评论描述的问题反向生成一个问句
        """
        text = review.content

        # 尝试匹配疑问句
        q_patterns = [
            r"([^。！？\n]*?[怎什为哪能可以真是不是会否搞][^。！？\n]*[？?])",
            r"([^。！？\n]*?[有谁知请][^。！？\n]*[？?])",
            r"([^。！？\n]*?正常吗[？?]?)",
            r"([^。！？\n]*?怎么办[？?]?)",
        ]
        for pat in q_patterns:
            m = re.search(pat, text)
            if m:
                return m.group(1).strip().rstrip("?？")

        # 没有疑问句，用关键词摘要作为问题
        if review.is_negative:
            issue_word = None
            for kw in ISSUE_KEYWORDS:
                if kw in text:
                    issue_word = kw
                    break
            if issue_word:
                return f"扫地机器人{issue_word}怎么办？"
            return "扫地机器人出现故障怎么办？"

        if any(kw in text for kw in TIP_KEYWORDS):
            return "扫地机器人有什么使用技巧？"

        return ""

    def _infer_answer(self, review: Review) -> str:
        """从评论及商家回复中提取答案线索。"""
        parts = []
        if review.content:
            parts.append(review.content)
        if review.reply_content:
            # 商家回复通常是解答，优先级更高
            parts.insert(0, f"【参考方案】{review.reply_content}")
        if review.after_comment:
            parts.append(f"【后续追踪】{review.after_comment}")
        return "\n".join(parts)

    def extract(self, reviews: list[Review]) -> list[FAQEntry]:
        """从评论列表中提取 FAQ 条目。"""
        faqs = []
        for review in reviews:
            text = review.full_text
            category = self._classify(text)
            if not category:
                continue

            question = self._extract_question(review)
            if not question:
                continue

            answer = self._infer_answer(review)
            faqs.append(
                FAQEntry(
                    question=question,
                    answer=answer,
                    source=f"京东商品 {review.product_id} 用户{review.nickname} 评论 (评分{review.score}星)",
                    category=category,
                )
            )
        return faqs

    def to_text(self, faqs: list[FAQEntry]) -> str:
        """将 FAQ 列表转为知识库可直接使用的 TXT 格式。"""
        lines = []
        for i, faq in enumerate(faqs, 1):
            lines.append(f"Q{i}: {faq.question}")
            lines.append(f"A{i}: {faq.answer}")
            lines.append(f"【分类】{faq.category}")
            lines.append(f"【来源】{faq.source}")
            lines.append("")
        return "\n".join(lines)


# ============================================================================
# LLM 模式：用大模型精炼 FAQ
# ============================================================================

FAQ_GENERATION_PROMPT = """你是一个扫地机器人领域的 FAQ 整理专家。我会给你一批从电商评论区收集的用户反馈，请你从中提炼出有价值的问答对。

要求：
1. 只提取与扫地机器人使用、故障、选购、维护相关的内容
2. 每个问答对的结构为：
   Q: [用户可能遇到的问题，用自然的口语表达]
   A: [基于评论和商家回复整理的专业解答，如果商家给出了有效方案则优先采用]
3. 过滤掉纯情绪发泄、无实质内容的评论
4. 同类问题可以合并，不要出现高度重复的问答
5. 用中文输出

输入评论数据：
{reviews_text}

请直接输出 FAQ，格式如下：
---
Q: 扫地机器人边刷不转了怎么办？
A: 首先检查边刷是否被毛发缠绕...（具体步骤）
---
"""


class LLMFaqExtractor:
    """基于 LLM 的 FAQ 提取器，需要大模型支持。"""

    def __init__(self, llm=None):
        """
        Args:
            llm: LangChain chat model 实例，不传则降级为规则模式
        """
        self.llm = llm
        self.rule_fallback = RuleBasedFAQExtractor()

    def extract(self, reviews: list[Review], batch_size: int = 30) -> list[FAQEntry]:
        """使用 LLM 从评论中提取 FAQ。

        当 LLM 不可用时自动降级为规则模式。
        """
        if not self.llm:
            print("[FAQExtractor] LLM 不可用，降级为规则模式")
            return self.rule_fallback.extract(reviews)

        # LLM 模式：分批处理
        all_faqs = []
        for i in range(0, len(reviews), batch_size):
            batch = reviews[i : i + batch_size]
            reviews_text = "\n---\n".join(
                f"用户({r.score}星): {r.full_text}" for r in batch
            )
            prompt = FAQ_GENERATION_PROMPT.format(reviews_text=reviews_text)
            try:
                response = self.llm.invoke(prompt)
                faqs = self._parse_llm_output(response.content, batch)
                all_faqs.extend(faqs)
            except Exception as e:
                print(f"[FAQExtractor] LLM 批次 {i // batch_size} 失败: {e}，降级为规则")
                all_faqs.extend(self.rule_fallback.extract(batch))
        return all_faqs

    def _parse_llm_output(self, text: str, source_reviews: list[Review]) -> list[FAQEntry]:
        """解析 LLM 输出的 FAQ 文本。"""
        faqs = []
        blocks = re.split(r"\n?---\n?", text)
        for block in blocks:
            q_match = re.search(r"Q:\s*(.+?)(?:\n|$)", block)
            a_match = re.search(r"A:\s*(.+?)(?:\n*(---|Q:|$))", block, re.DOTALL)
            if q_match and a_match:
                faqs.append(
                    FAQEntry(
                        question=q_match.group(1).strip(),
                        answer=a_match.group(1).strip(),
                        source=f"LLM 提取自 {len(source_reviews)} 条京东评论",
                        category="",
                    )
                )
        return faqs


# ============================================================================
# 统一入口
# ============================================================================

class FAQExtractor:
    """FAQ 提取统一入口。

    用法:
        extractor = FAQExtractor(llm=None)           # 规则模式
        extractor = FAQExtractor(llm=my_chat_model)  # LLM 模式
        faqs = extractor.extract(reviews)
        text = extractor.to_text(faqs)
    """

    def __init__(self, llm=None):
        if llm:
            self._extractor = LLMFaqExtractor(llm)
        else:
            self._extractor = RuleBasedFAQExtractor()

    def extract(self, reviews: list[Review]) -> list[FAQEntry]:
        return self._extractor.extract(reviews)

    def to_text(self, faqs: list[FAQEntry]) -> str:
        return self._extractor.to_text(faqs) if isinstance(self._extractor, RuleBasedFAQExtractor) else self._rule_formatter(faqs)

    @staticmethod
    def _rule_formatter(faqs: list[FAQEntry]) -> str:
        lines = []
        for i, faq in enumerate(faqs, 1):
            lines.append(f"Q{i}: {faq.question}")
            lines.append(f"A{i}: {faq.answer}")
            lines.append("")
        return "\n".join(lines)
