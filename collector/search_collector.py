"""
搜索引擎采集器：通过 Tavily Search API 从全网收集扫地机器人真实用户问题。

用法：
  python -m collector.search_collector
"""

import hashlib
import json
import os
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from dotenv import load_dotenv

load_dotenv()

TAVILY_API_KEY = os.getenv("TAVILY_API_KEY", "")


# ============================================================================
# 平台定向搜索后缀 — 加在搜索词后面能搜到更精准的问答内容
PLATFORM_SUFFIXES = {
    "zhihu": "site:zhihu.com",
    "tieba": "site:tieba.baidu.com",
    "xiaohongshu": "site:xiaohongshu.com",
    "smzdm": "site:smzdm.com",
}

# ============================================================================
SEARCH_QUERIES = {
    "故障排查": [
        "扫地机器人 常见故障",
        "扫地机器人 不工作 原因",
        "扫地机器人 充不上电",
        "扫地机器人 吸力变小",
        "扫地机器人 边刷不转",
        "扫地机器人 漏水 不出水",
        "扫地机器人 回充失败",
        "扫地机器人 异响 噪音大",
        "扫地机器人 连不上wifi",
        "扫地机器人 app连接失败",
        "扫地机器人 激光头 故障",
        "扫地机器人 悬崖传感器 误判",
        "扫地机器人 主刷缠绕 清理",
        "扫地机器人 拖地不出水 维修",
        "扫地机器人 开机没反应",
        "扫地机器人 地图丢失 重建",
        "扫地机器人 一直提示尘盒已满",
        "扫地机器人 漏水 水箱故障",
    ],
    "使用技巧": [
        "扫地机器人 使用技巧",
        "扫地机器人 日常维护",
        "扫地机器人 滤网清洗 频率",
        "扫地机器人 边刷更换 周期",
        "扫地机器人 水箱使用 注意事项",
        "扫地机器人 地图分区 设置",
        "扫地机器人 虚拟墙 怎么设置",
        "扫地机器人 地毯增压 模式",
        "扫地机器人 耗材更换 周期",
        "扫地机器人 拖布清洗 方法",
    ],
    "选购指南": [
        "扫地机器人 怎么选",
        "扫地机器人 性价比 推荐",
        "扫地机器人 养宠物 推荐",
        "扫地机器人 大户型和 小户型 区别",
        "扫拖一体机器人 选购建议",
        "科沃斯 石头 追觅 对比",
        "扫地机器人 避坑指南",
        "扫地机器人 后悔买 踩雷",
    ],
    "售后体验": [
        "扫地机器人 售后 维修 经历",
        "扫地机器人 保修期内 故障",
        "扫地机器人 退货 退换 经历",
        "扫地机器人 客服 投诉 经历",
        "扫地机器人 电池衰减 售后",
    ],
}

# 要抓取的域名列表（搜到的结果来自这些站更有价值）
VALUABLE_DOMAINS = [
    "zhihu.com",
    "smzdm.com",
    "tieba.baidu.com",
    "xiaohongshu.com",
    "bilibili.com",
    "douyin.com",
    "chiphell.com",
    "v2ex.com",
]

# 明显无关的域名/站点（地图、词典、翻译等）
IRRELEVANT_DOMAINS = [
    "earthol.com",
    "sj.qq.com",
    "baike.baidu.com",
    "ditu.baidu.com",
    "map.baidu.com",
    "translate.",
    "dict.",
]


@dataclass
class SearchResult:
    """搜索结果条目。"""

    title: str
    url: str
    snippet: str
    query: str = ""
    source_domain: str = ""

    def __post_init__(self):
        if not self.source_domain and self.url:
            try:
                from urllib.parse import urlparse
                self.source_domain = urlparse(self.url).netloc
            except Exception:
                pass

    @property
    def id(self) -> str:
        return hashlib.md5(self.url.encode()).hexdigest()[:12]


class SearchCollector:
    """基于 Tavily Search API 的评论收集器。

    用法:
        collector = SearchCollector()
        results = collector.collect_all(max_per_query=10)
        collector.save_results(results, "data/search_results.json")
    """

    def __init__(self, delay: float = 1.0):
        self.delay = delay
        self._client = None

    @property
    def client(self):
        if self._client is None:
            if not TAVILY_API_KEY:
                raise RuntimeError(
                    "未设置 TAVILY_API_KEY，请在 .env 文件中添加 TAVILY_API_KEY=your_key"
                )
            from tavily import TavilyClient
            self._client = TavilyClient(api_key=TAVILY_API_KEY)
        return self._client

    def _search_tavily(self, query: str, max_results: int = 10) -> list[SearchResult]:
        """Tavily Search API — 专为 AI Agent 设计的搜索引擎。"""
        try:
            resp = self.client.search(
                query=query,
                search_depth="advanced",
                max_results=max_results,
                include_raw_content=False,
                include_images=False,
                include_answer="advanced",
            )
        except Exception as e:
            print(f"  [Tavily] '{query[:40]}' 失败: {e}")
            return []

        results: list[SearchResult] = []

        # 1. Tavily 的综合答案（answer 字段），作为第一条结果
        answer = resp.get("answer", "")
        if answer:
            results.append(SearchResult(
                title=f"[AI 摘要] {query[:50]}",
                url="",
                snippet=answer,
                query=query,
                source_domain="tavily.ai",
            ))

        # 2. 普通搜索结果
        for item in resp.get("results", []):
            url = item.get("url", "")
            title = item.get("title", "")
            content = item.get("content", "")
            if not url:
                continue
            results.append(SearchResult(
                title=title,
                url=url,
                snippet=content,
                query=query,
            ))

        return results

    def search(self, query: str, max_results: int = 10) -> list[SearchResult]:
        """执行单次搜索。"""
        results = self._search_tavily(query, max_results)
        time.sleep(self.delay)
        return results

    def collect_by_category(
        self, category: str, max_per_query: int = 10, with_platforms: bool = True
    ) -> list[SearchResult]:
        """按类别收集搜索结果。

        Args:
            category: 类别名（见 SEARCH_QUERIES）
            max_per_query: 每个搜索词的结果数
            with_platforms: 是否追加平台定向搜索
        """
        queries = list(SEARCH_QUERIES.get(category, []))

        if with_platforms:
            core_queries = queries[: max(len(queries) // 2, 3)]
            for pq in core_queries:
                queries.append(f"{pq} {PLATFORM_SUFFIXES['zhihu']}")

        all_results: list[SearchResult] = []
        print(f"\n[类别] {category} ({len(queries)} 个搜索词)")
        for i, query in enumerate(queries):
            print(f"  [{i+1}/{len(queries)}] 搜索: {query[:60]}...")
            results = self.search(query, max_results=max_per_query)
            print(f"    → {len(results)} 条结果")
            all_results.extend(results)
        return all_results

    def collect_all(self, max_per_query: int = 10) -> dict[str, list[SearchResult]]:
        """全类别采集，返回 {类别: [结果]}。"""
        collected: dict[str, list[SearchResult]] = {}
        for category in SEARCH_QUERIES:
            collected[category] = self.collect_by_category(category, max_per_query)
        return collected

    def deduplicate(self, results: list[SearchResult]) -> list[SearchResult]:
        """按 URL 去重。"""
        seen: set[str] = set()
        unique: list[SearchResult] = []
        for r in results:
            if r.url not in seen:
                seen.add(r.url)
                unique.append(r)
        return unique

    def filter_relevant(self, results: list[SearchResult]) -> list[SearchResult]:
        """过滤明显无关的结果（地图、词典、应用商店等）。"""
        RELEVANCE_KW = [
            "扫地", "扫拖", "机器人", "清洁", "拖地", "吸尘",
            "尘盒", "边刷", "主刷", "滚刷", "滤网", "水箱", "拖布",
            "传感器", "激光", "导航", "避障", "回充", "充电座",
            "科沃斯", "石头", "追觅", "云鲸", "小米", "iRobot",
            "地宝", "扫拖一体", "洗地机", "智能清扫", "扫擦",
        ]
        filtered: list[SearchResult] = []
        for r in results:
            if any(d in r.source_domain for d in IRRELEVANT_DOMAINS):
                continue
            text = r.title + r.snippet + r.url
            if not any(kw in text for kw in RELEVANCE_KW):
                continue
            filtered.append(r)
        return filtered

    def filter_by_domain(
        self, results: list[SearchResult], domains: list[str] | None = None
    ) -> list[SearchResult]:
        """筛选来自指定域名的结果。"""
        if domains is None:
            domains = VALUABLE_DOMAINS
        return [r for r in results if any(d in r.source_domain for d in domains)]

    def to_review_dicts(self, results: list[SearchResult]) -> list[dict[str, Any]]:
        """将搜索结果转为与 FAQ 提取器兼容的格式。"""
        reviews: list[dict[str, Any]] = []
        for r in results:
            question = self._query_to_question(r.query)
            reviews.append({
                "product_id": "",
                "content": question,
                "score": 0,
                "creation_time": "",
                "nickname": f"全网搜索({r.source_domain})",
                "user_level": "",
                "product_color": r.title,
                "after_comment": r.snippet,
                "reply_content": r.url,
                "useful_count": 0,
            })
        return reviews

    @staticmethod
    def _query_to_question(query: str) -> str:
        """将搜索词转为自然问句。"""
        if query.endswith("?") or query.endswith("？") or query.endswith("吗"):
            return query
        replacements = [
            ("怎么选", "扫地机器人怎么选？"),
            ("对比", "扫地机器人各品牌之间有什么区别？"),
            ("推荐", "有哪些值得推荐的扫地机器人？"),
            ("经历", "扫地机器人的售后维修经历怎么样？"),
        ]
        for keyword, question in replacements:
            if keyword in query:
                return question
        if "什么" in query or "怎么" in query or "如何" in query:
            return f"{query}？"
        return f"{query}怎么办？"

    def to_faq_entries(self, results: list[SearchResult]) -> list[dict[str, str]]:
        """直接将搜索结果转为 FAQ 条目。

        每个搜索词生成 1 条 FAQ，合并该搜索词下最优质的结果作为答案。
        """
        grouped: dict[str, list[SearchResult]] = {}
        for r in results:
            grouped.setdefault(r.query, []).append(r)

        faqs: list[dict[str, str]] = []
        for query, items in grouped.items():
            best = sorted(
                items,
                key=lambda r: (
                    1 if any(d in r.source_domain for d in VALUABLE_DOMAINS) else 0,
                    len(r.snippet),
                ),
                reverse=True,
            )[:3]

            answer_parts = []
            sources = []
            for item in best:
                answer_parts.append(f"· {item.snippet[:200]}")
                sources.append(f"{item.title} ({item.url})")

            question = self._query_to_question(query)
            faqs.append({
                "question": question,
                "answer": "来自用户社区的反馈：\n" + "\n".join(answer_parts),
                "category": self._classify_query(query),
                "source_url": best[0].url if best else "",
                "source_title": " | ".join(sources[:2]),
            })
        return faqs

    @staticmethod
    def _classify_query(query: str) -> str:
        if any(kw in query for kw in ["故障", "不工作", "坏了", "无法", "不能", "充不上", "吸力", "漏水", "异响", "连不上", "报错", "失灵", "掉线", "没反应", "开不了"]):
            return "故障排查"
        if any(kw in query for kw in ["怎么选", "推荐", "对比", "性价比", "选购", "哪个好", "避坑", "踩雷"]):
            return "选购建议"
        if any(kw in query for kw in ["技巧", "维护", "清洗", "更换", "设置", "保养", "耗材", "周期"]):
            return "维护保养"
        if any(kw in query for kw in ["售后", "维修", "保修", "退货", "投诉", "客服", "经历"]):
            return "售后体验"
        return "使用方法"

    def save_results(
        self, collected: dict[str, list[SearchResult]], output_path: str
    ):
        """保存搜索结果到 JSON 文件。"""
        data: dict[str, list[dict[str, str]]] = {}
        for category, results in collected.items():
            data[category] = [
                {
                    "title": r.title,
                    "url": r.url,
                    "snippet": r.snippet,
                    "query": r.query,
                    "source_domain": r.source_domain,
                }
                for r in results
            ]

        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

        total = sum(len(v) for v in collected.values())
        print(f"\n[保存] {total} 条搜索结果 → {output_path}")

    @staticmethod
    def to_knowledge_base_text(
        collected: dict[str, list[SearchResult]]
    ) -> str:
        """将搜索结果直接转为知识库可用的文本格式。"""
        lines: list[str] = []
        idx = 0
        for category, results in collected.items():
            lines.append(f"\n## {category}\n")
            for r in results:
                idx += 1
                lines.append(f"### {idx}. {r.title}")
                lines.append(f"内容摘要: {r.snippet}")
                lines.append(f"来源: {r.url}")
                lines.append("")
        return "\n".join(lines)


def main():
    """独立运行搜索采集器。"""
    print("=" * 50)
    print("扫地机器人 FAQ 搜索引擎采集器 (Tavily)")
    print("=" * 50)

    collector = SearchCollector(delay=1.0)

    print("\n开始采集...")
    collected = collector.collect_all(max_per_query=8)

    total = sum(len(v) for v in collected.values())
    print(f"\n[统计] 共采集 {total} 条搜索结果")
    for cat, results in collected.items():
        print(f"  {cat}: {len(results)} 条")

    all_results: list[SearchResult] = []
    for results in collected.values():
        all_results.extend(results)
    unique = collector.deduplicate(all_results)
    print(f"  去重后: {len(unique)} 条")

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    json_path = f"data/search_{timestamp}.json"
    txt_path = f"data/knowledge_{timestamp}.txt"

    collector.save_results(collected, json_path)

    kb_text = collector.to_knowledge_base_text(collected)
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write(f"# 扫地机器人知识库（Tavily 采集，{datetime.now().strftime('%Y-%m-%d')}）\n")
        f.write(kb_text)
    print(f"[保存] 知识库文本 → {txt_path}")

    domain_counts: dict[str, int] = {}
    for r in unique:
        domain_counts[r.source_domain] = domain_counts.get(r.source_domain, 0) + 1
    print("\n[来源分布]")
    for domain, count in sorted(domain_counts.items(), key=lambda x: -x[1])[:10]:
        print(f"  {domain}: {count} 条")


if __name__ == "__main__":
    main()
