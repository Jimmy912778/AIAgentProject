"""
评论采集 + FAQ 提取模块

数据来源：Tavily Search API（覆盖知乎/贴吧/小红书/B站等全网平台）
"""

from collector.faq_extractor import FAQEntry, FAQExtractor, Review
from collector.search_collector import SearchCollector, SearchResult

__all__ = [
    "SearchCollector", "SearchResult",
    "FAQExtractor", "FAQEntry", "Review",
]
