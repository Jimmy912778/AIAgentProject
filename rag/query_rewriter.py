"""
查询重写器 —— 在 RAG 检索前用 LLM 将口语化查询改写为多个检索优化的查询变体

技术参考：Multi-Query Retrieval / RAG Fusion
流程：
   原始Query → LLM生成N个变体 → 每个变体独立检索 → RRF融合去重 → 重排序
"""

from model.factory import chat_model
from utils.logger_handler import logger
from utils.prompt_handler import load_query_rewrite_prompt


_DEFAULT_VARIANT_COUNT = 3


class QueryRewriter:
    """使用 LLM 将用户原始问题改写为多条检索优化查询"""

    def __init__(self, variant_count: int = _DEFAULT_VARIANT_COUNT):
        self.variant_count = variant_count
        self.prompt_template = load_query_rewrite_prompt()

    def rewrite(self, query: str) -> list[str]:
        """
        将单条原始查询改写为多个检索变体。

        Args:
            query: 用户原始问题

        Returns:
            变体列表，第一个元素永远是原始 query（保留原意图），
            后续为 LLM 生成的改写变体。
            如果 LLM 调用失败，返回只包含原始 query 的列表。
        """
        if not query or not query.strip():
            return [query]

        try:
            prompt = self.prompt_template.format(query=query)
            response = chat_model.invoke([{"role": "user", "content": prompt}])
            content = response.content.strip() if hasattr(response, "content") else str(response)

            variants = self._parse_response(content, self.variant_count)

            if not variants:
                logger.warning("[QueryRewriter] LLM 未生成有效变体，使用原始查询")
                return [query]

            # 原始 query 放在第一位，保证至少有一个检索视角与用户意图完全一致
            # 后续变体去重（排除与原始 query 相同的）
            deduped = [query]
            for v in variants:
                if v != query and v not in deduped:
                    deduped.append(v)

            logger.info(f"[QueryRewriter] 生成 {len(deduped)} 个查询变体（含原始）")
            for i, v in enumerate(deduped):
                logger.debug(f"[QueryRewriter]   [{i}] {v}")

            return deduped

        except Exception as e:
            logger.warning(f"[QueryRewriter] 查询重写失败: {e}")
            return [query]

    @staticmethod
    def _parse_response(content: str, expected_count: int) -> list[str]:
        """解析 LLM 返回的换行分隔变体列表"""
        lines = []
        for line in content.split("\n"):
            stripped = line.strip()
            # 去除常见的编号前缀和符号
            stripped = stripped.lstrip("0123456789.-) ①②③➊➋➌*#")
            stripped = stripped.strip()
            # 跳过太短的行和明显不是查询的行
            if len(stripped) >= 3:
                lines.append(stripped)
        return lines[:expected_count]
