"""
RAG 核心服务 - 企业级检索增强生成

LLM 查询重写 → BM25 + 向量双通道多查询检索 →
RRF 融合 → Cross-Encoder 重排序 → LLM 生成

Pipeline:
    Query → QueryRewriter ─→ [变体1, 变体2, 变体3]
                                │       │       │
              BM25Retriever ─────┼───────┼───────┤
              VectorStore   ─────┤       │       │
                                ↓       ↓       ↓
                           RRF Fusion → CrossEncoder Rerank → LLM 生成
"""

from typing import List

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate

from model.factory import chat_model
from rag.bm25_retriever import BM25Retriever
from rag.query_rewriter import QueryRewriter
from rag.reranker import CrossEncoderReranker
from rag.vector_store import VectorStore
from utils.config_handler import chroma_conf
from utils.logger_handler import logger
from utils.path_tool import get_file_path
from utils.prompt_handler import load_rag_prompts


class RAGSummarizeService:
    """
    企业级 RAG 问答服务

    集成语义切分、混合检索（BM25 + Vector）、Cross-Encoder 重排序，
    提供高质量的检索增强生成能力。
    """

    def __init__(self):
        # ---- 配置 ----
        self.vector_top_k = chroma_conf.get("vector_top_k", 6)
        self.bm25_top_k = chroma_conf.get("bm25_top_k", 6)
        self.fuse_top_k = chroma_conf.get("fuse_top_k", 6)
        self.rerank_top_k = chroma_conf.get("rerank_top_k", 3)
        self.bm25_index_path = chroma_conf.get("bm25_index_path", "data/chunks_index.json")
        self.auto_load_documents = chroma_conf.get("auto_load_documents", True)

        # ---- 查询重写 ----
        self.enable_query_rewriting = chroma_conf.get("enable_query_rewriting", True)
        self.query_rewrite_variants = chroma_conf.get("query_rewrite_variants", 3)
        self.query_rewrite_fuse_top_k = chroma_conf.get("query_rewrite_fuse_top_k", 10)
        self.query_rewriter = QueryRewriter(variant_count=self.query_rewrite_variants) \
            if self.enable_query_rewriting else None

        # ---- 初始化组件 ----
        self.vector_store = VectorStore()

        # BM25 检索器
        self.bm25_retriever = BM25Retriever(
            index_path=get_file_path(self.bm25_index_path),
            k1=1.5,
            b=0.75,
        )

        # Cross-Encoder 重排序器
        reranker_model = chroma_conf.get("reranker_model", None)
        self.reranker = CrossEncoderReranker(
            model_name=reranker_model if reranker_model else None,
            top_k=self.rerank_top_k,
        )

        # ---- 文档索引初始化 ----
        self._ensure_index()

        # ---- LLM 链 ----
        self.prompt_text = load_rag_prompts()
        self.prompt_template = PromptTemplate.from_template(self.prompt_text)
        self.model = chat_model
        self.chain = self._init_chain()

    def _init_chain(self):
        chain = self.prompt_template | self.model | StrOutputParser()
        return chain

    def _ensure_index(self) -> None:
        """
        确保 BM25 和向量索引都已就绪。
        优先从磁盘加载 BM25 索引；若不存在则加载/重建文档。
        """
        bm25_loaded = self.bm25_retriever.load_index()

        if not bm25_loaded and self.auto_load_documents:
            logger.info("BM25 索引不存在，开始加载文档...")
            chunks = self.vector_store.load_documents()

            if chunks:
                self.bm25_retriever.add_documents(chunks)
            else:
                # 可能是已有索引但只是没有新文档，尝试从 ChromaDB 恢复
                logger.info("无新文档，尝试从 ChromaDB 恢复已有索引...")
                existing_chunks = self.vector_store.get_all_chunks()
                if existing_chunks:
                    self.bm25_retriever.add_documents(existing_chunks)
                else:
                    logger.warning("向量库为空，请确保 data/ 目录下有知识文档")

    # ------------------------------------------------------------------
    # 核心检索 Pipeline
    # ------------------------------------------------------------------

    def _hybrid_retrieve(self, query: str) -> List[Document]:
        """
        双通道混合检索（BM25 + Vector）

        分别从 BM25 和向量库检索，然后用 Reciprocal Rank Fusion 融合。
        """
        # 1. 向量检索
        vector_docs = self.vector_store.get_retriever().invoke(query)
        logger.debug(f"向量检索召回: {len(vector_docs)} 条")

        # 2. BM25 检索
        bm25_docs = self.bm25_retriever.retrieve(query, top_k=self.bm25_top_k)
        logger.debug(f"BM25 检索召回: {len(bm25_docs)} 条")

        # 3. RRF 融合
        fused = self._reciprocal_rank_fusion(
            vector_docs, bm25_docs, top_k=self.fuse_top_k
        )
        logger.debug(f"RRF 融合后: {len(fused)} 条")

        return fused

    @staticmethod
    def _reciprocal_rank_fusion(
        list1: List[Document],
        list2: List[Document],
        top_k: int,
        k: int = 60,
    ) -> List[Document]:
        """
        Reciprocal Rank Fusion (RRF) 融合算法

        将两个排序列表按倒数排名融合，能有效平衡精度和召回。
        RRF 得分 = Σ 1/(k + rank_i)，其中 rank_i 是文档在第 i 个列表中的排名。

        Args:
            list1: 第一个排序列表（向量检索结果）
            list2: 第二个排序列表（BM25 检索结果）
            top_k: 融合后保留的 top_k 结果
            k: RRF 常数（通常 60），控制排名权重衰减速度

        Returns:
            融合后的 Document 列表（按 RRF 得分降序）
        """
        # 用 page_content 作为唯一标识符进行合并
        seen: dict[str, dict] = {}

        for rank, doc in enumerate(list1, start=1):
            key = doc.page_content[:100]  # 用内容前缀作为键
            seen[key] = {
                "doc": doc,
                "rrf_score": 1.0 / (k + rank),
                "content": doc.page_content,
                "metadata": doc.metadata,
            }

        for rank, doc in enumerate(list2, start=1):
            key = doc.page_content[:100]
            if key in seen:
                seen[key]["rrf_score"] += 1.0 / (k + rank)
            else:
                seen[key] = {
                    "doc": doc,
                    "rrf_score": 1.0 / (k + rank),
                    "content": doc.page_content,
                    "metadata": doc.metadata,
                }

        # 按 RRF 得分降序排序
        sorted_items = sorted(seen.values(), key=lambda x: x["rrf_score"], reverse=True)

        # 返回 top_k
        results = []
        for item in sorted_items[:top_k]:
            doc = Document(
                page_content=item["content"],
                metadata=item["metadata"],
            )
            doc.metadata["rrf_score"] = round(item["rrf_score"], 4)
            results.append(doc)

        return results

    # ------------------------------------------------------------------
    # 公开接口
    # ------------------------------------------------------------------

    def get_summarize(self, query: str) -> str:
        """
        完整 RAG Pipeline：查询重写 → 检索 → 融合 → 重排序 → 生成

        Args:
            query: 用户问题

        Returns:
            LLM 生成的回答文本
        """
        if not query or not query.strip():
            return "请输入有效的问题。"

        # ---- Step 0: 查询重写（多查询检索） ----
        if self.enable_query_rewriting and self.query_rewriter:
            query_variants = self.query_rewriter.rewrite(query)
            candidates = self._multi_query_retrieve(query_variants)
        else:
            candidates = self._hybrid_retrieve(query)

        if not candidates:
            logger.info("未检索到相关文档，直接使用 LLM 生成")
            return self.chain.invoke({"input": query, "context": "未检索到相关参考资料。"})

        # ---- Step 2: Cross-Encoder 重排序 ----
        reranked = self.reranker.rerank(query, candidates, top_k=self.rerank_top_k)
        logger.info(
            f"重排序完成: {len(candidates)} 候选 → {len(reranked)} 最终"
        )

        # ---- Step 3: 构建上下文 ----
        context = self._build_context(reranked)

        # ---- Step 4: LLM 生成 ----
        return self.chain.invoke({"input": query, "context": context})

    def _multi_query_retrieve(self, queries: list[str]) -> List[Document]:
        """
        多查询检索：对每个变体独立执行混合检索，RRF 融合去重。

        相比单查询检索，多查询能从不同角度召回文档，
        显著提升口语化/模糊查询的召回率。
        """
        all_docs: list[list[Document]] = []
        for q in queries:
            docs = self._hybrid_retrieve(q)
            all_docs.append(docs)
            logger.debug(f"[MultiQuery] '{q[:40]}...' → {len(docs)} 条")

        # 多列表 RRF 融合
        fused = self._multi_list_rrf(all_docs, top_k=self.query_rewrite_fuse_top_k)
        logger.info(f"[MultiQuery] {len(queries)} 个变体 → RRF 融合后 {len(fused)} 条候选")
        return fused

    @staticmethod
    def _multi_list_rrf(
        doc_lists: list[list[Document]],
        top_k: int,
        k: int = 60,
    ) -> List[Document]:
        """
        对多个排序列表执行 RRF 融合。

        RRF 得分 = Σ 1/(k + rank_i)，rank_i 是文档在第 i 个列表中的排名。
        """
        seen: dict[str, dict] = {}

        for doc_list in doc_lists:
            for rank, doc in enumerate(doc_list, start=1):
                key = doc.page_content[:100]
                if key in seen:
                    seen[key]["rrf_score"] += 1.0 / (k + rank)
                else:
                    seen[key] = {
                        "doc": doc,
                        "rrf_score": 1.0 / (k + rank),
                        "content": doc.page_content,
                        "metadata": doc.metadata,
                    }

        sorted_items = sorted(seen.values(), key=lambda x: x["rrf_score"], reverse=True)

        results = []
        for item in sorted_items[:top_k]:
            doc = Document(
                page_content=item["content"],
                metadata=item["metadata"],
            )
            doc.metadata["rrf_score"] = round(item["rrf_score"], 4)
            results.append(doc)

        return results

    @staticmethod
    def _build_context(documents: List[Document]) -> str:
        """将文档列表格式化为 LLM 上下文"""
        parts = []
        for i, doc in enumerate(documents, start=1):
            score_info = []
            for key in ("rerank_score", "rrf_score", "bm25_score"):
                val = doc.metadata.get(key)
                if val is not None:
                    score_info.append(f"{key}={val}")
            score_str = f" [{' '.join(score_info)}]" if score_info else ""

            source = doc.metadata.get("source", doc.metadata.get("file_path", ""))
            source_str = f" (来源: {source})" if source else ""

            parts.append(
                f"【参考资料{i}】{score_str}{source_str}:\n"
                f"{doc.page_content}"
            )

        return "\n\n---\n\n".join(parts)


if __name__ == "__main__":
    service = RAGSummarizeService()
    result = service.get_summarize("机器人为什么总是突然关机？")
    print(f"\n{'='*60}\n回答:\n{result}")
