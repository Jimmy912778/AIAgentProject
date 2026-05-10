"""
语义文本分割器 - 基于余弦相似度进行语义切分

通过计算相邻句子的嵌入向量余弦相似度，自动检测主题边界，
在语义不连续处进行切分，保证每个chunk的语义完整性和连贯性。
相比固定大小的递归分割，能显著减少跨主题的chunk碎片。
"""

import re
from typing import List, Optional

import numpy as np
from langchain_core.documents import Document
from model.factory import embed_model
from utils.logger_handler import logger


class SemanticTextSplitter:
    """基于余弦相似度的语义文本分割器"""

    def __init__(
        self,
        min_chunk_size: int = 100,
        max_chunk_size: int = 500,
        similarity_threshold: Optional[float] = None,
        similarity_factor: float = 1.2,
    ):
        """
        Args:
            min_chunk_size: 最小chunk字符数（低于此值不会在语义边界分割）
            max_chunk_size: 最大chunk字符数（超过此值强制分割）
            similarity_threshold: 语义相似度阈值，低于此值处分割。
                                 None 时自动计算：threshold = mean - factor * std
            similarity_factor: 自动阈值计算因子
        """
        self.min_chunk_size = min_chunk_size
        self.max_chunk_size = max_chunk_size
        self.similarity_threshold = similarity_threshold
        self.similarity_factor = similarity_factor

    @staticmethod
    def _split_into_sentences(text: str) -> List[str]:
        """将文本分割成句子，支持中英文标点"""
        text = text.strip()
        if not text:
            return []

        # 第一轮：按句子终结符分割
        sentences = re.split(r'(?<=[。！？.!?\n])', text)
        sentences = [s.strip() for s in sentences if s.strip()]

        # 如果结果太长（可能缺少句号），按逗号进一步分割
        merged = []
        for s in sentences:
            if len(s) > 300:
                parts = re.split(r'(?<=[，,;；])', s)
                merged.extend(p for p in parts if p.strip())
            else:
                merged.append(s)

        return merged if len(merged) > 1 else sentences if sentences else [text]

    @staticmethod
    def _cosine_similarity(vec1: List[float], vec2: List[float]) -> float:
        """计算两个向量的余弦相似度"""
        v1 = np.array(vec1, dtype=np.float64)
        v2 = np.array(vec2, dtype=np.float64)
        norm1 = np.linalg.norm(v1)
        norm2 = np.linalg.norm(v2)
        if norm1 < 1e-10 or norm2 < 1e-10:
            return 0.0
        return float(np.dot(v1, v2) / (norm1 * norm2))

    def _compute_similarities(self, sentences: List[str]) -> List[float]:
        """批量计算相邻句子的语义相似度"""
        if len(sentences) <= 1:
            return []

        try:
            embeddings = embed_model.embed_documents(sentences)
        except Exception as e:
            logger.error(f"获取句子嵌入向量失败: {e}")
            return []

        return [
            self._cosine_similarity(embeddings[i], embeddings[i + 1])
            for i in range(len(embeddings) - 1)
        ]

    def split_documents(self, documents: List[Document]) -> List[Document]:
        """分割文档列表"""
        all_chunks = []
        for doc in documents:
            try:
                chunks = self._split_document(doc)
                all_chunks.extend(chunks)
            except Exception as e:
                logger.error(f"分割文档失败: {e}", exc_info=True)
                all_chunks.append(doc)
        return all_chunks

    def _split_document(self, document: Document) -> List[Document]:
        text = document.page_content
        metadata = document.metadata

        if not text or not text.strip():
            return []

        sentences = self._split_into_sentences(text)

        if len(sentences) <= 1:
            return [Document(page_content=text.strip(), metadata=metadata.copy())]

        similarities = self._compute_similarities(sentences)
        if not similarities:
            return [Document(page_content=text.strip(), metadata=metadata.copy())]

        # 自动确定阈值
        if self.similarity_threshold is None:
            mean_sim = float(np.mean(similarities))
            std_sim = float(np.std(similarities))
            threshold = mean_sim - self.similarity_factor * std_sim
            logger.debug(
                f"语义分割阈值: mean={mean_sim:.4f}, std={std_sim:.4f}, threshold={threshold:.4f}"
            )
        else:
            threshold = self.similarity_threshold

        split_indices = self._find_split_points(sentences, similarities, threshold)

        chunks = []
        for i in range(len(split_indices) - 1):
            start, end = split_indices[i], split_indices[i + 1]
            chunk_text = "".join(sentences[start:end]).strip()
            if chunk_text:
                chunks.append(
                    Document(page_content=chunk_text, metadata=metadata.copy())
                )

        return chunks

    def _find_split_points(
        self,
        sentences: List[str],
        similarities: List[float],
        threshold: float,
    ) -> List[int]:
        split_indices = [0]
        current_size = 0

        for i, sim in enumerate(similarities):
            current_size += len(sentences[i])

            should_split = (
                sim < threshold and current_size >= self.min_chunk_size
            ) or current_size >= self.max_chunk_size

            if should_split:
                split_indices.append(i + 1)
                current_size = 0

        # 处理最后一段
        if split_indices[-1] < len(sentences):
            last_chunk_size = sum(
                len(sentences[j]) for j in range(split_indices[-1], len(sentences))
            )
            if last_chunk_size < self.min_chunk_size // 2 and len(split_indices) > 1:
                # 太小的尾部合并到前一段
                split_indices[-1] = len(sentences)
            else:
                split_indices.append(len(sentences))

        return split_indices
