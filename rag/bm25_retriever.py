"""
BM25检索器 - 基于词频与逆文档频率的经典稀疏检索算法

针对中文文本使用jieba分词，支持索引持久化与重建。
与向量检索形成互补：BM25擅长关键词精确匹配，向量检索擅长语义相似匹配。
"""

import json
import math
import os
from collections import Counter
from typing import Dict, List, Optional

import jieba
from langchain_core.documents import Document
from utils.logger_handler import logger


class BM25Retriever:
    """
    BM25检索器（Okapi BM25实现）

    使用方式：
        retriever = BM25Retriever(index_path="data/chunks_index.json")
        retriever.load_index()                    # 从磁盘加载已有索引
        retriever.add_documents(documents)        # 或使用新文档重建索引
        results = retriever.retrieve("查询文本", top_k=5)
    """

    def __init__(
        self,
        index_path: str = "data/chunks_index.json",
        k1: float = 1.5,
        b: float = 0.75,
    ):
        """
        Args:
            index_path: 文档索引持久化路径
            k1: BM25词频饱和参数（1.2~2.0，越大词频影响越大）
            b: BM25文档长度归一化参数（0~1，0表示不进行长度归一化）
        """
        self.index_path = index_path
        self.k1 = k1
        self.b = b

        self.documents: List[Document] = []
        self.doc_tokenized: List[List[str]] = []
        self.idf: Dict[str, float] = {}
        self.avgdl: float = 0.0
        self._loaded = False

    # ------------------------------------------------------------------
    # 公共接口
    # ------------------------------------------------------------------

    def add_documents(self, documents: List[Document]) -> None:
        """添加文档并重建BM25索引（会覆盖已有索引）"""
        self.documents = documents
        self._build_index()
        self._persist_chunks()
        self._loaded = True
        logger.info(
            f"BM25索引已重建，共 {len(documents)} 个文档，"
            f"词典大小 {len(self.idf)}，平均文档长度 {self.avgdl:.1f}"
        )

    def load_index(self) -> bool:
        """从磁盘加载文档并重建索引"""
        if not os.path.exists(self.index_path):
            logger.warning(f"BM25索引文件不存在: {self.index_path}")
            return False

        try:
            with open(self.index_path, "r", encoding="utf-8") as f:
                data = json.load(f)

            self.documents = [
                Document(
                    page_content=item["content"],
                    metadata=item.get("metadata", {}),
                )
                for item in data
            ]
            self._build_index()
            self._loaded = True
            logger.info(
                f"BM25索引已从 [{self.index_path}] 加载，"
                f"共 {len(self.documents)} 个文档"
            )
            return True
        except Exception as e:
            logger.error(f"加载BM25索引失败: {e}")
            return False

    def retrieve(self, query: str, top_k: int = 5) -> List[Document]:
        """检索与查询最相关的文档"""
        if not self._loaded or not self.documents:
            logger.warning("BM25索引为空，请先调用 add_documents() 或 load_index()")
            return []

        query_tokens = self._tokenize(query)
        if not query_tokens:
            return []

        # 计算每个文档的 BM25 得分
        scored: List[int] = []
        for i, doc_tokens in enumerate(self.doc_tokenized):
            score = self._bm25_score(query_tokens, doc_tokens)
            if score > 0:
                scored.append((i, score))

        # 按得分降序排列
        scored.sort(key=lambda x: x[1], reverse=True)

        # 返回 top_k
        results = []
        for idx, score in scored[:top_k]:
            doc = self.documents[idx]
            doc.metadata["bm25_score"] = round(score, 4)
            results.append(doc)

        return results

    # ------------------------------------------------------------------
    # 内部方法
    # ------------------------------------------------------------------

    @staticmethod
    def _tokenize(text: str) -> List[str]:
        """中文分词（搜索引擎模式，更细粒度）"""
        return list(jieba.cut_for_search(text))

    def _build_index(self) -> None:
        """根据 self.documents 重建BM25统计数据"""
        self.doc_tokenized = [
            self._tokenize(doc.page_content) for doc in self.documents
        ]

        # 平均文档长度
        doc_lengths = [len(tokens) for tokens in self.doc_tokenized]
        self.avgdl = sum(doc_lengths) / len(doc_lengths) if doc_lengths else 0.0

        # 文档频率（DF）：每个词出现在多少个文档中
        n_docs = len(self.doc_tokenized)
        df: Dict[str, int] = {}
        for tokens in self.doc_tokenized:
            for token in set(tokens):
                df[token] = df.get(token, 0) + 1

        # 逆文档频率（IDF）
        # BM25 的 IDF 公式: log(1 + (N - df + 0.5) / (df + 0.5))
        self.idf = {
            term: math.log(1 + (n_docs - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }

    def _bm25_score(self, query_tokens: List[str], doc_tokens: List[str]) -> float:
        """计算单篇文档的 BM25 得分"""
        doc_len = len(doc_tokens)
        tf = Counter(doc_tokens)

        score = 0.0
        for token in set(query_tokens):
            if token not in self.idf:
                continue

            idf_val = self.idf[token]
            tf_val = tf.get(token, 0)

            # BM25 词频饱和公式
            numerator = tf_val * (self.k1 + 1)
            denominator = tf_val + self.k1 * (
                1 - self.b + self.b * doc_len / self.avgdl
            )
            score += idf_val * numerator / denominator

        return score

    def _persist_chunks(self) -> None:
        """将文档块持久化到 JSON 文件"""
        os.makedirs(os.path.dirname(self.index_path), exist_ok=True)
        data = [
            {
                "index": i,
                "content": doc.page_content,
                "metadata": doc.metadata,
            }
            for i, doc in enumerate(self.documents)
        ]
        with open(self.index_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

        logger.info(f"文档块已持久化到 [{self.index_path}]")
