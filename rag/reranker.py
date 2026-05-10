"""
Cross-Encoder 重排序器

对混合检索（BM25 + 向量检索）的召回结果进行精细化的语义重排序。
Cross-Encoder 同时编码查询和候选文档，计算更精确的相关性得分，
显著提升最终返回给LLM的上下文质量。

使用模型：BAAI/bge-reranker-v2-m3（支持中英双语，轻量级）
"""

from typing import Any, Dict, List, Optional

from dotenv import load_dotenv
import numpy as np
from langchain_core.documents import Document
from utils.logger_handler import logger

load_dotenv()


class CrossEncoderReranker:
    """
    Cross-Encoder 重排序器

    将 query 与每个候选文档拼接后输入模型，得到更精准的相关性评分。
    相比向量检索的余弦相似度（只编码query和doc各自语义），
    Cross-Encoder 可以捕捉 query 与 doc 之间的细粒度交互。

    支持 HuggingFace 上的 cross-encoder 模型，默认使用 BAAI/bge-reranker-v2-m3。
    支持在 GPU 不可用时自动回退到 CPU。
    """

    def __init__(
        self,
        model_name: Optional[str] = "BAAI/bge-reranker-v2-m3",
        device: Optional[str] = None,
        batch_size: int = 32,
        use_fp16: bool = False,
        top_k: int = 3,
    ):
        """
        Args:
            model_name: Cross-Encoder 模型名称或路径。为 None 时使用基于嵌入向量的轻量重排序
            device: 运行设备（"cuda", "cpu", "auto"）。None 时自动选择
            batch_size: 批处理大小
            use_fp16: 是否使用混合精度（仅 GPU 有效）
            top_k: 最终保留的结果数
        """
        self.model_name = model_name
        self.batch_size = batch_size
        self.top_k = top_k
        self._model = None
        self._tokenizer = None
        self._device = device
        self._use_fp16 = use_fp16
        self._initialized = False

    def _initialize(self) -> None:
        """懒初始化模型"""
        if self._initialized:
            return

        if self.model_name is None:
            # 无模型模式：使用嵌入向量的余弦相似度作为轻量重排序
            self._initialized = True
            logger.info("重排序器使用轻量模式（基于嵌入向量余弦相似度）")
            return

        try:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            # 自动选择设备
            device = self._resolve_device()
            self._device = device

            logger.info(
                f"加载 Cross-Encoder 模型: {self.model_name} (device: {device})"
            )

            self._tokenizer = AutoTokenizer.from_pretrained(
                self.model_name, trust_remote_code=True
            )
            self._model = AutoModelForSequenceClassification.from_pretrained(
                self.model_name, trust_remote_code=True
            )
            self._model.to(device)
            self._model.eval()

            if self._use_fp16 and self._device.startswith("cuda"):
                self._model.half()

            self._initialized = True
            logger.info("Cross-Encoder 模型加载成功")

        except ImportError as e:
            logger.warning(
                f"缺少依赖 ({e})，回退到轻量重排序模式。"
                f"如需完整功能请安装: pip install torch transformers"
            )
            self.model_name = None
            self._initialized = True
        except Exception as e:
            logger.error(f"加载 Cross-Encoder 模型失败: {e}，使用轻量模式")
            self.model_name = None
            self._initialized = True

    def _resolve_device(self) -> str:
        """解析设备"""
        if self._device and self._device != "auto":
            return self._device
        try:
            import torch

            if torch.cuda.is_available():
                return "cuda:0"
            return "cpu"
        except ImportError:
            return "cpu"

    def rerank(
        self,
        query: str,
        documents: List[Document],
        top_k: Optional[int] = None,
    ) -> List[Document]:
        """
        对候选文档进行重排序

        Args:
            query: 用户查询
            documents: 候选文档列表（来自 BM25 + 向量检索的混合结果）
            top_k: 最终返回的文档数量，默认使用 self.top_k

        Returns:
            按相关性降序排列的文档列表（包含 rerank_score 元数据）
        """
        if not documents:
            return []

        self._initialize()
        k = top_k if top_k is not None else self.top_k
        k = min(k, len(documents))

        # 计算相关性得分
        scores = self._score_documents(query, documents)

        # 按得分降序排列
        scored_docs = list(zip(documents, scores))
        scored_docs.sort(key=lambda x: x[1], reverse=True)

        # 取 top_k 并记录分数
        results = []
        for i in range(k):
            doc, score = scored_docs[i]
            doc.metadata["rerank_score"] = round(float(score), 4)
            results.append(doc)

        return results

    def _score_documents(
        self, query: str, documents: List[Document]
    ) -> List[float]:
        """计算每个文档与查询的相关性得分"""
        if self.model_name is None:
            return self._lightweight_score(query, documents)

        return self._model_score(query, documents)

    def _model_score(
        self, query: str, documents: List[Document]
    ) -> List[float]:
        """使用 Cross-Encoder 模型评分"""
        try:
            import torch

            pairs = [[query, doc.page_content] for doc in documents]
            all_scores = []

            # 分批处理
            for i in range(0, len(pairs), self.batch_size):
                batch_pairs = pairs[i: i + self.batch_size]

                inputs = self._tokenizer(
                    batch_pairs,
                    padding=True,
                    truncation=True,
                    max_length=512,
                    return_tensors="pt",
                ).to(self._device)

                with torch.no_grad():
                    outputs = self._model(**inputs)
                    batch_scores = outputs.logits.squeeze(-1).cpu().numpy()

                if batch_scores.ndim == 0:
                    batch_scores = [float(batch_scores)]
                else:
                    batch_scores = batch_scores.tolist()

                all_scores.extend(batch_scores)

            return all_scores

        except Exception as e:
            logger.error(f"Cross-Encoder 评分失败: {e}，回退到轻量模式")
            return self._lightweight_score(query, documents)

    def _lightweight_score(
        self, query: str, documents: List[Document]
    ) -> List[float]:
        """
        轻量重排序：使用 query 与文档的嵌入向量余弦相似度

        当 Cross-Encoder 模型不可用时作为回退方案。
        """
        try:
            from model.factory import embed_model

            query_embedding = embed_model.embed_query(query)
            doc_texts = [doc.page_content for doc in documents]
            doc_embeddings = embed_model.embed_documents(doc_texts)

            scores = []
            for doc_emb in doc_embeddings:
                sim = self._cosine_similarity(query_embedding, doc_emb)
                scores.append(sim)

            return scores

        except Exception as e:
            logger.error(f"轻量重排序失败: {e}")
            return [0.0] * len(documents)

    @staticmethod
    def _cosine_similarity(vec1: List[float], vec2: List[float]) -> float:
        v1 = np.array(vec1, dtype=np.float64)
        v2 = np.array(vec2, dtype=np.float64)
        norm1 = np.linalg.norm(v1)
        norm2 = np.linalg.norm(v2)
        if norm1 < 1e-10 or norm2 < 1e-10:
            return 0.0
        return float(np.dot(v1, v2) / (norm1 * norm2))
