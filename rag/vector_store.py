import os
from typing import List

from langchain_chroma import Chroma
from langchain_core.documents import Document

from model.factory import embed_model
from rag.text_splitter import SemanticTextSplitter
from utils.config_handler import chroma_conf
from utils.file_handler import get_file_md5_hex, listdir_with_allowed_type, pdf_loader, txt_loader
from utils.logger_handler import logger
from utils.path_tool import get_file_path


class VectorStore:
    def __init__(self):
        self.vector_store = Chroma(
            collection_name=chroma_conf["collection_name"],
            embedding_function=embed_model,
            persist_directory=chroma_conf["persist_directory"],
        )

        # 语义文本分割器（替代原来的 RecursiveCharacterTextSplitter）
        self.text_splitter = SemanticTextSplitter(
            min_chunk_size=chroma_conf.get("min_chunk_size", 100),
            max_chunk_size=chroma_conf.get("max_chunk_size", 500),
            similarity_threshold=chroma_conf.get("similarity_threshold", None),
            similarity_factor=chroma_conf.get("similarity_factor", 1.2),
        )

    def get_retriever(self):
        return self.vector_store.as_retriever(search_kwargs={"k": chroma_conf["k"]})

    def load_documents(self) -> List[Document]:
        """
        读取 data 文件夹下的所有文件，使用语义分割器切割，
        保存到向量库并返回所有分割后的 Document 列表（供 BM25 建索引用）。
        """
        def check_md5(md5_value):
            if not os.path.exists(get_file_path(chroma_conf["md5_hex_store"])):
                return False
            with open(get_file_path(chroma_conf["md5_hex_store"]), "r") as f:
                for line in f:
                    if line.strip() == md5_value:
                        return True
            return False

        def save_md5(md5_value):
            md5_path = get_file_path(chroma_conf["md5_hex_store"])
            os.makedirs(os.path.dirname(md5_path), exist_ok=True)
            with open(md5_path, "a") as f:
                f.write(md5_value + "\n")

        def get_file_documents(file_path):
            if file_path.endswith(".pdf"):
                return pdf_loader(file_path)
            elif file_path.endswith(".txt"):
                return txt_loader(file_path)
            return []

        allowed_file_paths = listdir_with_allowed_type(
            get_file_path(chroma_conf["data_path"]), chroma_conf["allow_konwledge_file_type"]
        )

        all_chunks: List[Document] = []

        for path in allowed_file_paths:
            md5_value = get_file_md5_hex(path)
            if check_md5(md5_value):
                logger.info(f"文件[{path}]已处理过，跳过")
                continue

            try:
                documents: List[Document] = get_file_documents(path)
                if not documents:
                    logger.info(f"文件[{path}]无有效文档")
                    continue

                # ---- 使用语义分割器代替原来的 RecursiveCharacterTextSplitter ----
                spilted_documents = self.text_splitter.split_documents(documents)
                if not spilted_documents:
                    logger.info(f"文件[{path}]分割结果为空")
                    continue

                # 写入向量库
                self.vector_store.add_documents(spilted_documents)

                # 记录 MD5
                save_md5(md5_value)
                all_chunks.extend(spilted_documents)

                logger.info(
                    f"文件[{path}]处理成功，分割为 {len(spilted_documents)} 个语义块"
                )

            except Exception as e:
                logger.error(f"文件[{path}]处理失败: {e}", exc_info=True)

        return all_chunks

    def get_all_chunks(self) -> List[Document]:
        """
        从持久化的 ChromaDB 集合中读取所有文档。
        用于 BM25 重建索引时与向量库保持数据一致。
        """
        try:
            all_docs = self.vector_store.get(include=["documents", "metadatas"])
            documents = all_docs.get("documents", []) or []
            metadatas = all_docs.get("metadatas", []) or []
            ids = all_docs.get("ids", []) or []

            chunks = []
            for i, content in enumerate(documents):
                if content is not None and content.strip():
                    meta = metadatas[i] if i < len(metadatas) else {}
                    meta["chroma_id"] = ids[i] if i < len(ids) else None
                    chunks.append(Document(page_content=content, metadata=meta))

            logger.info(f"从 ChromaDB 读取了 {len(chunks)} 个文档块")
            return chunks

        except Exception as e:
            logger.error(f"从 ChromaDB 读取文档块失败: {e}")
            return []


if __name__ == "__main__":
    vs = VectorStore()
    chunks = vs.load_documents()
    print(f"总共处理 {len(chunks)} 个语义块")
