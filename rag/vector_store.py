import os
from langchain_chroma import Chroma
from langchain_core.documents import Document
from utils.config_handler import chroma_conf
from model.factory import embed_model
from langchain_text_splitters import RecursiveCharacterTextSplitter
from utils.file_handler import get_file_md5_hex, listdir_with_allowed_type, pdf_loader, txt_loader
from utils.path_tool import get_file_path
from utils.logger_handler import logger

class VectorStore:
    def __init__(self):
        self.vector_store = Chroma(
            collection_name=chroma_conf["collection_name"],
            embedding_function = embed_model,
            persist_directory=chroma_conf["persist_directory"]
        )

        # 创建文本分割器实例
        self.spliter = RecursiveCharacterTextSplitter(
            chunk_size=chroma_conf["chunk_size"],
            chunk_overlap=chroma_conf["chunk_overlap"],
            separators=chroma_conf["separators"],
            length_function=len,
        )   
    def get_retriever(self):
        return self.vector_store.as_retriever(search_kwargs={"k": chroma_conf["k"]})
    
    def load_documents(self):
        """
        读取data文件夹下的所有文件，将每一个文件分割成小片段，并保存到向量库中
        同时将这每一个文件转为md5以去重
        :return:None
        """
        def check_md5(md5_value):
            '''检查传入的md5是否被处理过了'''
            if not os.path.exists(get_file_path(chroma_conf["md5_hex_store"])):
                return False
            with open(get_file_path(chroma_conf["md5_hex_store"]), "r") as f:
                for line in f:
                    md5 = line.strip()
                    if md5 == md5_value:
                        return True
            return False

        def save_md5(md5_value):
            '''保存md5到文件内'''
            if not os.path.exists(get_file_path(chroma_conf["md5_hex_store"])):
                os.makedirs(os.path.dirname(get_file_path(chroma_conf["md5_hex_store"])), exist_ok=True)
            with open(get_file_path(chroma_conf["md5_hex_store"]), "a") as f:
                f.write(md5_value + "\n")

        def get_file_documents(file_path):
            '''获取文件的所有文档'''
            if file_path.endswith(".pdf"):
                return pdf_loader(file_path)
            elif file_path.endswith(".txt"):
                return txt_loader(file_path)
            
            return []

        

        allowed_file_path = listdir_with_allowed_type(get_file_path(chroma_conf["data_path"]), chroma_conf["allow_konwledge_file_type"])
        for path in allowed_file_path:
            md5_value = get_file_md5_hex(path)
            if check_md5(md5_value):
                logger.info(f"文件{path}已处理过")
                continue    # 如果md5被处理过了，则跳过
            
            
            try:   
                documents :list[Document]= get_file_documents(path)
                if not documents:   # 如果没有文档，则跳过
                    logger.info(f"文件{path}没有文档")
                    continue

                spilted_documents = self.spliter.split_documents(documents)
                if not spilted_documents:   # 如果没有分片，则跳过
                    logger.info(f"文件{path}没有分片")
                    continue

                self.vector_store.add_documents(spilted_documents)  # 保存向量

                save_md5(md5_value)   # 保存md5

                logger.info(f"文件{path}处理成功")
            except Exception as e:
                # exc_info为True时，会记录详细的报错堆栈，如果为False则只记录错误信息
                logger.error(f"文件{path}处理失败:{str(e)}",exc_info=True)


if __name__ == "__main__":
    vector_store = VectorStore()
    vector_store.load_documents()
    retriver = vector_store.get_retriever()
    res = retriver.invoke(input={"测试"})

    print(res)