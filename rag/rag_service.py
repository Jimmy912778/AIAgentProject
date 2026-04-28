from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from rag.vector_store import VectorStore
from utils.config_handler import prompts_conf
from langchain_core.prompts import PromptTemplate
from model.factory import chat_model
from utils.path_tool import get_file_path
from utils.prompt_handler import load_rag_prompts

class RAGSummerizeService:
    def __init__(self):
        self.vector_store=VectorStore()
        self.retriever=self.vector_store.get_retriever()
        self.prompt_text=load_rag_prompts()
        self.prompt_template=PromptTemplate.from_template(self.prompt_text)
        self.model=chat_model
        self.chain=self._init_chain()

    def _init_chain(self):
        def print_prompt(full_prompt):
            print("="*20, full_prompt.to_string(), "="*20)
            return full_prompt
        chain = self.prompt_template | print_prompt | self.model | StrOutputParser()
        return chain

    def get_summerize(self,text):
        docs_from_retriver:list[Document]=self.retriever.invoke(input=text)
        context=""
        counter=0
        for doc in docs_from_retriver:
            counter+=1
            context+=f"【参考资料{counter}】：参考资料内容：{doc.page_content}| 参考元数据：{doc.metadata}\n"


        return self.chain.invoke(
            {
                "input":text, 
                "context":context
            }
        )
    
if __name__=="__main__":
    rag_service=RAGSummerizeService()
    print(rag_service.get_summerize("机器人为什么连不上网"))