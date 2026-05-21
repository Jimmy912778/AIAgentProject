import yaml
from .path_tool import get_file_path

def log_rag_config(config_path: str = get_file_path("config/rag.yml"),encoding: str = "utf-8" ):
    with open(config_path, "r", encoding=encoding) as f:
        return yaml.load(f, Loader=yaml.FullLoader)
    
def log_agent_config(config_path: str = get_file_path("config/agent.yml"),encoding: str = "utf-8" ):
    with open(config_path, "r", encoding=encoding) as f:
        return yaml.load(f, Loader=yaml.FullLoader)
    
def log_chroma_config(config_path: str = get_file_path("config/chroma.yml"),encoding: str = "utf-8" ):
    with open(config_path, "r", encoding=encoding) as f:
        return yaml.load(f, Loader=yaml.FullLoader)
    
def log_prompts_config(config_path: str = get_file_path("config/prompts.yml"),encoding: str = "utf-8" ):
    with open(config_path, "r", encoding=encoding) as f:
        return yaml.load(f, Loader=yaml.FullLoader)
    
def log_guardrails_config(config_path: str = get_file_path("config/guardrails.yml"), encoding: str = "utf-8"):
    with open(config_path, "r", encoding=encoding) as f:
        return yaml.load(f, Loader=yaml.FullLoader)

rag_conf=log_rag_config()
agent_conf=log_agent_config()
chroma_conf=log_chroma_config()
prompts_conf=log_prompts_config()
guardrails_conf=log_guardrails_config()

if __name__ == '__main__':
    print(rag_conf["chat_model_name"])