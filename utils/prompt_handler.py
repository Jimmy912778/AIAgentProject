from .config_handler import prompts_conf
from .path_tool import get_file_path
from .logger_handler import logger

def load_system_prompts():
    try:
        system_prompt_path = get_file_path(prompts_conf["main_prompt_path"])
        
    except KeyError as e:
        logger.error(f"[load_system_prompts]在yaml配置项中没有main_prompt_path配置项")
        raise e
        
    try:
        return open(system_prompt_path, "r", encoding="utf-8").read()
    except Exception as e:
        logger.error(f"[load_system_prompts]在加载系统提示语时发生错误:{e}")
        raise e
    
def load_rag_prompts():
    try:
        rag_prompt_path = get_file_path(prompts_conf["rag_summarize_prompt_path"])
        
    except KeyError as e:
        logger.error(f"[load_rag_prompts]在yaml配置项中没有rag_summarize_prompt_path配置项")
        raise e
        
    try:
        return open(rag_prompt_path, "r", encoding="utf-8").read()
    except Exception as e:
        logger.error(f"[load_rag_prompts]在加载系统提示语时发生错误:{e}")
        raise e

def load_report_prompts():
    try:
        report_prompt_path = get_file_path(prompts_conf["report_prompt_path"])

    except KeyError as e:
        logger.error(f"[load_report_prompts]在yaml配置项中没有report_prompt_path配置项")
        raise e

    try:
        return open(report_prompt_path, "r", encoding="utf-8").read()
    except Exception as e:
        logger.error(f"[load_report_prompts]在加载系统提示语时发生错误:{e}")
        raise e

def load_memory_extraction_prompt():
    try:
        prompt_path = get_file_path(prompts_conf["memory_extraction_prompt_path"])
    except KeyError as e:
        logger.error(f"[load_memory_extraction_prompt]配置项缺少memory_extraction_prompt_path")
        raise e
    try:
        return open(prompt_path, "r", encoding="utf-8").read()
    except Exception as e:
        logger.error(f"[load_memory_extraction_prompt]加载失败:{e}")
        raise e

def load_query_rewrite_prompt():
    try:
        prompt_path = get_file_path(prompts_conf["query_rewrite_prompt_path"])
    except KeyError as e:
        logger.error(f"[load_query_rewrite_prompt]配置项缺少query_rewrite_prompt_path")
        raise e
    try:
        return open(prompt_path, "r", encoding="utf-8").read()
    except Exception as e:
        logger.error(f"[load_query_rewrite_prompt]加载失败:{e}")
        raise e

def load_router_prompt():
    try:
        prompt_path = get_file_path(prompts_conf["router_prompt_path"])
    except KeyError as e:
        logger.error(f"[load_router_prompt]配置项缺少router_prompt_path")
        raise e
    try:
        return open(prompt_path, "r", encoding="utf-8").read()
    except Exception as e:
        logger.error(f"[load_router_prompt]加载失败:{e}")
        raise e
    


