from langchain.agents import AgentState
from langchain.agents.middleware import before_model, wrap_tool_call, dynamic_prompt, ModelRequest
from langchain_core.tools import tool
from langgraph.runtime import Runtime
from langchain.tools.tool_node import ToolCallRequest
from typing import Callable
from langchain_core.messages import ToolMessage
from langgraph.types import Command
from ollama import Tool
from utils.logger_handler import logger
from utils.prompt_handler import load_report_prompts, load_system_prompts


@before_model
def log_before_model(state:AgentState, runtime:Runtime) -> None:    #在模型执行前输出日志
    logger.info(f"[before model]model即将调用,并附带{len(state["messages"])}条消息")

    logger.debug(f"[before model]{type(state["messages"][-1]).__name__}{state["messages"][-1].content}")

    return None


@wrap_tool_call
def wrap_tool_call(
    request:ToolCallRequest,
    handler:Callable[[ToolCallRequest], ToolMessage | Command],
    )-> ToolMessage | Command:
    logger.info(f"[tool monitor]工具执行：{request.tool_call["name"]}")
    logger.info(f"[tool monitor]工具参数：{request.tool_call["args"]}")
     
    try:
        result = handler(request)
        logger.info(f"[tool monitor]工具{request.tool_call["name"]}调用成功")
        if request.tool_call["name"] == "fill_context_for_report":
            request.runtime.context["report"] = True
        return result
    except Exception as e:
        logger.error(f"[tool monitor]工具{request.tool_call['name']}调用失败:{e}")
        raise e

@dynamic_prompt     # 每一次生成提示词前，都调用此函数
def switch_prompt_for_report(request:ModelRequest) -> str:
    logger.info(f"[dynamic prompt]当前是否为报告生成：{request.runtime.context.get('report',False)}")
    is_report=request.runtime.context.get("report",False)
    if is_report:
        return load_report_prompts()
    
    return load_system_prompts()


