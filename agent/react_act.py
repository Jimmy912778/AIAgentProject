from langchain.agents import create_agent
from langchain_core.messages import AIMessage, ToolMessage
from utils.prompt_handler import load_system_prompts
from model.factory import chat_model
from agent.tools.middleware import log_before_model, wrap_tool_call, switch_prompt_for_report
from agent.tools.agent_tools import rag_summarize, get_weather, get_user_location, get_user_id, get_current_month, fetch_external_data, fill_context_for_report


class ReactAgent:
    def __init__(self):
        self.agent = create_agent(
            model=chat_model,
            tools=[rag_summarize, get_weather, get_user_location, get_user_id, get_current_month, fetch_external_data, fill_context_for_report],
            middleware=[log_before_model, wrap_tool_call, switch_prompt_for_report],
            system_prompt=load_system_prompts()
        )

    @staticmethod
    def _split_content(text: str, chunk_size: int = 5):
        """将内容切成小块，实现类流式效果"""
        i = 0
        while i < len(text):
            yield text[i:i + chunk_size]
            i += chunk_size

    def execute_stream(self, query):
        input_dict = {
            "messages": [
                {
                    "role": "user",
                    "content": query,
                }
            ]
        }

        res = self.agent.stream(
            input_dict,
            stream_mode="values",
            context={"report": False}
        )

        seen_tool_call = False
        last_msg_idx = -1  # 记录已处理的消息索引

        for event in res:
            # stream_mode="values" 产生 dict，包含完整状态
            if not isinstance(event, dict):
                continue

            messages = event.get("messages", [])
            if not messages:
                continue

            # 只处理新增的消息
            for i in range(last_msg_idx + 1, len(messages)):
                msg = messages[i]
                last_msg_idx = i

                # 跳过用户消息
                if getattr(msg, "type", "") == "human":
                    continue

                if isinstance(msg, AIMessage):
                    content = msg.content or ""
                    tool_calls = getattr(msg, 'tool_calls', []) or []

                    if tool_calls:
                        seen_tool_call = True
                        if content:
                            for small in self._split_content(content):
                                yield {"type": "thinking", "content": small}
                    elif seen_tool_call:
                        # 在工具调用之后 → 最终回复
                        if content:
                            for small in self._split_content(content):
                                yield {"type": "response", "content": small}
                    else:
                        # 首次模型返回，尚无工具调用
                        if content:
                            for small in self._split_content(content):
                                yield {"type": "thinking", "content": small}

                elif isinstance(msg, ToolMessage):
                    content = msg.content or ""
                    if content:
                        for small in self._split_content(content):
                            yield {"type": "thinking", "content": small}


if __name__ == "__main__":
    agent = ReactAgent()
    for chunk in agent.execute_stream("帮我生成我的机器人使用报告"):
        if chunk["type"] == "response":
            print(chunk["content"], end="", flush=True)
