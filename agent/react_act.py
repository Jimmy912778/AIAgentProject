from langchain.agents import create_agent
from langchain.agents.middleware import (
    ModelRetryMiddleware,
    ToolRetryMiddleware,
    SummarizationMiddleware,
    ContextEditingMiddleware,
    ClearToolUsesEdit,
    ModelCallLimitMiddleware,
)
from langchain_core.messages import AIMessage, ToolMessage
from utils.prompt_handler import load_system_prompts
from model.factory import chat_model
from agent.tools.middleware import (
    log_before_model,
    wrap_tool_call,
    switch_prompt_for_report,
    trace_model_call,
)
from agent.tools.agent_tools import (
    rag_summarize,
    get_weather,
    get_user_location,
    get_user_id,
    get_current_month,
    fetch_external_data,
    fill_context_for_report,
)


class ReactAgent:
    def __init__(self):
        self.agent = create_agent(
            model=chat_model,
            tools=[
                rag_summarize,
                get_weather,
                get_user_location,
                get_user_id,
                get_current_month,
                fetch_external_data,
                fill_context_for_report,
            ],
            middleware=[
                ModelRetryMiddleware(max_retries=3, backoff_factor=2.0),
                ToolRetryMiddleware(max_retries=2, backoff_factor=1.5),
                SummarizationMiddleware(
                    model=chat_model,
                    trigger=("tokens", 8000),
                    keep=("messages", 10),
                ),
                ContextEditingMiddleware(
                    edits=[ClearToolUsesEdit(keep=3)],
                ),
                ModelCallLimitMiddleware(run_limit=10, exit_behavior="end"),
                log_before_model,
                wrap_tool_call,
                switch_prompt_for_report,
                trace_model_call,
            ],
            system_prompt=load_system_prompts(),
        )

    def execute_stream(self, query, conversation_id=None, user_id=None):
        messages = []

        # --- LTM: 注入用户记忆上下文 ---
        if user_id:
            from utils.memory_manager import get_memory_context_for_user
            memory_context = get_memory_context_for_user(user_id)
            if memory_context:
                messages.append({"role": "system", "content": memory_context})

        # --- STM: 注入会话历史（摘要中间件自动管理 token，不再手动截断） ---
        if conversation_id:
            from utils.database import get_messages
            db_history = get_messages(conversation_id)
            for msg in db_history:
                messages.append({"role": msg["role"], "content": msg["content"]})

        messages.append({"role": "user", "content": query})
        preloaded_count = len(messages)

        input_dict = {"messages": messages}

        res = self.agent.stream(
            input_dict,
            stream_mode="values",
            context={"report": False},
        )

        seen_tool_call = False
        last_msg_idx = -1

        for event in res:
            if not isinstance(event, dict):
                continue
            msgs = event.get("messages", [])
            if not msgs:
                continue

            for i in range(last_msg_idx + 1, len(msgs)):
                msg = msgs[i]
                last_msg_idx = i

                # 跳过预载消息
                if i < preloaded_count:
                    continue

                if getattr(msg, "type", "") == "human":
                    continue

                if isinstance(msg, AIMessage):
                    content = msg.content or ""
                    tool_calls = getattr(msg, "tool_calls", []) or []

                    if tool_calls:
                        seen_tool_call = True
                        for tc in tool_calls:
                            name = tc.get("name", "") if isinstance(tc, dict) else getattr(tc, "name", "")
                            if name:
                                yield {"type": "tool_call", "content": name}
                        if content:
                            yield {"type": "thinking", "content": content}
                    elif seen_tool_call:
                        if content:
                            yield {"type": "response", "content": content}
                    else:
                        if content:
                            yield {"type": "thinking", "content": content}

                elif isinstance(msg, ToolMessage):
                    yield {"type": "tool_result", "content": ""}


if __name__ == "__main__":
    agent = ReactAgent()
    for chunk in agent.execute_stream("帮我生成我的机器人使用报告"):
        if chunk["type"] == "response":
            print(chunk["content"], end="", flush=True)
