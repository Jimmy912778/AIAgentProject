"""
Multi-Agent 协作系统

架构：
    User Query → Router（意图分类）
                    ├─→ QAAgent（客服 persona，5 工具）
                    └─→ ReportAgent（报告写手 persona，4 工具）

Router 使用 LLM 进行轻量级二分类（qa / report），
每个子 Agent 独立持有自己的工具集、系统提示词和中间件栈，
不再需要运行时的 dynamic_prompt 切换。
"""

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

from model.factory import chat_model
from utils.logger_handler import logger
from utils.prompt_handler import (
    load_system_prompts,
    load_report_prompts,
    load_router_prompt,
)
from agent.tools.middleware import (
    log_before_model,
    wrap_tool_call,
    trace_model_call,
)
from agent.tools.agent_tools import (
    rag_summarize,
    search_web,
    get_weather,
    get_user_location,
    get_user_id,
    get_current_month,
    fetch_external_data,
)


# ══════════════════════════════════════════════════════════════════════════════
# 共享工具函数
# ══════════════════════════════════════════════════════════════════════════════

_COMMON_MIDDLEWARE = [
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
    trace_model_call,
]


def _stream_agent(agent, query: str, conversation_id=None, user_id=None):
    """
    通用的 Agent 流式执行器。

    封装了 LTM 注入 → STM 注入 → stream → 分类型的 chunk yield 全流程。
    供 QAAgent / ReportAgent 共用，避免代码重复。
    """
    messages = []

    # LTM: 注入用户记忆上下文
    if user_id:
        from utils.memory_manager import get_memory_context_for_user
        memory_context = get_memory_context_for_user(user_id)
        if memory_context:
            messages.append({"role": "system", "content": memory_context})

    # STM: 注入会话历史
    if conversation_id:
        from utils.database import get_messages
        db_history = get_messages(conversation_id)
        for msg in db_history:
            messages.append({"role": msg["role"], "content": msg["content"]})

    messages.append({"role": "user", "content": query})
    preloaded_count = len(messages)

    res = agent.stream(
        {"messages": messages},
        stream_mode="values",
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


# ══════════════════════════════════════════════════════════════════════════════
# Router：意图分类
# ══════════════════════════════════════════════════════════════════════════════

class Router:
    """
    轻量级意图分类器。

    使用 LLM 将用户输入分为 qa 或 report。
    内置关键词 fallback：当 LLM 不可用时使用简单规则兜底。
    """

    # 报告类关键词（fallback 用）
    _REPORT_KEYWORDS = [
        "报告", "使用报告", "使用记录", "使用情况",
        "数据统计", "月度报告", "月报告", "周报告",
        "生成了吗", "查一下记录", "我的记录",
    ]

    def __init__(self):
        self.prompt_template = load_router_prompt()

    def classify(self, query: str) -> str:
        """
        分类用户意图，返回 'qa' 或 'report'。
        """
        try:
            prompt = self.prompt_template.format(query=query)
            response = chat_model.invoke([{"role": "user", "content": prompt}])
            label = response.content.strip().lower() if hasattr(response, "content") else str(response).strip().lower()

            if label in ("qa", "report"):
                logger.info(f"[Router] LLM 分类: '{query[:40]}...' → {label}")
                return label

            logger.warning(f"[Router] LLM 返回未知标签 '{label}'，使用关键词 fallback")
        except Exception as e:
            logger.warning(f"[Router] LLM 分类失败: {e}，使用关键词 fallback")

        return self._keyword_fallback(query)

    def _keyword_fallback(self, query: str) -> str:
        """关键词兜底分类"""
        for kw in self._REPORT_KEYWORDS:
            if kw in query:
                logger.info(f"[Router] 关键词 fallback: '{query[:40]}...' → report")
                return "report"
        logger.info(f"[Router] 关键词 fallback: '{query[:40]}...' → qa")
        return "qa"


# ══════════════════════════════════════════════════════════════════════════════
# QAAgent：客服问答
# ══════════════════════════════════════════════════════════════════════════════

class QAAgent:
    """
    客服问答 Agent。

    工具集：RAG 检索 + 联网搜索 + 天气 + 定位 + 用户ID + 月份
    不包含报告专用工具（fill_context_for_report / fetch_external_data）。
    使用 main_prompt.txt 作为系统提示词。
    """

    def __init__(self):
        self.agent = create_agent(
            model=chat_model,
            tools=[
                rag_summarize,
                search_web,
                get_weather,
                get_user_location,
                get_user_id,
                get_current_month,
            ],
            middleware=_COMMON_MIDDLEWARE,
            system_prompt=load_system_prompts(),
        )
        logger.info("[QAAgent] 初始化完成，工具数=6")

    def execute_stream(self, query: str, conversation_id=None, user_id=None):
        yield from _stream_agent(self.agent, query, conversation_id, user_id)


# ══════════════════════════════════════════════════════════════════════════════
# ReportAgent：报告生成
# ══════════════════════════════════════════════════════════════════════════════

class ReportAgent:
    """
    报告生成 Agent。

    工具集：用户ID + 月份 + 外部数据 + RAG 检索（仅 4 个）
    使用 report_prompt.txt 作为系统提示词。
    """

    def __init__(self):
        self.agent = create_agent(
            model=chat_model,
            tools=[
                get_user_id,
                get_current_month,
                fetch_external_data,
                rag_summarize,
            ],
            middleware=_COMMON_MIDDLEWARE,
            system_prompt=load_report_prompts(),
        )
        logger.info("[ReportAgent] 初始化完成，工具数=4")

    def execute_stream(self, query: str, conversation_id=None, user_id=None):
        yield from _stream_agent(self.agent, query, conversation_id, user_id)


# ══════════════════════════════════════════════════════════════════════════════
# MultiAgentOrchestrator：编排器
# ══════════════════════════════════════════════════════════════════════════════

class MultiAgentOrchestrator:
    """
    Multi-Agent 编排器。

    流程：
        1. Router 分类意图 → qa 或 report
        2. 委托给对应的子 Agent 执行
        3. 透传 SSE chunk 流

    对外接口与 ReactAgent.execute_stream 完全兼容。
    """

    def __init__(self):
        self.router = Router()
        self.qa_agent = QAAgent()
        self.report_agent = ReportAgent()
        logger.info("[MultiAgentOrchestrator] 初始化完成（Router + QA + Report）")

    def execute_stream(self, query: str, conversation_id=None, user_id=None):
        intent = self.router.classify(query)

        if intent == "report":
            logger.info(f"[Orchestrator] 路由到 ReportAgent")
            yield from self.report_agent.execute_stream(query, conversation_id, user_id)
        else:
            logger.info(f"[Orchestrator] 路由到 QAAgent")
            yield from self.qa_agent.execute_stream(query, conversation_id, user_id)


# ══════════════════════════════════════════════════════════════════════════════
# 自测
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    orchestrator = MultiAgentOrchestrator()

    tests = [
        "扫地机器人尘盒满了怎么办？",
        "帮我生成我的6月份使用报告",
    ]

    for t in tests:
        print(f"\n{'='*60}")
        print(f"用户: {t}")
        print(f"{'='*60}")
        for chunk in orchestrator.execute_stream(t):
            if chunk["type"] == "response":
                print(chunk["content"], end="", flush=True)
            elif chunk["type"] == "tool_call":
                print(f"\n[工具调用: {chunk['content']}]")
        print()
