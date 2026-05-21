"""
后端API - 提供对话服务和记录保存
使用MySQL存储会话和消息，支持会话管理（列表/删除）
"""
from fastapi import FastAPI
from fastapi.responses import StreamingResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from typing import Optional
import json
from datetime import datetime

from agent.multi_agent import MultiAgentOrchestrator
from utils.database import (
    init_db,
    get_sessions,
    create_session,
    delete_session,
    save_message,
    get_messages,
    update_session_title,
)
from utils.input_guard import check_input
from utils.output_guard import check_output

app = FastAPI(title="智能助手API", version="1.0.0")

# 配置CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# 静态文件 & 首页
# ---------------------------------------------------------------------------

app.mount("/static", StaticFiles(directory="static"), name="static")


@app.get("/")
async def index():
    """返回前端首页"""
    return FileResponse("static/index.html")


# ---------------------------------------------------------------------------
# 请求/响应模型
# ---------------------------------------------------------------------------

class ChatRequest(BaseModel):
    message: str
    user_id: str = "default_user"
    conversation_id: Optional[str] = None


class SaveMessageRequest(BaseModel):
    user_id: str
    conversation_id: str
    role: str  # "user" | "assistant"
    content: str


class DeleteSessionRequest(BaseModel):
    conversation_id: str


# 初始化Multi-Agent编排器（全局单例）
agent = MultiAgentOrchestrator()


# ---------------------------------------------------------------------------
# 启动事件
# ---------------------------------------------------------------------------

@app.on_event("startup")
async def startup():
    """应用启动时初始化数据库表"""
    try:
        init_db()
        print("[DB] 数据库表初始化完成")
    except Exception as e:
        print(f"[DB] 数据库初始化失败: {e}")
        print("[DB] 请确保MySQL已启动且数据库 ai_agent 已创建")


# ---------------------------------------------------------------------------
# SSE 工具函数
# ---------------------------------------------------------------------------

def sse_format(data: dict) -> str:
    """格式化SSE数据"""
    return f"data: {json.dumps(data, ensure_ascii=False)}\n\n"


# ---------------------------------------------------------------------------
# 健康检查
# ---------------------------------------------------------------------------

@app.get("/")
async def root():
    """健康检查"""
    return {"status": "ok", "message": "智能助手API运行中"}


# ---------------------------------------------------------------------------
# 流式对话
# ---------------------------------------------------------------------------

@app.post("/chat/stream")
async def chat_stream(request: ChatRequest):
    """
    流式对话接口
    流式输出思考和回复内容，前端分开展示
    """
    def event_generator():
        # ---- 输入护栏 ----
        input_guard_result = check_input(request.message)
        if input_guard_result.blocked:
            yield sse_format({
                "type": "guard_blocked",
                "content": input_guard_result.reason,
                "error": True,
            })
            return

        full_response = ""
        try:
            for chunk_data in agent.execute_stream(
                request.message,
                conversation_id=request.conversation_id,
                user_id=request.user_id,
            ):
                if chunk_data:
                    if chunk_data.get("type") == "response":
                        full_response += chunk_data.get("content", "")
                    yield sse_format(chunk_data)

            # ---- 输出护栏 ----
            output_guard_result = check_output(full_response) if full_response.strip() else None
            if output_guard_result and output_guard_result.blocked:
                yield sse_format({
                    "type": "guard_blocked",
                    "content": output_guard_result.reason,
                    "fallback": output_guard_result.sanitized,
                })
                full_response = output_guard_result.sanitized
            elif output_guard_result and output_guard_result.flags:
                yield sse_format({
                    "type": "guard_warning",
                    "flags": output_guard_result.flags,
                })

            yield sse_format({"content": "", "done": True})

            # 后台提取长期记忆
            if request.user_id and full_response.strip():
                import threading
                from utils.memory_manager import extract_memories_from_conversation
                t = threading.Thread(
                    target=extract_memories_from_conversation,
                    args=(request.message, full_response, request.user_id),
                    daemon=True,
                )
                t.start()

        except Exception as e:
            yield sse_format({"content": f"错误: {str(e)}", "error": True})

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


# ---------------------------------------------------------------------------
# 会话管理
# ---------------------------------------------------------------------------

@app.get("/chat/sessions")
async def list_sessions(user_id: str = "default_user"):
    """获取用户的会话列表"""
    try:
        sessions = get_sessions(user_id)
        return {"sessions": sessions}
    except Exception as e:
        return {"sessions": [], "error": str(e)}


@app.delete("/chat/sessions/{conversation_id}")
async def remove_session(conversation_id: str):
    """删除指定会话及其所有消息"""
    try:
        delete_session(conversation_id)
        return {"status": "success", "message": "会话已删除"}
    except Exception as e:
        return {"status": "error", "message": f"删除失败: {str(e)}"}


# ---------------------------------------------------------------------------
# 消息保存
# ---------------------------------------------------------------------------

@app.post("/chat/save")
async def save_chat_message(request: SaveMessageRequest):
    """
    保存单条消息到MySQL
    - 如果会话不存在则自动创建
    - 如果是首条用户消息，自动生成会话标题（取前30字）
    - 每次保存自动更新会话的更新时间
    """
    try:
        conversation_id = request.conversation_id

        # 检查会话是否存在，不存在则自动创建
        sessions = get_sessions(request.user_id)
        exists = any(s["conversation_id"] == conversation_id for s in sessions)
        if not exists:
            create_session(
                user_id=request.user_id,
                conversation_id=conversation_id,
            )

        # 保存消息
        saved = save_message(conversation_id, request.role, request.content)

        # 如果是首条用户消息，自动生成会话标题
        if request.role == "user":
            existing = get_messages(conversation_id)
            user_msg_count = len([m for m in existing if m["role"] == "user"])
            if user_msg_count == 1:
                title = request.content[:30] + ("..." if len(request.content) > 30 else "")
                update_session_title(conversation_id, title)

        return {"status": "success", "message": "消息保存成功", "data": saved}

    except Exception as e:
        return {"status": "error", "message": f"保存失败: {str(e)}"}


@app.post("/chat/session/create")
async def create_new_session(request: SaveMessageRequest):
    """
    创建新会话并保存首条消息
    （由前端在首次发送消息时调用，确保会话记录存在）
    """
    try:
        create_session(
            user_id=request.user_id,
            conversation_id=request.conversation_id,
        )
        saved = save_message(request.conversation_id, request.role, request.content)

        # 首条用户消息 → 自动生成标题
        if request.role == "user":
            title = request.content[:30] + ("..." if len(request.content) > 30 else "")
            update_session_title(request.conversation_id, title)

        return {"status": "success", "message": "会话创建成功", "data": saved}

    except Exception as e:
        return {"status": "error", "message": f"创建失败: {str(e)}"}


# ---------------------------------------------------------------------------
# 历史记录
# ---------------------------------------------------------------------------

@app.get("/chat/history")
async def get_chat_history(
    user_id: str = "default_user",
    conversation_id: Optional[str] = None,
):
    """
    获取对话历史
    - 指定 conversation_id：获取该会话的消息列表
    - 不指定：返回空列表（会话列表请使用 /chat/sessions）
    """
    try:
        if conversation_id:
            messages = get_messages(conversation_id)
            return {"history": messages, "conversation_id": conversation_id}
        return {"history": [], "conversation_id": None}

    except Exception as e:
        return {"history": [], "error": str(e), "conversation_id": conversation_id}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
