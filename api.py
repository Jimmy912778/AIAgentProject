"""
后端API - 提供对话服务和记录保存
"""
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional
import json
import csv
from datetime import datetime
from pathlib import Path

# 导入Agent
from agent.react_act import ReactAgent

app = FastAPI(title="智能助手API", version="1.0.0")

# 配置CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 数据存储路径
DATA_DIR = Path("data")
CONVERSATION_FILE = DATA_DIR / "conversation_records.csv"

# 确保数据目录存在
DATA_DIR.mkdir(exist_ok=True)


class ChatRequest(BaseModel):
    message: str
    user_id: str = "default_user"
    conversation_id: Optional[str] = None


class SaveRequest(BaseModel):
    user_id: str
    conversation_id: str
    user_message: str
    assistant_message: str
    timestamp: str


# 初始化Agent
agent = ReactAgent()


def sse_format(data: dict) -> str:
    """格式化SSE数据"""
    return f"data: {json.dumps(data, ensure_ascii=False)}\n\n"


@app.get("/")
async def root():
    """健康检查"""
    return {"status": "ok", "message": "智能助手API运行中"}


@app.post("/chat/stream")
async def chat_stream(request: ChatRequest):
    """
    流式对话接口
    流式输出所有内容，前端负责提取最终结果
    """
    all_contents = []
    
    def event_generator():
        try:
            # 流式收集并输出所有消息
            for chunk in agent.execute_stream(request.message):
                if chunk:
                    content = str(chunk)
                    all_contents.append(content)
                    # 实时流式输出
                    yield sse_format({"content": content})
            
            # 发送结束标记
            yield sse_format({"content": "", "done": True})
            
        except Exception as e:
            yield sse_format({"content": f"错误: {str(e)}", "error": True})
    
    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no"
        }
    )


@app.post("/chat/save")
async def save_chat(request: SaveRequest):
    """
    保存对话记录
    存储到CSV文件
    """
    try:
        # 检查文件是否存在，不存在则创建
        file_exists = CONVERSATION_FILE.exists()
        
        # 写入CSV
        with open(CONVERSATION_FILE, mode='a', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            
            # 如果是新文件，写入表头
            if not file_exists:
                writer.writerow([
                    "user_id",
                    "conversation_id", 
                    "user_message",
                    "assistant_message",
                    "timestamp"
                ])
            
            # 写入记录
            writer.writerow([
                request.user_id,
                request.conversation_id,
                request.user_message,
                request.assistant_message,
                request.timestamp
            ])
        
        return {"status": "success", "message": "记录保存成功"}
    
    except Exception as e:
        return {"status": "error", "message": f"保存失败: {str(e)}"}


@app.get("/chat/history")
async def get_history(
    user_id: str,
    conversation_id: Optional[str] = None
):
    """
    获取对话历史
    """
    try:
        if not CONVERSATION_FILE.exists():
            return {"history": []}
        
        history = []
        
        with open(CONVERSATION_FILE, mode='r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            
            for row in reader:
                # 过滤当前用户和会话的记录
                if row.get("user_id") == user_id:
                    if conversation_id is None or row.get("conversation_id") == conversation_id:
                        history.append({
                            "user_message": row.get("user_message"),
                            "assistant_message": row.get("assistant_message"),
                            "timestamp": row.get("timestamp")
                        })
        
        return {"history": history}
    
    except Exception as e:
        return {"history": [], "error": str(e)}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)