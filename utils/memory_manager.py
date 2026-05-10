"""
长期记忆管理器
跨会话提取、存储、注入用户持久性信息（偏好、环境、设备等）
"""
import json

from model.factory import chat_model
from utils.database import save_user_memory, get_user_memories, delete_user_memory
from utils.logger_handler import logger
from utils.prompt_handler import load_memory_extraction_prompt

MAX_MEMORIES_PER_USER = 50


def get_memory_context_for_user(user_id: str) -> str:
    """
    获取用户记忆并格式化为上下文文本（供 system 消息注入）
    无记忆时返回空字符串
    """
    memories = get_user_memories(user_id)
    if not memories:
        return ""

    lines = []
    for mem in memories:
        lines.append(f"- {mem['key']}: {mem['value']}")
    return "以下是与该用户相关的已知信息：\n" + "\n".join(lines)


def extract_memories_from_conversation(
    user_message: str,
    assistant_message: str,
    user_id: str,
) -> None:
    """
    从一轮对话中提取持久性事实，存入数据库。
    在后台线程中调用，不阻塞主流程。
    """
    if not user_message.strip() or not assistant_message.strip():
        return

    try:
        prompt = load_memory_extraction_prompt().format(
            user_message=user_message,
            assistant_message=assistant_message,
        )

        response = chat_model.invoke([{"role": "user", "content": prompt}])
        content = response.content.strip() if hasattr(response, "content") else str(response)

        memories = _parse_extraction_result(content)
        for mem in memories[:5]:  # 单次最多提取 5 条
            save_user_memory(user_id, mem["key"], mem["value"])

        _prune_memories(user_id)

    except Exception as e:
        logger.warning(f"[Memory] 用户 {user_id} 记忆提取失败: {e}")


def _parse_extraction_result(content: str) -> list[dict]:
    """解析 LLM 返回的 JSON，提取 memories 列表"""
    # 去除可能的 markdown 代码围栏
    if "```json" in content:
        content = content.split("```json")[1].split("```")[0].strip()
    elif "```" in content:
        content = content.split("```")[1].split("```")[0].strip()

    try:
        data = json.loads(content)
        return data.get("memories", [])
    except json.JSONDecodeError:
        logger.warning(f"[Memory] JSON 解析失败: {content[:200]}")
        return []


def _prune_memories(user_id: str) -> None:
    """超出上限时删除最旧的记忆"""
    memories = get_user_memories(user_id)
    if len(memories) > MAX_MEMORIES_PER_USER:
        for mem in memories[MAX_MEMORIES_PER_USER:]:
            delete_user_memory(user_id, mem["key"])
