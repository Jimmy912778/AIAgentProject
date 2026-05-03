"""
Streamlit前端 - 智能对话机器人
实现AI流式输出、对话记录保存、会话管理（列表/切换/删除）
"""
import streamlit as st
import requests
import json
import time
import queue
import threading
from datetime import datetime

# 配置页面
st.set_page_config(
    page_title="智能助手",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# API地址
API_BASE_URL = "http://localhost:8000"


# ===========================================================================
# 会话状态初始化
# ===========================================================================

if "messages" not in st.session_state:
    st.session_state.messages = []
if "conversation_id" not in st.session_state:
    st.session_state.conversation_id = datetime.now().strftime("%Y%m%d%H%M%S")
if "user_id" not in st.session_state:
    st.session_state.user_id = "default_user"


# ===========================================================================
# API 调用封装
# ===========================================================================

def fetch_sessions():
    """获取用户的会话列表"""
    try:
        resp = requests.get(
            f"{API_BASE_URL}/chat/sessions",
            params={"user_id": st.session_state.user_id},
            timeout=5
        )
        if resp.status_code == 200:
            return resp.json().get("sessions", [])
    except requests.exceptions.RequestException:
        pass
    return []


def fetch_history(conversation_id):
    """获取指定会话的历史消息"""
    try:
        resp = requests.get(
            f"{API_BASE_URL}/chat/history",
            params={
                "user_id": st.session_state.user_id,
                "conversation_id": conversation_id
            },
            timeout=5
        )
        if resp.status_code == 200:
            return resp.json().get("history", [])
    except requests.exceptions.RequestException:
        pass
    return []


def call_delete_session(conversation_id):
    """删除指定会话"""
    try:
        requests.delete(
            f"{API_BASE_URL}/chat/sessions/{conversation_id}",
            timeout=5
        )
    except requests.exceptions.RequestException:
        pass


def save_to_backend(conversation_id, role, content):
    """保存单条消息到后端"""
    try:
        requests.post(
            f"{API_BASE_URL}/chat/save",
            json={
                "user_id": st.session_state.user_id,
                "conversation_id": conversation_id,
                "role": role,
                "content": content
            },
            timeout=10
        )
    except requests.exceptions.RequestException:
        st.warning("保存记录失败")
        return False
    return True


def call_api_stream(query):
    """调用后端API获取流式响应"""
    try:
        response = requests.post(
            f"{API_BASE_URL}/chat/stream",
            json={
                "message": query,
                "user_id": st.session_state.user_id,
                "conversation_id": st.session_state.conversation_id
            },
            stream=True,
            timeout=120
        )
        response.raise_for_status()
        return response.iter_content(chunk_size=None, decode_unicode=True)
    except requests.exceptions.RequestException as e:
        st.error(f"连接失败: {str(e)}")
        return None


# ===========================================================================
# 打字机渲染
# ===========================================================================

def _render_chat(placeholder, thinking_full, response_full, t_pos, r_pos, cursor=True):
    """打字机渲染：按光标位置截取显示内容"""
    parts = []
    if thinking_full:
        parts.append(f"💭 **思考过程**\n\n{thinking_full[:t_pos]}")
    if thinking_full and response_full:
        parts.append("---")
    if response_full:
        parts.append(response_full[:r_pos])

    display = "\n\n".join(parts)
    still = t_pos < len(thinking_full) or r_pos < len(response_full)
    if cursor and still:
        display += "▌"
    placeholder.markdown(display)


# ===========================================================================
# 侧边栏
# ===========================================================================

with st.sidebar:
    st.title("🤖 智能助手")

    st.divider()

    # 新建对话
    if st.button("🗑️ 新建对话", use_container_width=True, type="primary"):
        st.session_state.messages = []
        st.session_state.conversation_id = datetime.now().strftime("%Y%m%d%H%M%S")
        st.rerun()

    st.divider()

    # 历史会话列表
    st.subheader("📋 历史会话")
    sessions = fetch_sessions()

    if not sessions:
        st.caption("暂无历史会话，发送消息即可创建")
    else:
        for s in sessions:
            is_current = s["conversation_id"] == st.session_state.conversation_id
            cols = st.columns([5, 1])

            # 会话选择按钮
            with cols[0]:
                prefix = "▶ " if is_current else ""
                label = f"{prefix}**{s['title']}**  \n{s['updated_at']}"
                if st.button(
                    label,
                    key=f"sel_{s['conversation_id']}",
                    use_container_width=True,
                    disabled=is_current
                ):
                    st.session_state.conversation_id = s["conversation_id"]
                    st.session_state.messages = fetch_history(s["conversation_id"])
                    st.rerun()

            # 删除按钮（带二次确认）
            with cols[1]:
                pop_key = f"pop_{s['conversation_id']}"
                with st.popover("🗑️", use_container_width=True):
                    st.caption("删除后不可恢复，确认删除？")
                    if st.button(
                        "确认删除",
                        key=f"del_{s['conversation_id']}",
                        type="primary",
                        use_container_width=True
                    ):
                        call_delete_session(s["conversation_id"])
                        # 如果删除的是当前会话，清空聊天区
                        if is_current:
                            st.session_state.messages = []
                            st.session_state.conversation_id = datetime.now().strftime("%Y%m%d%H%M%S")
                        st.rerun()

    st.divider()

    # 使用帮助
    with st.expander("ℹ️ 使用帮助"):
        st.markdown("""
        - 输入问题与AI对话
        - 支持流式输出
        - 对话自动保存到数据库
        - 点击历史会话可切换对话
        - 点击 🗑️ 可删除不需要的会话
        - 点击"新建对话"开始新会话
        """)


# ===========================================================================
# 主界面 - 聊天区
# ===========================================================================

st.title("🤖 智能对话助手")

# 显示当前会话信息
st.caption(f"当前会话: {st.session_state.conversation_id}")

# 显示聊天历史
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# 用户输入
if prompt := st.chat_input("请输入您的问题..."):
    # 添加用户消息到界面
    st.session_state.messages.append({
        "role": "user",
        "content": prompt
    })
    with st.chat_message("user"):
        st.markdown(prompt)

    # 先保存用户消息到后端（自动创建/更新会话）
    save_to_backend(st.session_state.conversation_id, "user", prompt)

    # 调用API获取流式响应
    with st.chat_message("assistant"):
        message_placeholder = st.empty()

        stream_response = call_api_stream(prompt)

        if stream_response:
            thinking_content = ""
            response_content = ""
            thinking_pos = 0
            response_pos = 0
            last_tick = 0
            TICK = 0.1    # 每 0.1s 推进一次
            STEP = 3      # 每次推进 3 个字

            # === Phase 1: 后台线程读流 + 主循环无阻塞 poll ===
            chunk_queue = queue.Queue()

            def _stream_reader(stream, q):
                try:
                    for chunk in stream:
                        if chunk:
                            q.put(chunk)
                except Exception as e:
                    q.put(e)
                finally:
                    q.put(None)  # 哨兵

            thread = threading.Thread(
                target=_stream_reader,
                args=(stream_response, chunk_queue),
                daemon=True
            )
            thread.start()

            stream_alive = True
            while stream_alive:
                # 非阻塞消费队列中所有可用 chunk
                while True:
                    try:
                        item = chunk_queue.get(block=False)
                    except queue.Empty:
                        break

                    if item is None:
                        stream_alive = False
                        break
                    elif isinstance(item, Exception):
                        stream_alive = False
                        break
                    else:
                        try:
                            if item.startswith("data:"):
                                data = json.loads(item[5:].strip())
                                if data.get("done") or data.get("error"):
                                    stream_alive = False
                                    break
                                content = data.get("content", "")
                                msg_type = data.get("type", "")
                                if msg_type == "thinking":
                                    thinking_content += content
                                elif msg_type == "response":
                                    response_content += content
                        except (json.JSONDecodeError, KeyError):
                            pass

                # Tick 推进（无论是否有新 chunk）
                now = time.time()
                if now - last_tick >= TICK:
                    if thinking_pos < len(thinking_content):
                        thinking_pos = min(thinking_pos + STEP, len(thinking_content))
                    if thinking_pos >= len(thinking_content) and response_pos < len(response_content):
                        response_pos = min(response_pos + STEP, len(response_content))
                    _render_chat(message_placeholder, thinking_content, response_content, thinking_pos, response_pos)
                    last_tick = now

                time.sleep(0.01)

            # === Phase 2: 流已结束，继续打字机直到全部显示完成 ===
            while thinking_pos < len(thinking_content) or response_pos < len(response_content):
                now = time.time()
                if now - last_tick >= TICK:
                    if thinking_pos < len(thinking_content):
                        thinking_pos = min(thinking_pos + STEP, len(thinking_content))
                    if thinking_pos >= len(thinking_content) and response_pos < len(response_content):
                        response_pos = min(response_pos + STEP, len(response_content))
                    _render_chat(message_placeholder, thinking_content, response_content, thinking_pos, response_pos)
                    last_tick = now
                else:
                    time.sleep(0.01)

            # === Phase 3: 全部显示完成，去光标 ===
            _render_chat(message_placeholder, thinking_content, response_content, thinking_pos, response_pos, cursor=False)

            # 保存助手回复到后端
            final_result = response_content if response_content else (thinking_content or "(无回复)")
            save_to_backend(st.session_state.conversation_id, "assistant", final_result)
        else:
            final_result = "抱歉，连接服务器失败，请检查后端服务是否运行。"
            message_placeholder.markdown(final_result)

    # 添加助手消息到历史（只保存最终回复）
    st.session_state.messages.append({
        "role": "assistant",
        "content": final_result
    })


# 页面底部
st.markdown("---")
st.caption("💡 提示: AI响应为流式输出，对话记录自动保存到数据库")
