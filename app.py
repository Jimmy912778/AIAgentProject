"""
Streamlit前端 - 智能对话机器人
实现AI流式输出和对话记录保存
"""
import streamlit as st
import requests
import json
import re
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


def extract_final_from_stream(full_content: str) -> str:
    """
    从流式内容中提取最终结果
    最后一个message的内容作为最终结果
    """
    if not full_content:
        return full_content
    
    # 按message分割（假设每个message以#开头或根据内容判断）
    # 思路：最后一个message的内容就是最终结果
    # 由于流式输出是累加的，我们需要找到最后一段完整的内容
    
    # 简单策略：返回最后的内容，假设最后的就是最终回复
    # 更准确的做法是让后端标记最后一个message
    lines = full_content.strip().split('\n')
    
    # 尝试找到最后一个标题（如 # 报告标题）之后的内容
    import re
    title_pattern = r'^#\s+'
    last_title_idx = -1
    for i, line in enumerate(lines):
        if re.match(title_pattern, line.strip()):
            last_title_idx = i
    
    if last_title_idx >= 0 and last_title_idx < len(lines) - 1:
        # 返回标题后的内容
        return '\n'.join(lines[last_title_idx:])
    
    # 如果没有标题，返回最后的内容
    return full_content

# 会话状态初始化
if "messages" not in st.session_state:
    st.session_state.messages = []

if "conversation_id" not in st.session_state:
    st.session_state.conversation_id = datetime.now().strftime("%Y%m%d%H%M%S")

if "user_id" not in st.session_state:
    st.session_state.user_id = "default_user"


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


def save_conversation(user_msg, assistant_msg):
    """保存对话记录到后端"""
    try:
        requests.post(
            f"{API_BASE_URL}/chat/save",
            json={
                "user_id": st.session_state.user_id,
                "conversation_id": st.session_state.conversation_id,
                "user_message": user_msg,
                "assistant_message": assistant_msg,
                "timestamp": datetime.now().isoformat()
            },
            timeout=10
        )
    except Exception as e:
        st.warning(f"保存记录失败: {str(e)}")


def clear_chat():
    """清空当前对话"""
    st.session_state.messages = []
    st.session_state.conversation_id = datetime.now().strftime("%Y%m%d%H%M%S")


# 侧边栏
with st.sidebar:
    st.title("🤖 智能助手")
    
    st.divider()
    
    # 新建对话
    if st.button("🗑️ 新建对话", use_container_width=True):
        clear_chat()
        st.rerun()
    
    # 对话历史
    st.subheader("📝 当前会话")
    st.caption(f"会话ID: {st.session_state.conversation_id}")
    
    # 显示历史消息数量
    user_msgs = sum(1 for m in st.session_state.messages if m.get("role") == "user")
    assistant_msgs = sum(1 for m in st.session_state.messages if m.get("role") == "assistant")
    st.caption(f"消息: {user_msgs} 条用户 / {assistant_msgs} 条助手")
    
    st.divider()
    
    # 帮助信息
    with st.expander("ℹ️ 使用帮助"):
        st.markdown("""
        - 输入问题与AI对话
        - 支持流式输出
        - 对话自动保存
        - 点击"新建对话"开始新会话
        """)


# 主界面
st.title("🤖 智能对话助手")

# 显示聊天历史
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# 用户输入
if prompt := st.chat_input("请输入您的问题..."):
    # 添加用户消息
    st.session_state.messages.append({
        "role": "user",
        "content": prompt
    })
    
    # 显示用户消息
    with st.chat_message("user"):
        st.markdown(prompt)
    
    # 调用API获取流式响应
    with st.chat_message("assistant"):
        message_placeholder = st.empty()
        full_content = ""
        
        # 获取流式响应
        stream_response = call_api_stream(prompt)
        
        if stream_response:
            for chunk in stream_response:
                if chunk:
                    try:
                        if chunk.startswith("data:"):
                            data = json.loads(chunk[5:].strip())
                            content = data.get("content", "")
                            if content:
                                full_content += content
                                message_placeholder.markdown(full_content + "▌")
                        else:
                            full_content += chunk
                            message_placeholder.markdown(full_content + "▌")
                    except (json.JSONDecodeError, KeyError):
                        full_content += chunk
                        message_placeholder.markdown(full_content + "▌")
            
            # 提取最终结果（最后一个message的内容）
            final_result = extract_final_from_stream(full_content)
            
            # 显示最终结果（去掉光标）
            message_placeholder.markdown(final_result)
            
            # 思考过程用可折叠容器显示在前面
            thought_content = full_content[:-len(final_result)] if full_content.endswith(final_result) else full_content
            if thought_content:
                with st.expander("💭 思考过程", expanded=False):
                    st.markdown(thought_content)
            
            # 保存对话记录（只保存最终回复）
            save_conversation(prompt, final_result)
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
st.caption("💡 提示: AI响应为流式输出，对话记录会自动保存")