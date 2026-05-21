/* ==========================================================================
   智能助手前端 —— 主逻辑
   ========================================================================== */

// ---------------------------------------------------------------------------
// 全局状态
// ---------------------------------------------------------------------------

const state = {
    userId: "default_user",
    conversationId: generateId(),
    sessions: [],
    messages: [],          // {role, content}
    isLoadingSessions: false,
    isStreaming: false,
};

// DOM 缓存
const $ = (sel) => document.querySelector(sel);
const $$ = (sel) => document.querySelectorAll(sel);

const dom = {
    sidebar: $("#sidebar"),
    sidebarOverlay: $("#sidebar-overlay"),
    sidebarToggle: $("#sidebar-toggle"),
    newChatBtn: $("#new-chat-btn"),
    sessionList: $("#session-list"),
    sessionTitle: $("#current-session-title"),
    chatMessages: $("#chat-messages"),
    welcomeMsg: $("#welcome-message"),
    chatInput: $("#chat-input"),
    sendBtn: $("#send-btn"),
};

// ---------------------------------------------------------------------------
// 工具函数
// ---------------------------------------------------------------------------

function generateId() {
    const now = new Date();
    const pad = (n) => String(n).padStart(2, "0");
    return (
        `${now.getFullYear()}${pad(now.getMonth() + 1)}${pad(now.getDate())}` +
        `${pad(now.getHours())}${pad(now.getMinutes())}${pad(now.getSeconds())}`
    );
}

function formatTime(ts) {
    if (!ts) return "";
    // "2025-01-15 14:30:00" → "01-15 14:30"
    return ts.slice(5, 16);
}

// 按需配置 marked
if (typeof marked !== "undefined") {
    marked.setOptions({ breaks: true, gfm: true });
}

function renderMarkdown(text) {
    if (!text) return "";
    if (typeof marked !== "undefined") {
        return marked.parse(text);
    }
    // 回退：纯文本 + 简单换行
    return text.replace(/\n/g, "<br>");
}

// ---------------------------------------------------------------------------
// API 调用
// ---------------------------------------------------------------------------

async function apiGet(path, params = {}) {
    const url = new URL(path, window.location.origin);
    Object.entries(params).forEach(([k, v]) => url.searchParams.set(k, v));
    const resp = await fetch(url);
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    return resp.json();
}

async function apiPost(path, body = {}) {
    const resp = await fetch(path, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
    });
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    return resp.json();
}

async function apiDelete(path) {
    const resp = await fetch(path, { method: "DELETE" });
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    return resp.json();
}

// ---------------------------------------------------------------------------
// 会话管理
// ---------------------------------------------------------------------------

async function loadSessions() {
    try {
        state.isLoadingSessions = true;
        const data = await apiGet("/chat/sessions", { user_id: state.userId });
        state.sessions = data.sessions || [];
        renderSessionList();
    } catch (e) {
        console.error("加载会话列表失败:", e);
        state.sessions = [];
        renderSessionList();
    } finally {
        state.isLoadingSessions = false;
    }
}

function renderSessionList() {
    const el = dom.sessionList;

    if (state.sessions.length === 0) {
        el.innerHTML = '<div class="session-list-empty">暂无历史会话<br>发送消息即可创建</div>';
        return;
    }

    el.innerHTML = state.sessions
        .map((s) => {
            const isActive = s.conversation_id === state.conversationId;
            const cls = `session-item${isActive ? " active" : ""}`;
            const title = escapeHtml(s.title || "新对话");
            const time = formatTime(s.updated_at || s.created_at);
            const count = s.message_count || 0;
            return `
                <div class="${cls}" data-cid="${escapeHtml(s.conversation_id)}">
                    <div class="session-item-header">
                        <span class="session-item-title">${title}</span>
                        <button class="session-item-delete" data-action="delete" data-cid="${escapeHtml(s.conversation_id)}" title="删除会话">×</button>
                    </div>
                    <div class="session-item-meta">${time} · ${count} 条消息</div>
                </div>
            `;
        })
        .join("");
}

async function switchSession(conversationId) {
    if (conversationId === state.conversationId) return;

    state.conversationId = conversationId;
    state.messages = [];

    try {
        const data = await apiGet("/chat/history", {
            user_id: state.userId,
            conversation_id: conversationId,
        });
        const history = data.history || [];
        state.messages = history.map((m) => ({ role: m.role, content: m.content }));
    } catch (e) {
        console.error("加载历史失败:", e);
    }

    renderAllMessages();
    renderSessionList();
    updateSessionTitle();
    hideWelcomeIfNeeded();
    scrollToBottom();
}

function newChat() {
    state.conversationId = generateId();
    state.messages = [];
    renderAllMessages();
    renderSessionList();
    updateSessionTitle();
    dom.welcomeMsg.style.display = "";
    dom.chatMessages.scrollTop = 0;
}

async function deleteSession(conversationId) {
    try {
        await apiDelete(`/chat/sessions/${encodeURIComponent(conversationId)}`);

        if (conversationId === state.conversationId) {
            newChat();
        }
        await loadSessions();
    } catch (e) {
        console.error("删除会话失败:", e);
    }
}

function showDeleteConfirm(conversationId, title) {
    // 移除已有弹窗
    const existing = $(".delete-confirm-overlay");
    if (existing) existing.remove();

    const overlay = document.createElement("div");
    overlay.className = "delete-confirm-overlay";
    overlay.innerHTML = `
        <div class="delete-confirm-box">
            <h3>确认删除</h3>
            <p>会话「${escapeHtml(title || "新对话")}」将被永久删除，不可恢复。</p>
            <div class="delete-confirm-buttons">
                <button class="btn btn-cancel" id="del-cancel">取消</button>
                <button class="btn btn-danger" id="del-confirm">确认删除</button>
            </div>
        </div>
    `;
    document.body.appendChild(overlay);

    overlay.querySelector("#del-cancel").addEventListener("click", () => overlay.remove());
    overlay.querySelector("#del-confirm").addEventListener("click", () => {
        overlay.remove();
        deleteSession(conversationId);
    });
    overlay.addEventListener("click", (e) => {
        if (e.target === overlay) overlay.remove();
    });
}

function updateSessionTitle() {
    const s = state.sessions.find((s) => s.conversation_id === state.conversationId);
    dom.sessionTitle.textContent = s?.title || "新对话";
}

// ---------------------------------------------------------------------------
// 消息渲染
// ---------------------------------------------------------------------------

function hideWelcomeIfNeeded() {
    if (state.messages.length > 0) {
        dom.welcomeMsg.style.display = "none";
    } else {
        dom.welcomeMsg.style.display = "";
    }
}

function renderAllMessages() {
    dom.chatMessages.innerHTML = "";
    // 重新插入欢迎消息（占位）
    dom.chatMessages.appendChild(dom.welcomeMsg);
    hideWelcomeIfNeeded();

    state.messages.forEach((msg, idx) => {
        const el = createMessageElement(msg, idx);
        dom.chatMessages.appendChild(el);
    });
}

function createMessageElement(msg, idx) {
    const wrapper = document.createElement("div");
    wrapper.className = `message ${msg.role}`;
    wrapper.id = `msg-${idx}`;

    const content = document.createElement("div");
    content.className = "message-content";
    content.innerHTML = msg._html || (msg.role === "user" ? escapeHtml(msg.content) : renderMarkdown(msg.content));

    wrapper.appendChild(content);
    return wrapper;
}

function appendUserMessage(text) {
    state.messages.push({ role: "user", content: text });
    hideWelcomeIfNeeded();
    const el = createMessageElement(
        { role: "user", content: text },
        state.messages.length - 1
    );
    dom.chatMessages.appendChild(el);
    scrollToBottom();
}

function appendAssistantPlaceholder() {
    const idx = state.messages.length;
    state.messages.push({ role: "assistant", content: "", _html: "" });
    hideWelcomeIfNeeded();

    const wrapper = document.createElement("div");
    wrapper.className = "message assistant";
    wrapper.id = `msg-${idx}`;

    const content = document.createElement("div");
    content.className = "message-content";
    wrapper.appendChild(content);

    dom.chatMessages.appendChild(wrapper);
    return { wrapper, content, idx };
}

function scrollToBottom() {
    requestAnimationFrame(() => {
        dom.chatMessages.scrollTop = dom.chatMessages.scrollHeight;
    });
}

// ---------------------------------------------------------------------------
// SSE 流式对话
// ---------------------------------------------------------------------------

async function sendMessage(query) {
    if (state.isStreaming) return;
    if (!query.trim()) return;

    state.isStreaming = true;
    dom.chatInput.disabled = true;
    dom.sendBtn.disabled = true;

    const userText = query.trim();
    appendUserMessage(userText);

    // 1. 保存用户消息到后端
    try {
        await apiPost("/chat/save", {
            user_id: state.userId,
            conversation_id: state.conversationId,
            role: "user",
            content: userText,
        });
    } catch (e) {
        console.error("保存用户消息失败:", e);
    }

    // 2. 创建助手占位
    const placeholder = appendAssistantPlaceholder();
    const { content: contentEl } = placeholder;
    const msgIdx = placeholder.idx;

    // ---- 打字机状态 ----
    let thinkingContent = "";
    let responseContent = "";
    let thinkingPos = 0;
    let responsePos = 0;
    let sseDone = false;
    let typewriterFinished = false;
    const CHARS_PER_TICK = 2;
    const TICK_MS = 35;

    // ---- 构建当前显示 HTML ----
    function buildDisplayHTML() {
        let html = "";
        if (thinkingContent) {
            const visible = thinkingContent.slice(0, thinkingPos);
            const cursor = thinkingPos < thinkingContent.length ? " typing-cursor" : "";
            html += `<details class="thinking-block" open>
                <summary>ReAct过程</summary>
                <div class="thinking-content${cursor}">${escapeHtml(visible)}</div>
            </details>`;
        }
        if (thinkingPos >= thinkingContent.length && (responseContent || sseDone)) {
            const visible = responseContent.slice(0, responsePos);
            const cursor = responsePos < responseContent.length ? " typing-cursor" : "";
            html += `<div class="response-content${cursor}">${escapeHtml(visible)}</div>`;
        }
        return html;
    }

    // ---- 构建最终 HTML（打字机完成后，response 用 markdown 渲染） ----
    function buildFinalHTML() {
        let html = "";
        if (thinkingContent) {
            const openAttr = responseContent ? "" : " open";
            html += `<details class="thinking-block"${openAttr}>
                <summary>ReAct过程</summary>
                <div class="thinking-content">${escapeHtml(thinkingContent)}</div>
            </details>`;
        }
        if (responseContent) {
            html += `<div class="response-content">${renderMarkdown(responseContent)}</div>`;
        } else if (!thinkingContent) {
            html = `<div class="response-content">(无回复)</div>`;
        }
        return html;
    }

    // ---- 保存 & 刷新 ----
    function finishAfterTypewriter() {
        const finalHtml = buildFinalHTML();
        contentEl.innerHTML = finalHtml;
        const finalText = responseContent || thinkingContent || "(无回复)";
        state.messages[msgIdx] = {
            role: "assistant",
            content: finalText,
            _html: finalHtml,
        };

        apiPost("/chat/save", {
            user_id: state.userId,
            conversation_id: state.conversationId,
            role: "assistant",
            content: finalText,
        }).catch((e) => console.error("保存助手消息失败:", e));

        loadSessions().then(updateSessionTitle);
    }

    // ---- 打字机定时器 ----
    const tickTimer = setInterval(() => {
        let changed = false;

        if (thinkingPos < thinkingContent.length) {
            thinkingPos = Math.min(thinkingPos + CHARS_PER_TICK, thinkingContent.length);
            changed = true;
        } else if (responsePos < responseContent.length) {
            responsePos = Math.min(responsePos + CHARS_PER_TICK, responseContent.length);
            changed = true;
        }

        if (changed) {
            contentEl.innerHTML = buildDisplayHTML();
            scrollToBottom();
        }

        if (sseDone && thinkingPos >= thinkingContent.length && responsePos >= responseContent.length) {
            clearInterval(tickTimer);
            typewriterFinished = true;
            finishAfterTypewriter();
        }
    }, TICK_MS);

    // ---- 初始 loading ----
    contentEl.innerHTML =
        '<div class="streaming-indicator"><span class="streaming-dot"></span><span class="streaming-dot"></span><span class="streaming-dot"></span></div>';
    scrollToBottom();

    // ---- SSE 读取循环 ----
    try {
        const resp = await fetch("/chat/stream", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
                message: userText,
                user_id: state.userId,
                conversation_id: state.conversationId,
            }),
        });

        if (!resp.ok) throw new Error(`HTTP ${resp.status}`);

        const reader = resp.body.getReader();
        const decoder = new TextDecoder();
        let buffer = "";

        let streamEnded = false;
        while (!streamEnded) {
            const { done, value } = await reader.read();
            if (done) break;

            buffer += decoder.decode(value, { stream: true });
            const lines = buffer.split("\n");
            buffer = lines.pop() || "";

            for (const line of lines) {
                const trimmed = line.trim();
                if (!trimmed.startsWith("data:")) continue;

                try {
                    const data = JSON.parse(trimmed.slice(5).trim());
                    if (data.done) { streamEnded = true; break; }

                    // 护栏阻断
                    if (data.type === "guard_blocked") {
                        clearInterval(tickTimer);
                        streamEnded = true;
                        if (data.fallback) {
                            responseContent = data.fallback;
                            thinkingPos = thinkingContent.length;
                            responsePos = responseContent.length;
                        } else {
                            contentEl.innerHTML = `<div class="error-banner">消息被拦截: ${escapeHtml(data.content || "内容不符合安全策略")}</div>`;
                            state.messages[msgIdx] = {
                                role: "assistant",
                                content: "[已被安全护栏拦截]",
                                _html: contentEl.innerHTML,
                            };
                        }
                        break;
                    }

                    if (data.error) throw new Error(data.content || "未知错误");

                    const chunk = data.content || "";
                    const type = data.type || "";

                    if (type === "guard_warning") {
                        // 告警标记：在思考块末尾追加提示
                        const flagList = (data.flags || []).join(", ");
                        thinkingContent += `\n[安全提醒: ${flagList}]`;
                    } else if (type === "thinking") {
                        thinkingContent += chunk;
                    } else if (type === "tool_call") {
                        thinkingContent += `\n[调用工具: ${chunk}]`;
                    } else if (type === "tool_result") {
                        thinkingPos = thinkingContent.length;
                    } else if (type === "response") {
                        thinkingPos = thinkingContent.length;
                        responseContent += chunk;
                    }
                } catch (parseErr) { /* skip */ }
            }
        }
    } catch (e) {
        console.error("流式请求失败:", e);
        clearInterval(tickTimer);
        contentEl.innerHTML = `<div class="error-banner">连接失败: ${escapeHtml(e.message)}<br>请确认后端服务已启动 (端口 8000)</div>`;
        state.messages[msgIdx] = {
            role: "assistant",
            content: `[错误] ${e.message}`,
            _html: contentEl.innerHTML,
        };
    } finally {
        sseDone = true;
        // SSE 读完即恢复输入，不等打字机播完
        state.isStreaming = false;
        dom.chatInput.disabled = false;
        dom.sendBtn.disabled = false;
        dom.chatInput.focus();
    }
}

// ---------------------------------------------------------------------------
// 事件绑定
// ---------------------------------------------------------------------------

// 侧边栏切换（移动端）
dom.sidebarToggle.addEventListener("click", () => {
    dom.sidebar.classList.toggle("open");
    dom.sidebarOverlay.classList.toggle("visible");
});

dom.sidebarOverlay.addEventListener("click", () => {
    dom.sidebar.classList.remove("open");
    dom.sidebarOverlay.classList.remove("visible");
});

// 新建对话
dom.newChatBtn.addEventListener("click", () => {
    newChat();
    // 移动端关闭侧边栏
    dom.sidebar.classList.remove("open");
    dom.sidebarOverlay.classList.remove("visible");
});

// 会话列表点击（事件委托）
dom.sessionList.addEventListener("click", async (e) => {
    const item = e.target.closest(".session-item");
    if (!item) return;

    const cid = item.dataset.cid;

    // 删除按钮
    if (e.target.closest("[data-action='delete']")) {
        e.stopPropagation();
        const titleEl = item.querySelector(".session-item-title");
        showDeleteConfirm(cid, titleEl?.textContent || "");
        return;
    }

    // 切换会话
    if (cid !== state.conversationId) {
        await switchSession(cid);
        dom.sidebar.classList.remove("open");
        dom.sidebarOverlay.classList.remove("visible");
    }
});

// 发送消息
dom.sendBtn.addEventListener("click", () => {
    const text = dom.chatInput.value;
    dom.chatInput.value = "";
    dom.chatInput.style.height = "auto";
    sendMessage(text);
});

// 键盘事件
dom.chatInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
        e.preventDefault();
        const text = dom.chatInput.value;
        dom.chatInput.value = "";
        dom.chatInput.style.height = "auto";
        sendMessage(text);
    }
});

// textarea 自适应高度
dom.chatInput.addEventListener("input", () => {
    dom.chatInput.style.height = "auto";
    dom.chatInput.style.height = Math.min(dom.chatInput.scrollHeight, 150) + "px";
});

// ---------------------------------------------------------------------------
// HTML 转义
// ---------------------------------------------------------------------------

function escapeHtml(str) {
    if (!str) return "";
    return str
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;")
        .replace(/"/g, "&quot;")
        .replace(/'/g, "&#39;");
}

// ---------------------------------------------------------------------------
// 初始化
// ---------------------------------------------------------------------------

async function init() {
    hideWelcomeIfNeeded();
    await loadSessions();
    updateSessionTitle();
    dom.chatInput.focus();
}

init();
