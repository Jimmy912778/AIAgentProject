# AI Agent 智能对话系统（扫地机器人客服）

基于 LangChain ReAct Agent 的企业级智能客服系统，支持多工具自主推理、混合 RAG 检索增强生成、跨会话长期记忆和流式输出。

## 功能

| 模块 | 说明 |
|------|------|
| **ReAct Agent** | 基于 LangChain 构建，封装 7 个工具（RAG 检索、天气查询、定位、用户识别、月份获取、外部数据拉取、报告上下文填充），支持中间件日志监控和运行时动态提示词切换 |
| **混合检索 RAG** | BM25 稀疏检索（jieba 分词 + Okapi BM25）+ ChromaDB 向量检索双通道召回，经 RRF 融合后由 Cross-Encoder 重排序，支持 BAAI/bge-reranker-v2-m3 和嵌入向量余弦相似度两套重排模式 |
| **语义文本分割** | 基于句子嵌入向量余弦相似度自动检测主题边界切分文档，替代固定大小分割 |
| **长期记忆** | LLM 后台异步提取对话中的持久事实，存入数据库，后续会话自动注入 system prompt |
| **流式输出** | FastAPI SSE 将ReAct过程和最终回答分通道传输，前端打字机效果分别渲染 |
| **会话管理** | 支持多会话切换、历史记录、自动标题生成、删除确认，数据持久化到 SQLite/MySQL |

## 架构

```
                            ┌─────────────┐
       ┌────────────────────│  FastAPI API │───────────────┐
       │  HTTP/SSE          └──────┬──────┘               │
       │                           │                       │
 ┌─────▼──────┐             ┌──────▼──────┐        ┌──────▼──────┐
 │ Streamlit  │             │  ReAct Agent │        │ SQLAlchemy  │
 │  (app.py)  │             │  (核心推理)   │        │  (数据库)    │
 └────────────┘             └──────┬──────┘        └──────────────┘
 ┌────────────┐                    │
 │ HTML/JS    │         ┌──────────┼──────────┐
 │  (static/) │         │          │          │
 └────────────┘    ┌────▼───┐ ┌───▼────┐ ┌───▼──────┐
                   │  RAG   │ │ Memory │ │  Tools   │
                   │ Pipeline│ │Manager │ │ (7个工具) │
                   └────────┘ └────────┘ └──────────┘
```

## 项目结构

```
├── agent/                  # Agent 核心
│   ├── react_act.py        #   ReAct Agent 主类 + 流式执行
│   └── tools/
│       ├── agent_tools.py  #   7 个工具定义（RAG/天气/定位/报告等）
│       └── middleware.py   #   Agent 中间件（日志/提示词切换）
├── rag/                    # RAG 检索增强
│   ├── rag_service.py      #   RAG 主 Pipeline（检索→融合→重排→生成）
│   ├── bm25_retriever.py   #   BM25 稀疏检索器
│   ├── vector_store.py     #   ChromaDB 向量存储 + 文档加载
│   ├── reranker.py         #   Cross-Encoder 重排序器
│   └── text_splitter.py    #   语义文本分割器
├── model/
│   └── factory.py          # 模型工厂（Qwen3-max / text-embedding-v4）
├── config/
│   ├── rag.yml             # 模型配置（chat/embedding model name）
│   ├── chroma.yml          # ChromaDB + RAG 参数配置
│   ├── agent.yml           # Agent 外部数据路径
│   └── prompts.yml         # 提示词文件路径
├── prompts/
│   ├── main_prompt.txt     # Agent 系统提示词（ReAct 思考准则 + 工具说明 + 示例）
│   ├── rag_summarize.txt   # RAG 总结提示词模板
│   ├── report_prompt.txt   # 报告生成提示词（运行时动态切换）
│   └── memory_extraction.txt  # 记忆提取提示词
├── utils/
│   ├── database.py         # SQLAlchemy ORM（Conversation/Message/UserMemory）
│   ├── memory_manager.py   # 长期记忆管理（提取/注入/淘汰）
│   ├── prompt_handler.py   # 提示词加载器
│   ├── config_handler.py   # YAML 配置读取
│   ├── logger_handler.py   # 日志处理器（支持轮转/JSON格式）
│   ├── file_handler.py     # 文件处理（MD5/PDF/TXT 加载）
│   └── path_tool.py        # 项目路径工具
├── static/                 # 前端静态页面（HTML/CSS/JS）
├── data/                   # 知识文档（pdf/txt）+ 外部数据
├── api.py                  # FastAPI 后端入口（/chat/stream, /chat/sessions 等）
├── app.py                  # Streamlit 前端入口
└── requirements.txt
```

## 快速开始

### 环境要求

- Python 3.10+
- DashScope API Key（阿里云百炼平台）

### 安装

```bash
# 创建虚拟环境
python -m venv .venv
source .venv/bin/activate  # Linux/macOS
# .venv\Scripts\activate   # Windows

# 安装依赖
pip install -r requirements.txt
```

### 配置

1. 设置环境变量（写入 `.env` 文件）：
```
DASHSCOPE_API_KEY=your-api-key
```

2. 切换数据库类型（`.env` 中追加，默认为 MySQL）：
```
# 使用 SQLite（零配置）
DB_TYPE=sqlite

# 使用 MySQL
DB_TYPE=mysql
DB_HOST=localhost
DB_PORT=3306
DB_USER=root
DB_PASSWORD=yourpassword
DB_NAME=ai_agent
```

3. 将知识文档放入 `data/` 目录（支持 `.txt` 和 `.pdf` 格式）

### 启动

**后端 API：**
```bash
python api.py
# FastAPI 运行在 http://localhost:8000
```

**前端（二选一）：**

Streamlit：
```bash
streamlit run app.py
```

HTML 静态页面：
```
浏览器访问 http://localhost:8000
```

## API 接口

| 方法 | 路径 | 说明 |
|------|------|------|
| `POST` | `/chat/stream` | 流式对话（SSE） |
| `GET` | `/chat/sessions` | 获取会话列表 |
| `DELETE` | `/chat/sessions/{id}` | 删除会话 |
| `POST` | `/chat/save` | 保存单条消息 |
| `GET` | `/chat/history` | 获取对话历史 |

## 技术栈

| 层级 | 技术 |
|------|------|
| LLM 框架 | LangChain（Agent/Middleware/Tool）、LangGraph |
| 模型 | Qwen3-max（DashScope）、text-embedding-v4 |
| 检索 | BM25（jieba 分词）+ ChromaDB + Cross-Encoder 重排序 |
| 后端 | FastAPI + Uvicorn |
| 数据库 | SQLAlchemy ORM（SQLite/MySQL 双模式） |
| 前端 | Streamlit / HTML + JS（SSE 流式渲染） |
