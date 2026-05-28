# AI Agent 智能对话系统（扫地机器人客服）

基于 Multi-Agent 路由架构的智能客服系统，支持多工具自主推理、混合 RAG 检索增强生成、跨会话长期记忆和流式输出。

## 功能

| 模块 | 说明 |
|------|------|
| **Multi-Agent 路由** | Router 先做 LLM 意图分类（客服/报告），分别交给 QAAgent（6 工具）和 ReportAgent（4 工具），各持独立工具集和系统提示词，避免角色混淆。Router 内置关键词兜底 |
| **混合检索 RAG** | BM25 稀疏检索 + ChromaDB 向量检索双通道召回，RRF 融合后 Cross-Encoder 重排序。检索前对 query 做多角度改写，提升模糊问题召回。语义切分替代固定长度分块 |
| **长期记忆** | 后台异步从对话中提取用户偏好、设备型号、环境特征，key-value upsert 到数据库，后续会话自动注入 system prompt，上限 50 条 |
| **数据采集管线** | Tavily API 从知乎、贴吧、小红书定向采集真实用户反馈，按类别生成 FAQ 灌入 RAG 向量库，支持 LLM 精炼 |
| **流式输出** | FastAPI SSE 将 Agent 思考过程、工具调用和最终回答分通道传输，前端打字机效果分别渲染 |
| **会话管理** | 支持多会话切换、历史记录、自动标题生成、删除确认，数据持久化到 SQLite/MySQL |

## 架构

```
                            ┌─────────────┐
       ┌────────────────────│  FastAPI API │───────────────┐
       │  HTTP/SSE          └──────┬──────┘               │
       │                           │                       │
 ┌─────▼──────┐             ┌──────▼──────────┐     ┌─────▼──────┐
 │ HTML/JS    │             │ Multi-Agent     │     │ SQLAlchemy │
 │  (static/) │             │ Orchestrator    │     │  (数据库)   │
 └────────────┘             │  ┌───Router───┐ │     └────────────┘
                            │  │ 意图分类    │ │
                            │  ├─QAAgent───┤ │
                            │  │ 6 工具     │ │
                            │  ├─ReportAgent┤ │
                            │  │ 4 工具     │ │
                            │  └───────────┘ │
                            └──────┬─────────┘
                                   │
                      ┌────────────┼────────────┐
                      │            │            │
                 ┌────▼───┐  ┌────▼───┐  ┌─────▼─────┐
                 │  RAG   │  │ Memory │  │ Collector │
                 │Pipeline│  │Manager │  │  (采集)    │
                 └────────┘  └────────┘  └───────────┘
```

## 项目结构

```
├── agent/                  # Agent 核心
│   ├── multi_agent.py      #   Multi-Agent 编排（Router → QAAgent / ReportAgent）
│   ├── react_act.py        #   旧版单 Agent（保留）
│   └── tools/
│       ├── agent_tools.py  #   工具定义（RAG/天气/定位/联网搜索/报告等）
│       └── middleware.py   #   Agent 中间件（日志/调用追踪）
├── collector/              # 数据采集管线（新增）
│   ├── __main__.py         #   CLI 入口
│   ├── search_collector.py #   Tavily 搜索引擎采集
│   └── faq_extractor.py    #   FAQ 提取 + LLM 精炼
├── rag/                    # RAG 检索增强
│   ├── rag_service.py      #   RAG 主 Pipeline（检索→融合→重排→生成）
│   ├── bm25_retriever.py   #   BM25 稀疏检索器
│   ├── vector_store.py     #   ChromaDB 向量存储 + 文档加载
│   ├── reranker.py         #   Cross-Encoder 重排序器
│   ├── text_splitter.py    #   语义文本分割器
│   └── query_rewriter.py   #   LLM 查询改写（多角度检索）
├── model/
│   └── factory.py          # 模型工厂（Qwen3-max / text-embedding-v4）
├── config/
│   ├── rag.yml             # 模型配置
│   ├── chroma.yml          # ChromaDB + RAG 参数配置
│   ├── agent.yml           # Agent 外部数据路径
│   └── prompts.yml         # 提示词文件路径
├── prompts/
│   ├── main_prompt.txt     # QAAgent 系统提示词
│   ├── rag_summarize.txt   # RAG 总结提示词模板
│   ├── report_prompt.txt   # ReportAgent 系统提示词
│   ├── router_prompt.txt   # Router 意图分类提示词
│   └── memory_extraction.txt  # 记忆提取提示词
├── utils/
│   ├── database.py         # SQLAlchemy ORM（Conversation/Message/UserMemory）
│   ├── memory_manager.py   # 长期记忆管理（提取/注入/淘汰）
│   ├── prompt_handler.py   # 提示词加载器
│   ├── config_handler.py   # YAML 配置读取
│   ├── logger_handler.py   # 日志处理器
│   ├── file_handler.py     # 文件处理（MD5/PDF/TXT）
│   ├── input_guard.py      # 输入安全检查
│   ├── output_guard.py     # 输出安全检查
│   └── path_tool.py        # 项目路径工具
├── static/                 # 前端静态页面（HTML/CSS/JS）
├── data/                   # 知识文档（pdf/txt）+ 外部数据
├── api.py                  # FastAPI 后端入口
├── app.py                  # Streamlit 前端入口（旧版）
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
TAVILY_API_KEY=your-tavily-key    # 可选，用于联网搜索和数据采集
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
| 大模型层 | Qwen3-max（DASHSCOPE）、text-embedding-v4 |
| Agent 框架层 | LangChain（Agent / Middleware / Tool）、LangGraph、Multi-Agent 路由、ReAct |
| 知识增强层 | BM25（jieba 分词）、ChromaDB 向量检索、RRF 融合、Cross-Encoder 重排序、查询改写、语义切分 |
| 工程化能力 | FastAPI、Uvicorn、SSE 流式输出、SQLAlchemy（SQLite / MySQL）、输入输出安全校验 |
| 数据采集 | Tavily Search API、LLM FAQ 提取与精炼 |
| 前端 | HTML / JS（SSE 流式渲染）、Streamlit |
