"""
数据库模块 - 会话和消息存储（支持SQLite/MySQL）
使用SQLAlchemy ORM管理conversations和messages表

数据库类型通过环境变量 DB_TYPE 控制:
  - 不设置 或 DB_TYPE=sqlite → 使用SQLite（开发环境，零配置）
  - DB_TYPE=mysql            → 使用MySQL（生产环境）
"""
import os
from datetime import datetime
from contextlib import contextmanager
from pathlib import Path

from dotenv import load_dotenv
from sqlalchemy import create_engine, Column, Integer, String, Text, DateTime, Index

load_dotenv()
from sqlalchemy.orm import declarative_base, sessionmaker
from sqlalchemy.exc import SQLAlchemyError

DB_TYPE = os.getenv("DB_TYPE", "mysql").lower()

if DB_TYPE == "mysql":
    # MySQL 连接配置（可通过环境变量覆盖）
    DB_HOST = os.getenv("DB_HOST", "localhost")
    DB_PORT = os.getenv("DB_PORT", "3306")
    DB_USER = os.getenv("DB_USER", "root")
    DB_PASSWORD = os.getenv("DB_PASSWORD", "")
    DB_NAME = os.getenv("DB_NAME", "ai_agent")

    DATABASE_URL = (
        f"mysql+pymysql://{DB_USER}:{DB_PASSWORD}"
        f"@{DB_HOST}:{DB_PORT}/{DB_NAME}?charset=utf8mb4"
    )
    engine = create_engine(
        DATABASE_URL,
        pool_size=10,
        max_overflow=20,
        pool_recycle=3600,
        echo=False,
    )
else:
    # SQLite（默认，零配置）
    DB_DIR = Path("data")
    DB_DIR.mkdir(exist_ok=True)
    DATABASE_URL = f"sqlite:///{DB_DIR / 'conversations.db'}"
    engine = create_engine(
        DATABASE_URL,
        echo=False,
        connect_args={"check_same_thread": False},
    )

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()


# ---------------------------------------------------------------------------
# ORM 模型
# ---------------------------------------------------------------------------

class Conversation(Base):
    """会话表"""
    __tablename__ = "conversations"

    id = Column(Integer, primary_key=True, autoincrement=True)
    user_id = Column(String(100), nullable=False, default="default_user", index=True)
    conversation_id = Column(String(50), nullable=False, unique=True, index=True)
    title = Column(String(200), nullable=True, default="新对话")
    created_at = Column(DateTime, default=datetime.now)
    updated_at = Column(DateTime, default=datetime.now, onupdate=datetime.now)


class Message(Base):
    """消息表"""
    __tablename__ = "messages"

    id = Column(Integer, primary_key=True, autoincrement=True)
    conversation_id = Column(String(50), nullable=False, index=True)
    role = Column(String(20), nullable=False)  # "user" | "assistant"
    content = Column(Text, nullable=False)
    timestamp = Column(DateTime, default=datetime.now)

    __table_args__ = (
        Index("idx_messages_conv_ts", "conversation_id", "timestamp"),
    )


class UserMemory(Base):
    """长期记忆表——跨会话存储用户信息"""
    __tablename__ = "user_memory"

    id = Column(Integer, primary_key=True, autoincrement=True)
    user_id = Column(String(100), nullable=False, index=True)
    key = Column(String(200), nullable=False)
    value = Column(Text, nullable=False)
    updated_at = Column(DateTime, default=datetime.now, onupdate=datetime.now)

    __table_args__ = (
        Index("idx_user_memory_user_key", "user_id", "key", unique=True),
    )


# ---------------------------------------------------------------------------
# 数据库操作
# ---------------------------------------------------------------------------

@contextmanager
def get_db():
    """上下文管理器方式获取数据库会话，自动关闭"""
    db = SessionLocal()
    try:
        yield db
        db.commit()
    except SQLAlchemyError:
        db.rollback()
        raise
    finally:
        db.close()


def init_db():
    """初始化数据库，创建所有表"""
    Base.metadata.create_all(bind=engine)


def create_session(user_id: str, conversation_id: str, title: str = "新对话"):
    """创建新会话记录"""
    now = datetime.now()
    with get_db() as db:
        session = Conversation(
            user_id=user_id,
            conversation_id=conversation_id,
            title=title,
            created_at=now,
            updated_at=now,
        )
        db.add(session)
        return session


def get_sessions(user_id: str):
    """获取用户的所有会话列表，按更新时间倒序"""
    with get_db() as db:
        sessions = (
            db.query(Conversation)
            .filter(Conversation.user_id == user_id)
            .order_by(Conversation.updated_at.desc())
            .all()
        )
        msg_counts = _batch_message_counts(db, [s.conversation_id for s in sessions])
        return [
            {
                "conversation_id": s.conversation_id,
                "title": s.title or "新对话",
                "created_at": s.created_at.strftime("%Y-%m-%d %H:%M:%S") if s.created_at else "",
                "updated_at": s.updated_at.strftime("%Y-%m-%d %H:%M:%S") if s.updated_at else "",
                "message_count": msg_counts.get(s.conversation_id, 0),
            }
            for s in sessions
        ]


def _batch_message_counts(db, conv_ids):
    """批量查询多个会话的消息数量"""
    if not conv_ids:
        return {}
    from sqlalchemy import func
    rows = (
        db.query(Message.conversation_id, func.count(Message.id))
        .filter(Message.conversation_id.in_(conv_ids))
        .group_by(Message.conversation_id)
        .all()
    )
    return {row[0]: row[1] for row in rows}


def save_message(conversation_id: str, role: str, content: str) -> dict:
    """保存单条消息，更新会话时间"""
    now = datetime.now()
    with get_db() as db:
        msg = Message(
            conversation_id=conversation_id,
            role=role,
            content=content,
            timestamp=now,
        )
        db.add(msg)

        # 更新会话的 updated_at
        conv = (
            db.query(Conversation)
            .filter(Conversation.conversation_id == conversation_id)
            .first()
        )
        if conv:
            conv.updated_at = now

        return {
            "id": msg.id,
            "role": msg.role,
            "content": msg.content,
            "timestamp": now.strftime("%Y-%m-%d %H:%M:%S"),
        }


def get_messages(conversation_id: str):
    """获取指定会话的全部消息，按时间升序"""
    with get_db() as db:
        messages = (
            db.query(Message)
            .filter(Message.conversation_id == conversation_id)
            .order_by(Message.id.asc())
            .all()
        )
        return [
            {
                "role": m.role,
                "content": m.content,
                "timestamp": m.timestamp.strftime("%Y-%m-%d %H:%M:%S") if m.timestamp else "",
            }
            for m in messages
        ]


def delete_session(conversation_id: str):
    """删除会话及其所有消息"""
    with get_db() as db:
        db.query(Message).filter(Message.conversation_id == conversation_id).delete()
        db.query(Conversation).filter(
            Conversation.conversation_id == conversation_id
        ).delete()


def update_session_title(conversation_id: str, title: str):
    """更新会话标题"""
    with get_db() as db:
        conv = (
            db.query(Conversation)
            .filter(Conversation.conversation_id == conversation_id)
            .first()
        )
        if conv:
            conv.title = title
            conv.updated_at = datetime.now()


# ---------------------------------------------------------------------------
# 长期记忆
# ---------------------------------------------------------------------------

def save_user_memory(user_id: str, key: str, value: str) -> dict:
    """保存/更新一条用户记忆 (upsert)"""
    now = datetime.now()
    with get_db() as db:
        existing = (
            db.query(UserMemory)
            .filter(UserMemory.user_id == user_id, UserMemory.key == key)
            .first()
        )
        if existing:
            existing.value = value
            existing.updated_at = now
        else:
            mem = UserMemory(
                user_id=user_id,
                key=key,
                value=value,
                updated_at=now,
            )
            db.add(mem)
        return {"user_id": user_id, "key": key, "value": value}


def get_user_memories(user_id: str) -> list[dict]:
    """获取用户所有记忆，按更新时间倒序"""
    with get_db() as db:
        rows = (
            db.query(UserMemory)
            .filter(UserMemory.user_id == user_id)
            .order_by(UserMemory.updated_at.desc())
            .all()
        )
        return [
            {
                "key": r.key,
                "value": r.value,
                "updated_at": r.updated_at.strftime("%Y-%m-%d %H:%M:%S") if r.updated_at else "",
            }
            for r in rows
        ]


def delete_user_memory(user_id: str, key: str):
    """删除一条用户记忆"""
    with get_db() as db:
        db.query(UserMemory).filter(
            UserMemory.user_id == user_id,
            UserMemory.key == key,
        ).delete()
