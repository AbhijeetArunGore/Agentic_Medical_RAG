"""Thread-safe SQLite persistence for conversations, feedback, document metadata, and audit logs.

Uses Python's built-in sqlite3 in WAL mode with strictly parameterized queries.
Audit events never store raw prompts, patient identifiers, document text, or credentials.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from app.utils.config import settings
from app.utils.logger import get_logger

logger = get_logger("AppStore")


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class ApplicationStore:
    """Persistent operational metadata store scoped by tenant_id / owner_id."""

    def __init__(self, db_path: Optional[Path] = None):
        self.db_path = Path(db_path or (settings.VECTOR_DB_DIR / "app_metadata.sqlite3"))
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=10.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA foreign_keys=ON")
        return conn

    def _init_schema(self) -> None:
        with self._lock, self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS documents_meta (
                    document_id TEXT PRIMARY KEY,
                    tenant_id TEXT NOT NULL,
                    owner_id TEXT NOT NULL,
                    source_name TEXT NOT NULL,
                    content_hash TEXT,
                    chunk_count INTEGER NOT NULL DEFAULT 0,
                    ocr_used INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_docs_tenant ON documents_meta(tenant_id);

                CREATE TABLE IF NOT EXISTS conversations (
                    conversation_id TEXT PRIMARY KEY,
                    tenant_id TEXT NOT NULL,
                    owner_id TEXT NOT NULL,
                    title TEXT NOT NULL,
                    language TEXT NOT NULL DEFAULT 'en',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_conv_tenant ON conversations(tenant_id);

                CREATE TABLE IF NOT EXISTS messages (
                    message_id TEXT PRIMARY KEY,
                    conversation_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    citations_json TEXT NOT NULL DEFAULT '[]',
                    verified INTEGER,
                    abstained INTEGER,
                    language TEXT NOT NULL DEFAULT 'en',
                    created_at TEXT NOT NULL,
                    FOREIGN KEY(conversation_id) REFERENCES conversations(conversation_id) ON DELETE CASCADE
                );
                CREATE INDEX IF NOT EXISTS idx_msg_conv ON messages(conversation_id);

                CREATE TABLE IF NOT EXISTS feedback (
                    feedback_id TEXT PRIMARY KEY,
                    tenant_id TEXT NOT NULL,
                    owner_id TEXT NOT NULL,
                    conversation_id TEXT,
                    message_id TEXT,
                    rating TEXT NOT NULL,
                    comment TEXT,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS audit_events (
                    event_id TEXT PRIMARY KEY,
                    timestamp TEXT NOT NULL,
                    tenant_id TEXT NOT NULL,
                    actor_id TEXT NOT NULL,
                    action TEXT NOT NULL,
                    resource_type TEXT NOT NULL,
                    resource_id TEXT,
                    status_code INTEGER NOT NULL,
                    detail TEXT
                );
                CREATE INDEX IF NOT EXISTS idx_audit_ts ON audit_events(timestamp DESC);
                """
            )

    # --- Documents Metadata ---
    def record_document(
        self,
        document_id: str,
        tenant_id: str,
        owner_id: str,
        source_name: str,
        chunk_count: int,
        content_hash: str = "",
        ocr_used: bool = False,
    ) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO documents_meta
                    (document_id, tenant_id, owner_id, source_name, content_hash, chunk_count, ocr_used, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(document_id) DO UPDATE SET
                    chunk_count=excluded.chunk_count,
                    source_name=excluded.source_name,
                    ocr_used=excluded.ocr_used
                """,
                (
                    document_id,
                    tenant_id,
                    owner_id,
                    source_name[:200],
                    content_hash,
                    chunk_count,
                    1 if ocr_used else 0,
                    _utc_now(),
                ),
            )

    def get_document(self, document_id: str) -> Optional[Dict[str, Any]]:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM documents_meta WHERE document_id = ?", (document_id,)
            ).fetchone()
            return dict(row) if row else None

    def delete_document_meta(self, document_id: str) -> bool:
        with self._lock, self._connect() as conn:
            cur = conn.execute("DELETE FROM documents_meta WHERE document_id = ?", (document_id,))
            return cur.rowcount > 0

    def list_documents_meta(
        self, tenant_id: Optional[str] = None, offset: int = 0, limit: int = 20
    ) -> List[Dict[str, Any]]:
        with self._lock, self._connect() as conn:
            if tenant_id:
                rows = conn.execute(
                    "SELECT * FROM documents_meta WHERE tenant_id = ? ORDER BY created_at DESC LIMIT ? OFFSET ?",
                    (tenant_id, limit, offset),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM documents_meta ORDER BY created_at DESC LIMIT ? OFFSET ?",
                    (limit, offset),
                ).fetchall()
            return [dict(r) for r in rows]

    # --- Conversations ---
    def create_conversation(
        self, tenant_id: str, owner_id: str, title: str = "New Conversation", language: str = "en"
    ) -> Dict[str, Any]:
        cid = f"conv_{uuid.uuid4().hex[:12]}"
        now = _utc_now()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO conversations (conversation_id, tenant_id, owner_id, title, language, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (cid, tenant_id, owner_id, title[:120], language, now, now),
            )
        return {
            "conversation_id": cid,
            "tenant_id": tenant_id,
            "owner_id": owner_id,
            "title": title[:120],
            "language": language,
            "created_at": now,
            "updated_at": now,
        }

    def list_conversations(self, tenant_id: str, limit: int = 25) -> List[Dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM conversations WHERE tenant_id = ? ORDER BY updated_at DESC LIMIT ?",
                (tenant_id, limit),
            ).fetchall()
            return [dict(r) for r in rows]

    def get_conversation(self, conversation_id: str) -> Optional[Dict[str, Any]]:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM conversations WHERE conversation_id = ?", (conversation_id,)
            ).fetchone()
            if not row:
                return None
            msgs = conn.execute(
                "SELECT * FROM messages WHERE conversation_id = ? ORDER BY created_at ASC",
                (conversation_id,),
            ).fetchall()
            data = dict(row)
            data["messages"] = [
                {
                    **dict(m),
                    "citations": json.loads(m["citations_json"] or "[]"),
                }
                for m in msgs
            ]
            return data

    def add_message(
        self,
        conversation_id: str,
        role: str,
        content: str,
        citations: Optional[List[Any]] = None,
        verified: Optional[bool] = None,
        abstained: Optional[bool] = None,
        language: str = "en",
    ) -> Dict[str, Any]:
        mid = f"msg_{uuid.uuid4().hex[:12]}"
        now = _utc_now()
        cites = citations or []
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO messages
                    (message_id, conversation_id, role, content, citations_json, verified, abstained, language, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    mid,
                    conversation_id,
                    role,
                    content,
                    json.dumps(cites, ensure_ascii=False),
                    None if verified is None else (1 if verified else 0),
                    None if abstained is None else (1 if abstained else 0),
                    language,
                    now,
                ),
            )
            conn.execute(
                "UPDATE conversations SET updated_at = ? WHERE conversation_id = ?",
                (now, conversation_id),
            )
        return {
            "message_id": mid,
            "conversation_id": conversation_id,
            "role": role,
            "content": content,
            "citations": cites,
            "verified": verified,
            "abstained": abstained,
            "language": language,
            "created_at": now,
        }

    def delete_conversation(self, conversation_id: str) -> bool:
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                "DELETE FROM conversations WHERE conversation_id = ?", (conversation_id,)
            )
            return cur.rowcount > 0

    # --- Feedback ---
    def record_feedback(
        self,
        tenant_id: str,
        owner_id: str,
        rating: str,
        conversation_id: Optional[str] = None,
        message_id: Optional[str] = None,
        comment: Optional[str] = None,
    ) -> Dict[str, Any]:
        fid = f"fb_{uuid.uuid4().hex[:12]}"
        now = _utc_now()
        safe_comment = (comment or "")[:500]
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO feedback (feedback_id, tenant_id, owner_id, conversation_id, message_id, rating, comment, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (fid, tenant_id, owner_id, conversation_id, message_id, rating, safe_comment, now),
            )
        return {"feedback_id": fid, "rating": rating, "created_at": now}

    # --- Privacy-Safe Audit Log ---
    def record_audit_event(
        self,
        tenant_id: str,
        actor_id: str,
        action: str,
        resource_type: str,
        status_code: int,
        resource_id: Optional[str] = None,
        detail: Optional[str] = None,
    ) -> None:
        eid = f"aud_{uuid.uuid4().hex[:12]}"
        try:
            with self._lock, self._connect() as conn:
                conn.execute(
                    """
                    INSERT INTO audit_events
                        (event_id, timestamp, tenant_id, actor_id, action, resource_type, resource_id, status_code, detail)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        eid,
                        _utc_now(),
                        tenant_id,
                        actor_id,
                        action,
                        resource_type,
                        resource_id,
                        status_code,
                        (detail or "")[:200],
                    ),
                )
        except sqlite3.Error as exc:
            logger.warning(f"Failed to persist audit event ({exc.__class__.__name__}).")

    def list_audit_events(self, limit: int = 50) -> List[Dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM audit_events ORDER BY timestamp DESC LIMIT ?", (limit,)
            ).fetchall()
            return [dict(r) for r in rows]
