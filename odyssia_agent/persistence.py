import json
import logging
import os
from typing import Any, Dict, List, Optional
from uuid import uuid4

from sqlalchemy import create_engine, text
from sqlalchemy.exc import SQLAlchemyError

logger = logging.getLogger("odyssia_persistence")

_DATABASE_URL = os.getenv("DATABASE_URL")
_MAX_HISTORY_TURNS = int(os.getenv("SESSION_HISTORY_MAX_TURNS", "12"))

try:
    DB_ENGINE = create_engine(_DATABASE_URL, future=True) if _DATABASE_URL else None
    if DB_ENGINE:
        logger.info("Database-connected history enabled.")
    else:
        logger.warning("DATABASE_URL not set; using in-memory session history only.")
except Exception as e:
    DB_ENGINE = None
    logger.error(f"Failed to initialize database engine: {e}")

_IN_MEMORY_HISTORY: Dict[str, List[Dict[str, str]]] = {}
_IN_MEMORY_LAST_AGENT_MESSAGE: Dict[str, Dict[str, Any]] = {}


def _append_history_memory(session_id: str, role: str, content: Optional[str]) -> None:
    if not content:
        return
    entry = {"role": role, "content": content}
    history = _IN_MEMORY_HISTORY.setdefault(session_id, [])
    history.append(entry)
    if len(history) > _MAX_HISTORY_TURNS:
        _IN_MEMORY_HISTORY[session_id] = history[-_MAX_HISTORY_TURNS:]


def get_session_history(session_id: str) -> List[Dict[str, str]]:
    if DB_ENGINE:
        try:
            with DB_ENGINE.connect() as conn:
                rows = conn.execute(
                    text(
                        """
                        SELECT sender, content
                        FROM agent.messages
                        WHERE session_id = :session_id
                        ORDER BY created_at ASC
                        LIMIT :limit
                        """
                    ),
                    {"session_id": session_id, "limit": _MAX_HISTORY_TURNS},
                ).fetchall()
            history: List[Dict[str, str]] = []
            for row in rows:
                if not row.content:
                    continue
                role = (row.sender or "user").lower()
                if role == "agent":
                    role = "assistant"
                history.append({"role": role, "content": row.content})
            return history
        except SQLAlchemyError as e:
            logger.error(f"Failed to fetch session history from DB: {e}")
    return _IN_MEMORY_HISTORY.get(session_id, [])


def _ensure_session_record(session_id: str, user_id: Optional[str]) -> None:
    if not DB_ENGINE:
        return
    try:
        with DB_ENGINE.begin() as conn:
            conn.execute(
                text(
                    """
                    INSERT INTO agent.odyssia_sessions (id, user_id, status, created_at, last_activity_at)
                    VALUES (:id, :user_id, 'active', CURRENT_TIMESTAMP, CURRENT_TIMESTAMP)
                    ON CONFLICT (id)
                    DO UPDATE SET
                        user_id = COALESCE(EXCLUDED.user_id, agent.odyssia_sessions.user_id),
                        last_activity_at = CURRENT_TIMESTAMP
                    """
                ),
                {"id": session_id, "user_id": user_id},
            )
    except SQLAlchemyError as e:
        logger.error(f"Failed to upsert session {session_id}: {e}")


def ensure_session(session_id: str, user_id: Optional[str]) -> None:
    """Ensure a row exists in the odyssia_sessions table before message inserts."""
    _ensure_session_record(session_id, user_id)


def record_message(
    session_id: str,
    role: str,
    message_type: str,
    content: Optional[str],
    payload: Optional[Any],
    user_id: Optional[str],
) -> None:
    if not content and payload is None:
        return

    memory_role = "assistant" if role == "agent" else role

    if DB_ENGINE:
        _ensure_session_record(session_id, user_id)
        payload_json = json.dumps(payload) if payload is not None else None
        try:
            with DB_ENGINE.begin() as conn:
                conn.execute(
                    text(
                        """
                        INSERT INTO agent.messages (id, session_id, sender, message_type, content, payload, created_at)
                        VALUES (:id, :session_id, :sender, :message_type, :content, CAST(:payload AS jsonb), CURRENT_TIMESTAMP)
                        """
                    ),
                    {
                        "id": str(uuid4()),
                        "session_id": session_id,
                        "sender": role,
                        "message_type": message_type,
                        "content": content,
                        "payload": payload_json,
                    },
                )
        except SQLAlchemyError as e:
            logger.error(f"Failed to record message for session {session_id}: {e}")
            _append_history_memory(session_id, memory_role, content)
    else:
        _append_history_memory(session_id, memory_role, content)

    # Keep a lightweight, in-memory snapshot of the last agent payload.
    # This is used to preserve builder context even when DATABASE_URL is not set.
    if role == "agent":
        _IN_MEMORY_LAST_AGENT_MESSAGE[session_id] = {
            "message_type": message_type,
            "payload": payload,
            "content": content,
        }


def get_last_agent_message(session_id: str) -> Optional[Dict[str, Any]]:
    """Return the most recent agent message metadata (type, payload).

    If a DB is configured, fetch from the messages table. Otherwise, use the
    in-memory snapshot updated by record_message.
    """
    if DB_ENGINE:
        try:
            with DB_ENGINE.connect() as conn:
                row = conn.execute(
                    text(
                        """
                        SELECT message_type, payload, content
                        FROM agent.messages
                        WHERE session_id = :session_id
                          AND sender = 'agent'
                        ORDER BY created_at DESC
                        LIMIT 1
                        """
                    ),
                    {"session_id": session_id},
                ).fetchone()
            if not row:
                return None
            payload_value = None
            if row.payload is not None:
                try:
                    payload_value = json.loads(row.payload) if isinstance(row.payload, str) else row.payload
                except Exception:
                    payload_value = row.payload
            return {
                "message_type": row.message_type,
                "payload": payload_value,
                "content": row.content,
            }
        except SQLAlchemyError as e:
            logger.error(f"Failed to fetch last agent message from DB: {e}")
            return None

    return _IN_MEMORY_LAST_AGENT_MESSAGE.get(session_id)
