from typing import Optional, Any, Dict, List
import os
import json
import logging
from uuid import UUID

from fastapi import FastAPI, HTTPException, Header
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

# Ensure env is loaded similarly to the agent module
try:
    from dotenv import load_dotenv
    load_dotenv(dotenv_path=os.path.join(os.path.dirname(__file__), '.env'))
except Exception:
    pass

from odyssia_agent.agent import respond_to_text
from odyssia_agent.tools import set_journeymate_bearer
from odyssia_agent.persistence import get_session_history, record_message, ensure_session, get_last_agent_message

logger = logging.getLogger("odyssia_api")

# Best-effort in-process session cache.
# This prevents context loss when the client does not echo button values or
# when DB persistence isn't available.
_SESSION_CACHE: Dict[str, Dict[str, Any]] = {}

app = FastAPI(title="Odyssia Agent API", version="0.1.0")


class AgentRequest(BaseModel):
    message: str = Field(..., min_length=1)
    session_id: str = Field(..., min_length=1, description="Existing session identifier")
    metadata: Optional[Dict[str, Any]] = None
    user_id: str = Field(..., min_length=1)


class PromptUpdateRequest(BaseModel):
    content: str = Field(..., min_length=1)
    mode: Optional[str] = Field(default="replace", description="replace | append")


def _resolve_session_id(session_id: Optional[str]) -> str:
    if not session_id:
        raise ValueError("session_id is required")
    candidate = session_id.strip()
    if not candidate:
        raise ValueError("session_id cannot be blank")
    try:
        return str(UUID(candidate))
    except ValueError as exc:
        raise ValueError("session_id must be a valid UUID") from exc


def _require_user_id(user_id: Optional[str]) -> str:
    if not user_id:
        raise ValueError("user_id is required")
    candidate = user_id.strip()
    if not candidate:
        raise ValueError("user_id cannot be blank")
    return candidate


def _strip_bearer_token(raw_value: Optional[str]) -> Optional[str]:
    if not raw_value:
        return None
    value = raw_value.strip()
    if not value:
        return None
    if value.lower().startswith("bearer "):
        return value.split(" ", 1)[1].strip()
    return None


def _extract_journeymate_token(
    authorization: Optional[str], metadata: Optional[Dict[str, Any]]
) -> Optional[str]:
    header_token = _strip_bearer_token(authorization)
    if header_token:
        return header_token

    if isinstance(metadata, dict):
        for key in (
            "journeymateBearer",
            "journeymate_bearer",
            "journeymateToken",
            "journeymate_token",
            "bearerToken",
            "bearer_token",
        ):
            candidate = metadata.get(key)
            if isinstance(candidate, str) and candidate.strip():
                return candidate.strip()

        nested_auth = metadata.get("auth") if isinstance(metadata.get("auth"), dict) else None
        if nested_auth:
            nested_token = nested_auth.get("journeymate")
            if isinstance(nested_token, str) and nested_token.strip():
                return nested_token.strip()

    return None


def _safe_history(session_id: str) -> List[Dict[str, str]]:
    try:
        history = get_session_history(session_id)
        return history if isinstance(history, list) else []
    except Exception as exc:
        logger.error(f"Failed to fetch history for {session_id}: {exc}")
        return []


def _record_message_safe(
    session_id: str,
    *,
    role: str,
    message_type: str,
    content: Optional[str],
    payload: Optional[Any],
    user_id: Optional[str],
) -> None:
    try:
        record_message(
            session_id=session_id,
            role=role,
            message_type=message_type,
            content=content,
            payload=payload,
            user_id=user_id,
        )
    except Exception as exc:
        logger.warning(f"Failed to record message for {session_id}: {exc}")


def _ensure_session_safe(session_id: str, user_id: str) -> None:
    try:
        ensure_session(session_id, user_id)
    except Exception as exc:
        logger.warning(f"Failed to ensure session {session_id}: {exc}")


def _normalize_agent_response(result: Any) -> Dict[str, Any]:
    if isinstance(result, BaseModel):
        return result.model_dump()
    if isinstance(result, dict):
        return result
    if isinstance(result, str):
        text_result = result.strip()
        if not text_result:
            return {"type": "text", "message": ""}
        try:
            parsed = json.loads(text_result)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            return {"type": "text", "message": text_result}
    try:
        serialized = json.loads(json.dumps(result, default=str))
        if isinstance(serialized, dict):
            return serialized
    except Exception:
        pass
    return {"type": "text", "message": str(result)}


def _infer_location_from_location_selection(prior: Dict[str, Any]) -> Optional[Dict[str, str]]:
    """Infer the selected location from a prior location_selection response.

    Some clients don't send the button value (e.g., "38") and instead send
    follow-up preferences like "February and something wine related".
    In that case, we pick the location explicitly mentioned in the prior
    assistant message, falling back to a single-option payload.
    """
    if not isinstance(prior, dict):
        return None
    payload = prior.get("payload")
    if not isinstance(payload, list) or not payload:
        return None
    content = prior.get("content") or ""
    content_norm = content.lower() if isinstance(content, str) else ""

    candidates: List[Dict[str, str]] = []
    for item in payload:
        if not isinstance(item, dict):
            continue
        loc_id = str(item.get("locationId") or "").strip()
        loc_name = str(item.get("locationName") or "").strip()
        if not loc_id or not loc_id.isdigit() or not loc_name:
            continue
        candidates.append({"location_id": loc_id, "location_name": loc_name})

    if not candidates:
        return None

    # 1) Prefer a candidate whose name appears in the prior message.
    for candidate in candidates:
        if candidate["location_name"].lower() in content_norm:
            return candidate

    # 2) If only one option exists, pick it.
    if len(candidates) == 1:
        return candidates[0]

    return None


def _cache_get(session_id: str) -> Dict[str, Any]:
    return _SESSION_CACHE.setdefault(session_id, {})


def _extract_location_name_from_builder_payload(payload: Any) -> Optional[str]:
    if not isinstance(payload, dict):
        return None
    enquiry = payload.get("enquiry")
    if not isinstance(enquiry, dict):
        return None
    for key in ("locationName", "location_name"):
        val = enquiry.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    title = enquiry.get("title")
    if isinstance(title, str):
        m = title.strip()
        prefix = "Bespoke enquiry with "
        if m.startswith(prefix):
            rest = m[len(prefix):].strip()
            return rest or None
    return None


@app.get("/health")
def health_check():
    return {"status": "ok"}


@app.post("/agent/respond")
def agent_respond(req: AgentRequest, authorization: Optional[str] = Header(default=None)):
    try:
        session_id = _resolve_session_id(req.session_id)
        user_id = _require_user_id(req.user_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    token = _extract_journeymate_token(authorization, req.metadata)
    set_journeymate_bearer(token)

    _ensure_session_safe(session_id, user_id)
    history_snapshot = _safe_history(session_id)

    cache = _cache_get(session_id)

    # Preserve bespoke builder context across turns.
    # The LLM may not repeat location details when the user says things like
    # "remove Ayrburn Winery Tasting", so we pass the last builder payload
    # back in metadata for deterministic editing.
    prior = None
    try:
        prior = get_last_agent_message(session_id)
    except Exception as exc:
        logger.warning(f"Failed to fetch prior agent message: {exc}")

    if req.metadata is None:
        req.metadata = {}

    # If we have cached builder/location context and the client didn't provide it,
    # inject it.
    if "builder_payload" not in req.metadata and cache.get("builder_payload") is not None:
        req.metadata["builder_payload"] = cache.get("builder_payload")
        req.metadata.setdefault("intent", "bespoke_builder")
    if "location_id" not in req.metadata and isinstance(cache.get("location_id"), str):
        req.metadata["location_id"] = cache.get("location_id")
    if "location_name" not in req.metadata and isinstance(cache.get("location_name"), str):
        req.metadata["location_name"] = cache.get("location_name")
    if isinstance(prior, dict) and prior.get("message_type") == "bespoke_builder":
        if "builder_payload" not in req.metadata and prior.get("payload") is not None:
            req.metadata["builder_payload"] = prior.get("payload")
        # Hint intent to keep the agent in builder mode.
        req.metadata.setdefault("intent", "bespoke_builder")

        # Best-effort: cache any location name we can derive from the builder payload.
        loc_name = _extract_location_name_from_builder_payload(prior.get("payload"))
        if loc_name:
            req.metadata.setdefault("location_name", loc_name)

    # If the prior turn was a location_selection and the client did not send the
    # selected location back (common when UI keeps local state), infer it.
    if isinstance(prior, dict) and prior.get("message_type") == "location_selection":
        has_location = isinstance(req.metadata, dict) and (
            (isinstance(req.metadata.get("location_id"), str) and req.metadata.get("location_id").strip())
            or (isinstance(req.metadata.get("location_name"), str) and req.metadata.get("location_name").strip())
        )
        if not has_location:
            inferred = _infer_location_from_location_selection(prior)
            if inferred:
                req.metadata.setdefault("location_id", inferred.get("location_id"))
                req.metadata.setdefault("location_name", inferred.get("location_name"))
                req.metadata.setdefault("intent", "bespoke_builder")
                # Force builder so preference-only replies still generate a draft.
                req.metadata.setdefault("force_auto_builder", True)

    # Keep cache in sync with any explicit metadata.
    if isinstance(req.metadata.get("location_id"), str) and req.metadata.get("location_id").strip().isdigit():
        cache["location_id"] = req.metadata.get("location_id").strip()
    if isinstance(req.metadata.get("location_name"), str) and req.metadata.get("location_name").strip():
        cache["location_name"] = req.metadata.get("location_name").strip()

    _record_message_safe(
        session_id,
        role="user",
        message_type="text",
        content=req.message,
        payload=None,
        user_id=user_id,
    )

    try:
        result = respond_to_text(
            req.message,
            session_id=session_id,
            metadata=req.metadata,
            history=history_snapshot,
        )
    except ValueError as ve:
        logger.warning(f"Bad request for session {session_id}: {ve}")
        raise HTTPException(status_code=400, detail=str(ve))
    except Exception:
        logger.exception("Agent invocation failed")
        raise HTTPException(status_code=500, detail="Agent invocation failed")

    response_body = _normalize_agent_response(result)
    assistant_message = response_body.get("message") or json.dumps(response_body)
    assistant_payload = response_body.get("payload")
    assistant_type = response_body.get("type") or "text"

    # Update in-process cache.
    cache["last_type"] = assistant_type
    cache["last_payload"] = assistant_payload
    if assistant_type == "bespoke_builder" and assistant_payload is not None:
        cache["builder_payload"] = assistant_payload
        loc_name = _extract_location_name_from_builder_payload(assistant_payload)
        if loc_name:
            cache["location_name"] = loc_name
    if assistant_type == "location_selection" and assistant_payload is not None:
        cache["location_selection_payload"] = assistant_payload

    _record_message_safe(
        session_id,
        role="agent",
        message_type=assistant_type,
        content=assistant_message,
        payload=assistant_payload,
        user_id=user_id,
    )

    return JSONResponse(content=response_body)


@app.put("/admin/prompt")
def update_prompt(req: PromptUpdateRequest, authorization: Optional[str] = Header(default=None)):
    """Replace or append to the Odyssia Prompt file via an admin endpoint.

    Security: If the environment variable PROMPT_ADMIN_TOKEN is set, the request must
    include an Authorization header with a matching Bearer token. If not set, updates
    are permitted but a warning is logged.
    """
    try:
        # Auth gate using env token if configured
        incoming_token = None
        if authorization and authorization.lower().startswith("bearer "):
            incoming_token = authorization.split(" ", 1)[1].strip()
        required_token = os.getenv("PROMPT_ADMIN_TOKEN")
        if required_token:
            if not incoming_token or incoming_token != required_token:
                raise HTTPException(status_code=401, detail="Unauthorized: invalid admin token")
        else:
            logger.warning("PROMPT_ADMIN_TOKEN not set; allowing prompt update without auth")

        # Resolve target file path
        prompt_path = os.path.join(os.path.dirname(__file__), "odyssia_agent", "helper", "Prompt.txt")
        os.makedirs(os.path.dirname(prompt_path), exist_ok=True)

        # Write content based on mode
        mode = (req.mode or "replace").lower()
        if mode not in {"replace", "append"}:
            raise HTTPException(status_code=400, detail="Invalid mode. Use 'replace' or 'append'.")

        write_mode = "w" if mode == "replace" else "a"
        with open(prompt_path, write_mode, encoding="utf-8") as f:
            f.write(req.content)

        logger.info(f"Prompt file updated via API: mode={mode} path={prompt_path}")
        return JSONResponse(content={
            "status": "ok",
            "action": mode,
            "path": prompt_path,
        })
    except HTTPException:
        # Re-raise HTTP exceptions as-is
        raise
    except Exception:
        logger.exception("Failed to update prompt file")
        raise HTTPException(status_code=500, detail="Failed to update prompt file")


@app.get("/admin/prompt")
def read_prompt(authorization: Optional[str] = Header(default=None)):
    """Read and return the current Odyssia Prompt file content via an admin endpoint.

    Security: If the environment variable PROMPT_ADMIN_TOKEN is set, the request must
    include an Authorization header with a matching Bearer token. If not set, reads
    are permitted but a warning is logged.
    """
    try:
        # Auth gate using env token if configured
        incoming_token = None
        if authorization and authorization.lower().startswith("bearer "):
            incoming_token = authorization.split(" ", 1)[1].strip()
        required_token = os.getenv("PROMPT_ADMIN_TOKEN")
        if required_token:
            if not incoming_token or incoming_token != required_token:
                raise HTTPException(status_code=401, detail="Unauthorized: invalid admin token")
        else:
            logger.warning("PROMPT_ADMIN_TOKEN not set; allowing prompt read without auth")

        # Resolve target file path
        prompt_path = os.path.join(os.path.dirname(__file__), "odyssia_agent", "helper", "Prompt.txt")

        try:
            with open(prompt_path, "r", encoding="utf-8") as f:
                content = f.read()
        except FileNotFoundError:
            raise HTTPException(status_code=404, detail="Prompt file not found")

        logger.info(f"Prompt file read via API: path={prompt_path}")
        return JSONResponse(content={
            "status": "ok",
            "path": prompt_path,
            "content": content,
        })
    except HTTPException:
        # Re-raise HTTP exceptions as-is
        raise
    except Exception:
        logger.exception("Failed to read prompt file")
        raise HTTPException(status_code=500, detail="Failed to read prompt file")


if __name__ == "__main__":
    # Dev-only: run with uvicorn if executed directly
    import uvicorn
    uvicorn.run("server:app", host="0.0.0.0", port=int(os.getenv("PORT", 8000)), reload=False)
