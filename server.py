from typing import Optional, Any, Dict
import os
import logging

from fastapi import FastAPI, HTTPException, Header
from fastapi.responses import JSONResponse
from pydantic import BaseModel

# Ensure env is loaded similarly to the agent module
try:
    from dotenv import load_dotenv
    load_dotenv(dotenv_path=os.path.join(os.path.dirname(__file__), '.env'))
except Exception:
    pass

from odyssia_agent.agent import respond_to_text
from odyssia_agent.tools import set_journeymate_bearer

logger = logging.getLogger("odyssia_api")

app = FastAPI(title="Odyssia Agent API", version="0.1.0")


class ChatRequest(BaseModel):
    # Required session identifier to tie requests to a conversation
    session_id: str
    message: str
    metadata: Optional[Dict[str, Any]] = None


class PromptUpdateRequest(BaseModel):
    # New prompt content to write to the helper file
    content: str
    # replace: overwrite file; append: add to end
    mode: Optional[str] = "replace"


@app.get("/health")
def health() -> Dict[str, str]:
    return {"status": "ok"}


@app.post("/agent/respond")
def agent_respond(req: ChatRequest, authorization: Optional[str] = Header(default=None)):
    try:
        # Capture Bearer token from incoming request headers and set runtime override
        token = None
        if authorization and authorization.lower().startswith("bearer "):
            token = authorization.split(" ", 1)[1].strip()
        set_journeymate_bearer(token)

        # Log session context; downstream components can be extended to use it
        logger.info(f"Session: {req.session_id} - Processing message")

        result = respond_to_text(req.message, session_id=req.session_id, metadata=req.metadata)
        # Ensure it's JSON-serializable
        return JSONResponse(content=result)
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except Exception as e:
        logger.exception("Agent invocation failed")
        raise HTTPException(status_code=500, detail="Agent invocation failed")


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
