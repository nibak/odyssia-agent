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


if __name__ == "__main__":
    # Dev-only: run with uvicorn if executed directly
    import uvicorn
    uvicorn.run("server:app", host="0.0.0.0", port=int(os.getenv("PORT", 8000)), reload=False)
