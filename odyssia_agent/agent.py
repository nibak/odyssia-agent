
import os
import logging
import json
from typing import Any, Dict, Optional
from dotenv import load_dotenv

from google.adk.agents.llm_agent import LlmAgent
from google.adk.models.lite_llm import LiteLlm

from .tools import search_offerings, get_bespoke_variables, build_bespoke_builder, start_bespoke_builder
import litellm

# Force load env variables from project root
# (Ensure this path is correct relative to where agent.py is run)
load_dotenv(dotenv_path=os.path.join(os.path.dirname(os.path.dirname(__file__)), '.env'))

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(name)s - %(message)s')
logger = logging.getLogger(__name__)


# Use LiteLlm to connect to Azure OpenAI
model = LiteLlm(
    model="azure/gpt-4.1",
    api_key=os.getenv("AZURE_API_KEY"),
    api_base=os.getenv("AZURE_API_BASE"),
    api_version=os.getenv("AZURE_API_VERSION"),
    temperature=0.1
)

## Load structured system prompt if present
_prompt_path = os.path.join(os.path.dirname(__file__), 'helper', 'Prompt.txt')
instruction_text = None
if os.path.exists(_prompt_path):
  try:
    with open(_prompt_path, 'r', encoding='utf-8') as f:
      instruction_text = f.read()
      logger.info("Loaded system prompt from helper/Prompt.txt")
  except Exception as e:
    logger.warning(f"Failed to read helper/Prompt.txt: {e}")
    
root_agent = LlmAgent(
    model=model,
    name='odyssia_agent',
    description='A sophisticated travel agent for Odyssia.',
    instruction=instruction_text,
  tools=[search_offerings, get_bespoke_variables, build_bespoke_builder, start_bespoke_builder],
)

# Optional: Enable LiteLLM debug logs via env flag
if os.getenv("LITELLM_DEBUG", "0") in {"1", "true", "True"}:
  try:
    litellm._turn_on_debug()
    logger.info("LiteLLM debug mode enabled.")
  except Exception as e:
    logger.warning(f"Failed to enable LiteLLM debug: {e}")


_BESPOKE_KEYWORDS = (
  "bespoke",
  "builder",
  "build a package",
  "build package",
  "custom package",
  "custom itinerary",
  "draft package",
  "start a package",
)

_SEARCH_KEYWORDS = (
  "recommend",
  "recommendation",
  "recommendations",
  "ideas",
  "activities",
  "things to do",
  "what to do",
  "show me",
  "find",
  "suggest",
  "suggestions",
  "experiences",
  "tours",
  "itinerary",
  "plan",
)


def _should_run_auto_search(message: str, metadata: Optional[Dict[str, Any]]) -> bool:
  """Determine whether to pre-run search_offerings for the user message."""
  if metadata:
    if metadata.get("skip_auto_search"):
      return False
    if metadata.get("force_auto_search"):
      return True
    intent = str(metadata.get("intent", "")).lower()
    if intent in {"bespoke_builder", "builder_only", "bespoke_only", "custom_builder"}:
      return False
    if intent in {"search", "recommendation", "package_recommendation"}:
      return True
  text = message.lower()
  if any(keyword in text for keyword in _BESPOKE_KEYWORDS):
    return False
  return any(keyword in text for keyword in _SEARCH_KEYWORDS)


def respond_to_text(message: str, session_id: str, metadata: dict | None = None):
  """Invoke the root agent with a user message and return parsed JSON.

  Includes `session_id` and optional `metadata` when invoking the agent to
  allow downstream components to associate context with the conversation.

  Tries common invocation methods to avoid tight coupling to ADK call signatures.
  Returns a Python dict representing the AgentResponse. If the agent returns a
  string, attempts to parse it as JSON.
  """
  if not isinstance(message, str) or not message.strip():
    raise ValueError("message must be a non-empty string")
  if not isinstance(session_id, str) or not session_id.strip():
    raise ValueError("session_id must be a non-empty string")
  logger.info(f"respond_to_text invoked for session_id={session_id}")

  normalized_metadata: Optional[Dict[str, Any]] = None
  if metadata:
    if isinstance(metadata, dict):
      normalized_metadata = dict(metadata)
    else:
      logger.warning(f"metadata must be a dict; received {type(metadata)}. Ignoring provided metadata.")

  auto_search = _should_run_auto_search(message, normalized_metadata)
  search_results_raw: str | None = None
  search_results_payload: Any | None = None
  if auto_search:
    region_hint = None
    if normalized_metadata:
      region_hint = normalized_metadata.get("region") or normalized_metadata.get("location_region")
    try:
      search_results_raw = search_offerings(message, region=region_hint)
      try:
        search_results_payload = json.loads(search_results_raw)
      except json.JSONDecodeError:
        search_results_payload = None
    except Exception as e:
      logger.warning(f"search_offerings failed; continuing without results: {e}")

    if search_results_payload is not None:
      if normalized_metadata is None:
        normalized_metadata = {}
      normalized_metadata["search_results"] = search_results_payload
    elif search_results_raw is not None:
      if normalized_metadata is None:
        normalized_metadata = {}
      normalized_metadata["search_results_raw"] = search_results_raw

    if search_results_raw:
      message = f"{message.rstrip()}\n\n[Search Results]\n{search_results_raw}"

  metadata_for_agent = normalized_metadata if normalized_metadata else None

  result = None
  # Try common method names in order
  for method_name in ("respond", "run", "chat"):
    try:
      method = getattr(root_agent, method_name, None)
      if callable(method):
        # Try several signatures with session context, then minimal fallbacks
        attempts = [
          ((message,), {"session_id": session_id, "metadata": metadata_for_agent}),
          ((), {"user_message": message, "session_id": session_id, "metadata": metadata_for_agent}),
          ((), {"input": message, "session_id": session_id, "metadata": metadata_for_agent}),
          ((message,), {}),
          ((), {"user_message": message}),
          ((), {"input": message}),
        ]
        for args, kwargs in attempts:
          try:
            if kwargs.get("metadata") is None:
              kwargs.pop("metadata")
            result = method(*args, **kwargs)
            break
          except TypeError:
            continue
        if result is not None:
          break
    except Exception as e:
      logger.warning(f"root_agent.{method_name} failed: {e}")
  # Try call as callable
  if result is None:
    logger.warning("No compatible invocation method found on root_agent (tried respond/run/chat). Falling back to LiteLLM.")
    # Fallback: use LiteLLM directly with system instruction and user message
    try:
      # Inject session context into system message to preserve conversation mapping
      session_lines = [f"Session-ID: {session_id}"]
      if metadata_for_agent:
        try:
          session_lines.append(f"Session-Metadata: { json.dumps(metadata_for_agent, ensure_ascii=False) }")
        except Exception:
          session_lines.append(f"Session-Metadata: {metadata_for_agent}")
      system_content = (instruction_text or "").strip()
      if session_lines:
        system_content = (system_content + "\n\n" + "\n".join(session_lines)).strip()
      llm_result = litellm.completion(
        model=model.model,  # use same configured model name
        messages=[
          {"role": "system", "content": system_content},
          {"role": "user", "content": message},
        ],
        temperature=model.temperature if hasattr(model, "temperature") else 0.1,
      )
      content = llm_result.choices[0].message["content"]
      result = json.loads(content)
    except Exception as e:
      logger.error(f"LiteLLM fallback failed: {e}")
      raise TypeError("Agent cannot be invoked and LiteLLM fallback failed")

  # Normalize to dict
  if isinstance(result, str):
    try:
      return json.loads(result)
    except Exception as e:
      logger.error(f"Agent returned non-JSON string: {e}; value={result[:200]}")
      raise
  elif isinstance(result, dict):
    return result
  else:
    # Attempt to convert to dict via .model_dump() or .dict()
    try:
      return result.model_dump()  # pydantic v2 style
    except Exception:
      pass
    try:
      return result.dict()  # pydantic v1 style
    except Exception:
      pass
    raise TypeError(f"Unexpected agent result type: {type(result)}")


# EXAMPLES (DO):
# - User declines preferences and delegates choice → Build a 'bespoke_builder' draft for two with the standard romantic anniversary flow.
# - User wants to see what you build → Return a draft package and suggested actions to confirm date/city if needed.
# - User accepts any recommendation with anniversary on the 25th → Use the anniversary template; no location needed.

# EXAMPLES (DO NOT):
# - Do not stall with "I can't access activities"; instead return the fallback draft from 'scratch/bespoke_package.json' if tools fail.
# - Do not ask for location when intent is free rein and the plan is location-flexible.