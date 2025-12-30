
import os
import re
import logging
import json
from typing import Any, Dict, Optional, List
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
  "tour",
  "itinerary",
  "plan",
)

_HISTORY_WINDOW = int(os.getenv("AGENT_HISTORY_WINDOW", "12"))


def _format_history(history: Optional[List[Dict[str, str]]]) -> str:
  if not history:
    return ""
  relevant = history[-_HISTORY_WINDOW:]
  lines = []
  for turn in relevant:
    role = (turn.get("role") or "user").lower()
    label = "Assistant" if role.startswith("assist") else "User"
    content = str(turn.get("content") or "").strip()
    if not content:
      continue
    lines.append(f"{label}: {content}")
  return "\n".join(lines)


def _slugify(value: str) -> str:
  cleaned = re.sub(r"[^a-z0-9]+", "_", value.strip().lower())
  cleaned = cleaned.strip("_") or "custom"
  return cleaned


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


def _should_run_auto_builder(message: str, metadata: Optional[Dict[str, Any]]) -> bool:
  location_hint = None
  if metadata:
    if metadata.get("skip_auto_builder"):
      return False
    if metadata.get("force_auto_builder"):
      return True
    intent = str(metadata.get("intent", "")).lower()
    if intent in {"bespoke_builder", "builder_only", "bespoke_only", "custom_builder"}:
      return True
    if intent in {"search", "recommendation", "package_recommendation"}:
      return False
  location_hint = _extract_location_hint(message, metadata)
  has_location_context = bool(location_hint) or _metadata_has_location(metadata)
  if not has_location_context:
    return False
  text = message.lower()
  return any(keyword in text for keyword in _BESPOKE_KEYWORDS)


def _metadata_has_location(metadata: Optional[Dict[str, Any]]) -> bool:
  if not metadata:
    return False
  keys = (
    "location_id",
    "locationId",
    "location_name",
    "location",
    "region",
    "destination",
    "location_region",
  )
  for key in keys:
    val = metadata.get(key)
    if isinstance(val, str) and val.strip():
      return True
    if isinstance(val, dict):
      name = val.get("name")
      if isinstance(name, str) and name.strip():
        return True
  return False


def _extract_location_hint(message: str, metadata: Optional[Dict[str, Any]]) -> Optional[str]:
  if metadata:
    for key in ("location_name", "location", "region", "destination", "location_region"):
      val = metadata.get(key)
      if isinstance(val, str) and val.strip():
        return val.strip()
  patterns = [
    r"(?:in|at|around)\s+([A-Za-z][A-Za-z\s]+)",
    r"for\s+([A-Za-z][A-Za-z\s]+)",
  ]
  for pattern in patterns:
    match = re.search(pattern, message, re.IGNORECASE)
    if match:
      candidate = match.group(1)
      candidate = re.split(r"\b(?:tour|trip|package|experience|activity|adventure)s?\b", candidate, 1)[0]
      candidate = candidate.strip()
      if candidate:
        return candidate
  stripped = message.strip()
  cleaned = re.sub(r"\b(bespoke|package|experience|itinerary|tour|trip|draft|builder)\b.*$", "", stripped, flags=re.IGNORECASE).strip()
  if not cleaned:
    return None
  tokens = cleaned.split()
  if 0 < len(tokens) <= 5:
    capitalized = sum(1 for token in tokens if token[:1].isalpha() and token[:1].isupper())
    if capitalized >= max(1, len(tokens) - 1):
      return cleaned
  return None


def _extract_participants_hint(message: str, metadata: Optional[Dict[str, Any]]) -> Optional[int]:
  if metadata:
    participants = metadata.get("participants")
    if isinstance(participants, int) and participants > 0:
      return participants
  match = re.search(r"(\d+)\s+(?:people|participants|guests|persons)", message, re.IGNORECASE)
  if match:
    return int(match.group(1))
  return None


def _execute_search(query: str, metadata: Optional[Dict[str, Any]]):
  region_hint = None
  if metadata:
    region_hint = metadata.get("region") or metadata.get("location_region")
  try:
    raw = search_offerings(query, region=region_hint)
    try:
      payload = json.loads(raw)
    except json.JSONDecodeError:
      payload = None
    return raw, payload
  except Exception as e:
    logger.warning(f"search_offerings failed; continuing without results: {e}")
    return None, None


def _execute_builder(message: str, metadata: Optional[Dict[str, Any]]):
  location_hint = _extract_location_hint(message, metadata)
  participants_hint = _extract_participants_hint(message, metadata)
  budget_hint = None
  interests_hint = None
  currency_hint = None
  if metadata:
    budget_hint = metadata.get("budget")
    interests_hint = metadata.get("interests")
    currency_hint = metadata.get("currency")

  kwargs: Dict[str, Any] = {}
  builder_fn = start_bespoke_builder
  if location_hint:
    builder_fn = build_bespoke_builder
    kwargs["location_id"] = f"loc_{_slugify(location_hint)}"
    kwargs["location_name"] = location_hint
  if participants_hint:
    kwargs["participants"] = participants_hint
  if budget_hint:
    kwargs["budget"] = budget_hint
  if interests_hint:
    kwargs["interests"] = interests_hint
  if currency_hint:
    kwargs["currency"] = currency_hint
  if not location_hint:
    if metadata and metadata.get("location_name"):
      kwargs["location_name"] = metadata.get("location_name")
    if metadata and metadata.get("location_id"):
      kwargs["location_id"] = metadata.get("location_id")

  try:
    raw = builder_fn(**kwargs)
    payload = json.loads(raw)
    return raw, payload
  except Exception as e:
    logger.warning(f"Builder tool execution failed: {e}")
    return None, None


def _enforce_response_contract(
  response: Dict[str, Any],
  search_payload: Optional[Any],
  user_query: str,
  metadata: Optional[Dict[str, Any]],
  builder_required: bool,
  builder_payload: Optional[Any],
):
  finalized = dict(response)
  if finalized.get("suggestedActions") is None:
    finalized["suggestedActions"] = []

  if finalized.get("type") == "package_recommendation":
    payload = finalized.get("payload")
    if not isinstance(payload, list):
      payload = None
    final_payload = payload or search_payload
    if final_payload is None:
      _, final_payload = _execute_search(user_query, metadata)
    if final_payload is None:
      final_payload = []
    finalized["payload"] = final_payload

  if builder_required:
    if finalized.get("type") != "bespoke_builder":
      final_builder_payload = builder_payload
      if final_builder_payload is None:
        _, final_builder_payload = _execute_builder(user_query, metadata)
      if final_builder_payload is not None:
        finalized["type"] = "bespoke_builder"
        if not finalized.get("message"):
          finalized["message"] = "Here is a bespoke draft based on your request."
        finalized["payload"] = final_builder_payload
        if not finalized["suggestedActions"]:
          finalized["suggestedActions"] = [
            {"label": "Adjust draft", "value": "update draft", "type": "button"},
            {"label": "Confirm draft", "value": "confirm draft", "type": "button"},
          ]
    else:
      if finalized.get("payload") is None and builder_payload is not None:
        finalized["payload"] = builder_payload

  return finalized


def respond_to_text(
  message: str,
  session_id: str,
  metadata: dict | None = None,
  history: Optional[List[Dict[str, str]]] = None,
):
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

  original_message = message
  history_text = _format_history(history)
  agent_message = original_message
  if history_text:
    agent_message = f"{history_text}\n\nUser: {original_message.strip()}"
  normalized_metadata: Optional[Dict[str, Any]] = None
  if metadata:
    if isinstance(metadata, dict):
      normalized_metadata = dict(metadata)
    else:
      logger.warning(f"metadata must be a dict; received {type(metadata)}. Ignoring provided metadata.")

  auto_search = _should_run_auto_search(original_message, normalized_metadata)
  search_results_raw: str | None = None
  search_results_payload: Any | None = None
  if auto_search:
    search_results_raw, search_results_payload = _execute_search(original_message, normalized_metadata)

    if search_results_payload is not None:
      if normalized_metadata is None:
        normalized_metadata = {}
      normalized_metadata["search_results"] = search_results_payload
    elif search_results_raw is not None:
      if normalized_metadata is None:
        normalized_metadata = {}
      normalized_metadata["search_results_raw"] = search_results_raw

    if search_results_raw:
      agent_message = f"{agent_message.rstrip()}\n\n[Search Results]\n{search_results_raw}"

  metadata_for_agent = normalized_metadata if normalized_metadata else None

  auto_builder = _should_run_auto_builder(original_message, normalized_metadata)
  builder_payload_raw: str | None = None
  builder_payload: Any | None = None
  if auto_builder:
    builder_payload_raw, builder_payload = _execute_builder(original_message, normalized_metadata)
    if builder_payload is not None:
      if normalized_metadata is None:
        normalized_metadata = {}
      normalized_metadata["builder_payload"] = builder_payload
    if builder_payload_raw:
      agent_message = f"{agent_message.rstrip()}\n\n[Bespoke Draft]\n{builder_payload_raw}"
    metadata_for_agent = normalized_metadata if normalized_metadata else None

  result = None
  # Try common method names in order
  for method_name in ("respond", "run", "chat"):
    try:
      method = getattr(root_agent, method_name, None)
      if callable(method):
        # Try several signatures with session context, then minimal fallbacks
        attempts = [
          ((agent_message,), {"session_id": session_id, "metadata": metadata_for_agent}),
          ((), {"user_message": agent_message, "session_id": session_id, "metadata": metadata_for_agent}),
          ((), {"input": agent_message, "session_id": session_id, "metadata": metadata_for_agent}),
          ((agent_message,), {}),
          ((), {"user_message": agent_message}),
          ((), {"input": agent_message}),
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
          {"role": "user", "content": agent_message},
        ],
        temperature=model.temperature if hasattr(model, "temperature") else 0.1,
      )
      content = llm_result.choices[0].message["content"]
      result = json.loads(content)
    except Exception as e:
      logger.error(f"LiteLLM fallback failed: {e}")
      raise TypeError("Agent cannot be invoked and LiteLLM fallback failed")

  # Normalize to dict
  response_dict: Optional[Dict[str, Any]] = None
  if isinstance(result, str):
    try:
      response_dict = json.loads(result)
    except Exception as e:
      logger.error(f"Agent returned non-JSON string: {e}; value={result[:200]}")
      raise
  elif isinstance(result, dict):
    response_dict = result
  else:
    # Attempt to convert to dict via .model_dump() or .dict()
    try:
      response_dict = result.model_dump()  # pydantic v2 style
    except Exception:
      pass
    if response_dict is None:
      try:
        response_dict = result.dict()  # pydantic v1 style
      except Exception:
        pass
    if response_dict is None:
      raise TypeError(f"Unexpected agent result type: {type(result)}")

  return _enforce_response_contract(
    response_dict,
    search_results_payload,
    original_message,
    normalized_metadata,
    auto_builder,
    builder_payload,
  )


# EXAMPLES (DO):
# - User declines preferences and delegates choice → Build a 'bespoke_builder' draft for two with the standard romantic anniversary flow.
# - User wants to see what you build → Return a draft package and suggested actions to confirm date/city if needed.
# - User accepts any recommendation with anniversary on the 25th → Use the anniversary template; no location needed.

# EXAMPLES (DO NOT):
# - Do not stall with "I can't access activities"; instead return the fallback draft from 'scratch/bespoke_package.json' if tools fail.
# - Do not ask for location when intent is free rein and the plan is location-flexible.