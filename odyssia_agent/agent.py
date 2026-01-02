
import os
import re
import logging
import json
import uuid
from datetime import datetime, timezone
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

_IDENTITY_PHRASES = (
  "what can you do",
  "what do you do",
  "who are you",
  "who am i talking to",
  "who am i speaking with",
  "what are you",
  "what is this",
  "tell me about yourself",
  "tell me about you",
  "what kinds of things",
  "what services do you offer",
  "how can you help",
)

_IDENTITY_INTENTS = {
  "identity",
  "introduction",
  "capabilities",
  "capability",
  "intro",
}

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


def _iso_timestamp() -> str:
  return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _generate_response_id(prefix: str = "resp") -> str:
  return f"{prefix}_{uuid.uuid4().hex[:8]}"


def _is_identity_query(message: str, metadata: Optional[Dict[str, Any]]) -> bool:
  text = (message or "").strip().lower()
  if not text:
    return False
  if any(phrase in text for phrase in _IDENTITY_PHRASES):
    return True
  if metadata:
    intent = str(metadata.get("intent") or "").lower()
    if intent in _IDENTITY_INTENTS:
      return True
    follow_up = str(metadata.get("followup_intent") or "").lower()
    if follow_up in _IDENTITY_INTENTS:
      return True
  # Guard simple "who/what" questions shorter than 8 tokens
  tokens = text.replace("?", "").split()
  if 0 < len(tokens) <= 8 and tokens[0] in {"who", "what"} and "you" in tokens:
    return True
  return False


def _build_identity_response(session_id: str, metadata: Optional[Dict[str, Any]]) -> Dict[str, Any]:
  return {
    "id": _generate_response_id("resp_intro"),
    "timestamp": _iso_timestamp(),
    "type": "text",
    "message": "I'm Odyssia, your winery experience concierge. I can surface curated packages, help you craft bespoke itineraries, or answer questions about specific locations. What would you like to explore?",
    "payload": None,
    "suggestedActions": [
      {"label": "Show popular experiences", "value": "show_packages", "type": "button"},
      {"label": "Start something custom", "value": "start_bespoke", "type": "button"},
    ],
  }


def _should_run_auto_search(message: str, metadata: Optional[Dict[str, Any]]) -> bool:
  """Determine whether to pre-run search_offerings for the user message."""
  if _is_identity_query(message, metadata):
    return False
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
  if _is_identity_query(message, metadata):
    return False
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
    logger.info(f"Executing search_offerings with query: '{query}', region: {region_hint}")
    raw = search_offerings(query, region=region_hint)
    try:
      payload = json.loads(raw)
      result_count = len(payload) if isinstance(payload, list) else 0
      logger.info(f"search_offerings returned {result_count} results")
    except json.JSONDecodeError:
      logger.warning("search_offerings returned non-JSON response")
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
    
    # Special check: If search_payload was empty but LLM returned offerings, it's fabricating
    if isinstance(payload, list) and payload and (search_payload is None or (isinstance(search_payload, list) and len(search_payload) == 0)):
      logger.error(f"FABRICATION DETECTED: LLM returned {len(payload)} offerings when search returned 0 results")
      # Force empty and change to text response
      finalized["type"] = "text"
      finalized["payload"] = None
      if not finalized.get("message"):
        finalized["message"] = "Sorry, there aren't any more at the moment! Would you like to explore a different category or try customizing your experience?"
    
    # Strict validation: Detect hallucinated OR modified offerings
    elif isinstance(payload, list) and payload:
      is_invalid = False
      first_item = payload[0]
      
      # Check 1: Required fields exist
      required_fields = ["id", "title", "description", "locationId", "locationName", "category"]
      if not all(field in first_item for field in required_fields):
        logger.warning(f"Missing required fields. Expected: {required_fields}, got: {list(first_item.keys())}")
        is_invalid = True
      
      # Check 2: ID must be numeric (database IDs are integers)
      if not is_invalid:
        offering_id = first_item.get("id")
        if isinstance(offering_id, str) and not offering_id.isdigit():
          logger.warning(f"Invalid offering ID format: {offering_id}. Expected numeric ID from database.")
          is_invalid = True
        elif not isinstance(offering_id, (int, str)):
          is_invalid = True
      
      # Check 3: locationId must be numeric
      if not is_invalid:
        location_id = first_item.get("locationId")
        if isinstance(location_id, str) and not location_id.isdigit():
          logger.warning(f"Invalid locationId format: {location_id}. Expected numeric ID from database.")
          is_invalid = True
        elif not isinstance(location_id, (int, str)):
          is_invalid = True
      
      # Check 4: imageUrl must be from S3 bucket (if present)
      if not is_invalid and first_item.get("imageUrl"):
        image_url = first_item.get("imageUrl")
        if isinstance(image_url, str) and "s3.ap-southeast-2.amazonaws.com/locations.photos" not in image_url:
          logger.warning(f"Invalid imageUrl: {image_url}. Expected S3 bucket URL from database.")
          is_invalid = True
      
      # Check 5: If we have search_payload, compare key fields to detect modifications
      if not is_invalid and search_payload and isinstance(search_payload, list) and search_payload:
        # Try to find matching offering by ID to verify data wasn't modified
        offering_id = first_item.get("id")
        matching_original = None
        for orig in search_payload:
          if orig.get("id") == offering_id:
            matching_original = orig
            break
        
        if matching_original:
          # Compare critical fields that should NEVER be modified
          fields_to_check = ["price", "duration", "locationName", "category"]
          for field in fields_to_check:
            if field in first_item and field in matching_original:
              if first_item[field] != matching_original[field]:
                logger.error(f"DATA MODIFICATION DETECTED: {field} changed from {matching_original[field]} to {first_item[field]}")
                is_invalid = True
                break
          
          # Check if description was shortened (sign of summarization)
          if not is_invalid and "description" in first_item and "description" in matching_original:
            orig_desc = str(matching_original["description"])
            new_desc = str(first_item["description"])
            if len(new_desc) < len(orig_desc) * 0.7:  # More than 30% shorter
              logger.error(f"DESCRIPTION SUMMARIZATION DETECTED: Original {len(orig_desc)} chars, modified {len(new_desc)} chars")
              is_invalid = True
      
      if is_invalid:
        logger.error("INVALID OFFERINGS DETECTED (hallucinated or modified) - Forcing re-search with actual database data")
        payload = None  # Force re-search
    
    if not isinstance(payload, list):
      payload = None
    
    # If we have search_payload from auto-search, use it
    final_payload = payload or search_payload
    
    # If still no payload, force a search now
    if final_payload is None:
      logger.info("No valid payload and no search_payload - executing search_offerings tool")
      _, final_payload = _execute_search(user_query, metadata)
    
    # If search returns empty/none, ensure we use empty array and inform user
    if final_payload is None or (isinstance(final_payload, list) and len(final_payload) == 0):
      logger.info("Search returned no results - setting empty payload")
      final_payload = []
      # If LLM tried to return package_recommendation type with no results, change to text
      if finalized.get("type") == "package_recommendation":
        logger.info("Converting package_recommendation to text response for no results")
        finalized["type"] = "text"
        if not finalized.get("message") or "Here are" in finalized.get("message", ""):
          finalized["message"] = "Sorry, there aren't any more at the moment! Would you like to explore a different category or try customizing your experience?"
        final_payload = None  # text type should have null payload
    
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

  return _normalize_response_schema(finalized)


def _normalize_response_schema(response: Dict[str, Any]) -> Dict[str, Any]:
  if not isinstance(response, dict):
    return response
  payload = response.get("payload")
  if isinstance(payload, dict):
    if payload.get("currentDraft"):
      response["payload"] = _normalize_bespoke_block(payload)
    elif isinstance(payload.get("builder"), dict):
      payload["builder"] = _normalize_bespoke_block(payload["builder"])
  return response


def _normalize_bespoke_block(block: Dict[str, Any]) -> Dict[str, Any]:
  normalized = dict(block)
  draft = dict(normalized.get("currentDraft") or {})

  def pop_alias(source: Dict[str, Any], *keys: str, accept: Optional[Any] = None):
    for key in keys:
      if key in source:
        value = source[key]
        if accept and not accept(value):
          continue
        return source.pop(key)
    return None

  location = draft.get("location")
  if not isinstance(location, dict):
    location = {}
  loc_id = pop_alias(draft, "location_id", "locationId", accept=lambda v: isinstance(v, (str, int)))
  if loc_id and not location.get("id"):
    location["id"] = loc_id
  loc_name = pop_alias(draft, "location_name", "locationName", accept=lambda v: isinstance(v, str))
  if not loc_name:
    loc_name = pop_alias(draft, "operator", "provider", accept=lambda v: isinstance(v, str))
  if not loc_name:
    loc_name = pop_alias(draft, "location", accept=lambda v: isinstance(v, str))
  if loc_name and not location.get("name"):
    location["name"] = loc_name
  loc_region = pop_alias(draft, "region", "destination", accept=lambda v: isinstance(v, str))
  if loc_region and not location.get("region"):
    location["region"] = loc_region
  loc_desc = pop_alias(draft, "location_description", accept=lambda v: isinstance(v, str))
  if loc_desc and not location.get("description"):
    location["description"] = loc_desc
  image_url = pop_alias(draft, "image_url", "imageUrl", "photo", "photoUrl", accept=lambda v: isinstance(v, str))
  if image_url and not location.get("imageUrl"):
    location["imageUrl"] = image_url
  if location:
    draft["location"] = location

  draft.setdefault("selectedOfferings", [])
  draft["businessCapabilities"] = _coerce_string_list(
    draft.get("businessCapabilities") or draft.get("capabilities") or []
  )

  requests_value = draft.get("specialRequests")
  if requests_value is None:
    requests_value = draft.get("special_requests")
  draft["specialRequests"] = _coerce_special_requests(requests_value)

  preferences = draft.get("preferences")
  if not isinstance(preferences, dict):
    preferences = {}
  budget = pop_alias(draft, "budget")
  if budget and not preferences.get("budget"):
    preferences["budget"] = budget
  guests = pop_alias(draft, "participants", "guests", "party_size")
  count = _coerce_positive_int(guests)
  if count is not None:
    preferences["participants"] = count
  interests = pop_alias(draft, "interests")
  if interests is not None and not preferences.get("interests"):
    preferences["interests"] = _coerce_string_list(interests)
  if "interests" not in preferences:
    preferences["interests"] = []
  draft["preferences"] = preferences

  if "summary" not in draft:
    draft["summary"] = pop_alias(draft, "description", "summary") or normalized.get("summary") or ""

  if "totalPriceEstimate" not in draft or not isinstance(draft.get("totalPriceEstimate"), dict):
    draft["totalPriceEstimate"] = {"amount": 0, "currency": "USD", "isEstimate": True}

  if not draft.get("id"):
    draft["id"] = f"enquiry_{draft.get('location', {}).get('id') or 'custom'}"
  if not draft.get("name"):
    loc_name_final = draft.get("location", {}).get("name")
    draft["name"] = f"Bespoke enquiry with {loc_name_final}" if loc_name_final else "Bespoke enquiry"

  normalized["currentDraft"] = draft
  normalized["status"] = str(normalized.get("status") or "enquiry")

  enquiry_block = normalized.get("enquiry")
  if isinstance(enquiry_block, dict):
    enquiry = dict(enquiry_block)
    enquiry_capabilities = enquiry.get("businessCapabilities") or enquiry.get("capabilities")
    enquiry["businessCapabilities"] = _coerce_string_list(enquiry_capabilities)
    enquiry_requests = enquiry.get("specialRequests") or enquiry.get("special_requests")
    enquiry["specialRequests"] = _coerce_special_requests(enquiry_requests)
    operator_block = enquiry.get("operator")
    if operator_block is None:
      operator_name = draft.get("location", {}).get("name") or pop_alias(enquiry, "operator_name")
      enquiry["operator"] = {"name": operator_name} if operator_name else {"name": "Preferred Operator"}
    elif isinstance(operator_block, str):
      enquiry["operator"] = {"name": operator_block}
    normalized["enquiry"] = enquiry

  return normalized


def _coerce_string_list(value: Any) -> List[str]:
  if isinstance(value, list):
    items: List[str] = []
    for entry in value:
      if isinstance(entry, str):
        text = entry.strip()
        if text:
          items.append(text)
      elif isinstance(entry, dict):
        desc = entry.get("description") or entry.get("name") or ""
        desc = desc.strip() if isinstance(desc, str) else ""
        if desc:
          items.append(desc)
      else:
        text = str(entry).strip()
        if text:
          items.append(text)
    return items
  if isinstance(value, str):
    text = value.strip()
    if not text:
      return []
    parts = [segment.strip() for segment in re.split(r"[;,\n]+", text) if segment.strip()]
    return parts or [text]
  return []


def _coerce_special_requests(value: Any) -> List[Dict[str, Any]]:
  requests: List[Dict[str, Any]] = []
  if isinstance(value, list):
    for idx, entry in enumerate(value, start=1):
      if isinstance(entry, dict):
        desc = entry.get("description") or entry.get("text")
        if not desc and isinstance(entry.get("value"), str):
          desc = entry["value"]
        desc = desc.strip() if isinstance(desc, str) else ""
        if not desc:
          continue
        requests.append({
          "id": entry.get("id") or f"req_{idx}",
          "description": desc,
          "status": entry.get("status") or "pending",
        })
      elif isinstance(entry, str):
        text = entry.strip()
        if text:
          requests.append({"id": f"req_{idx}", "description": text, "status": "pending"})
      else:
        text = str(entry).strip()
        if text:
          requests.append({"id": f"req_{idx}", "description": text, "status": "pending"})
    return requests
  if isinstance(value, str):
    text = value.strip()
    if text:
      requests.append({"id": "req_1", "description": text, "status": "pending"})
  return requests


def _coerce_positive_int(value: Any) -> Optional[int]:
  if isinstance(value, int):
    return value if value > 0 else None
  if isinstance(value, str):
    text = value.strip()
    if text.isdigit():
      return int(text)
  return None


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

  if _is_identity_query(original_message, normalized_metadata):
    return _build_identity_response(session_id, normalized_metadata)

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