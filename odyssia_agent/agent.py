
import os
import re
import logging
import json
import uuid
import unicodedata
from datetime import datetime, timezone
from typing import Any, Dict, Optional, List, Tuple
from dotenv import load_dotenv

from google.adk.agents.llm_agent import LlmAgent
from google.adk.models.lite_llm import LiteLlm

from .tools import search_offerings, get_bespoke_variables, build_bespoke_builder, start_bespoke_builder, compute_bespoke_est_cost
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
  "location",
  "locations",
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


_LOCATION_INDEX_CACHE: Optional[Dict[str, Dict[str, Any]]] = None


def _load_location_index() -> Dict[str, Dict[str, Any]]:
  """Load a local location index (if present) for existence/bespoke validation.

  This repo ships `scratch.json` which acts as a system-of-record snapshot.
  In production, this file may not exist; callers should treat empty index
  as "not available" and fall back to API/search-based signals.
  """
  global _LOCATION_INDEX_CACHE
  if _LOCATION_INDEX_CACHE is not None:
    return _LOCATION_INDEX_CACHE

  index: Dict[str, Dict[str, Any]] = {}
  # Allow override for deployments.
  candidate_path = os.getenv("ODYSSIA_LOCATIONS_PATH")
  if not candidate_path:
    candidate_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "scratch.json")

  try:
    if not os.path.exists(candidate_path):
      _LOCATION_INDEX_CACHE = {}
      return _LOCATION_INDEX_CACHE
    with open(candidate_path, "r", encoding="utf-8") as f:
      raw = json.load(f)
    if not isinstance(raw, list):
      _LOCATION_INDEX_CACHE = {}
      return _LOCATION_INDEX_CACHE

    for item in raw:
      if not isinstance(item, dict):
        continue
      loc_id = item.get("id")
      if not isinstance(loc_id, int):
        continue
      loc_name = item.get("name")
      has_bespoke = item.get("hasBespoke")
      loc_desc = item.get("shortDescription")
      if not isinstance(loc_desc, str) or not loc_desc.strip():
        loc_desc = item.get("description")
      loc_desc = loc_desc.strip() if isinstance(loc_desc, str) else ""
      # Pull a representative image from locationPhoto.
      image_url = ""
      photos = item.get("locationPhoto")
      if isinstance(photos, list) and photos:
        # Prefer order=0, else first photoUrl.
        ordered = None
        for p in photos:
          if isinstance(p, dict) and p.get("order") == 0 and isinstance(p.get("photoUrl"), str):
            ordered = p.get("photoUrl")
            break
        if ordered:
          image_url = ordered
        else:
          for p in photos:
            if isinstance(p, dict) and isinstance(p.get("photoUrl"), str):
              image_url = p.get("photoUrl")
              break

      index[str(loc_id)] = {
        "locationId": str(loc_id),
        "locationName": loc_name if isinstance(loc_name, str) else "",
        "imageUrl": image_url,
        "description": loc_desc,
        "hasBespoke": bool(has_bespoke) if isinstance(has_bespoke, bool) else None,
      }
  except Exception as e:
    logger.info(f"Failed to load location index from {candidate_path}: {e}")
    index = {}

  _LOCATION_INDEX_CACHE = index
  return _LOCATION_INDEX_CACHE


def _bespoke_locations_from_index(limit: int = 10) -> List[Dict[str, Any]]:
  index = _load_location_index()
  if not index:
    return []
  bespoke = [
    {
      "locationId": v.get("locationId"),
      "locationName": v.get("locationName") or "",
      "imageUrl": v.get("imageUrl") or "",
      "description": v.get("description") or "",
    }
    for v in index.values()
    if isinstance(v, dict) and v.get("hasBespoke") is True
  ]
  bespoke.sort(key=lambda x: int(x.get("locationId")) if str(x.get("locationId")).isdigit() else 10**12)
  return bespoke[: max(0, int(limit))]


def _is_bespoke_discovery_query(message: str, metadata: Optional[Dict[str, Any]]) -> bool:
  """True when the user is asking *which locations* support bespoke/custom.

  This is a guardrail: discovery should return location_selection, not a builder.
  """
  if _is_identity_query(message, metadata):
    return False
  text = (message or "").strip().lower()
  if not text:
    return False

  # Common discovery phrasing.
  bespoke_markers = ("bespoke", "custom", "customize", "customise")
  if not any(marker in text for marker in bespoke_markers):
    return False

  # If the user wants bespoke but hasn't selected a location yet, treat this as
  # discovery so we can present valid bespoke-enabled locations.
  if not _metadata_has_location(metadata):
    intent_phrases = (
      "i want",
      "want",
      "help me",
      "can you",
      "need",
    )
    if any(phrase in text for phrase in intent_phrases):
      return True

  # User is explicitly asking about locations/operators that offer bespoke.
  if "location" in text or "locations" in text or "operators" in text or "operator" in text:
    discovery_verbs = ("offer", "offers", "offering", "have", "has", "with", "support", "supports")
    question_starters = ("what ", "which ", "where ", "show me", "list", "any")
    if any(starter in text for starter in question_starters) and any(verb in text for verb in discovery_verbs):
      return True

  # "What can I customize" style discovery without naming a specific business.
  if "what can i" in text and ("custom" in text or "customize" in text or "customise" in text):
    return True
  if "what can be" in text and ("custom" in text or "customized" in text or "customised" in text):
    return True

  return False


def _extract_locations_from_offerings(search_payload: Any) -> List[Dict[str, Any]]:
  """Build distinct locations array for location_selection payload.

  NOTE: This does not guarantee bespoke capability; callers should filter using
  hasBespoke/locationHasBespoke signals or verify via get_bespoke_variables.
  """
  if not isinstance(search_payload, list):
    return []

  seen: set[str] = set()
  locations: List[Dict[str, Any]] = []
  for offering in search_payload:
    if not isinstance(offering, dict):
      continue
    location_id = offering.get("locationId")
    location_name = offering.get("locationName")
    image_url = offering.get("imageUrl")
    if location_id is None or not isinstance(location_name, str) or not location_name.strip():
      continue
    location_id_str = str(location_id)
    if location_id_str in seen:
      continue
    seen.add(location_id_str)
    locations.append({
      "locationId": location_id_str,
      "locationName": location_name,
      "imageUrl": image_url if isinstance(image_url, str) else "",
    })
  return locations


def _coerce_bool(value: Any) -> Optional[bool]:
  if isinstance(value, bool):
    return value
  if isinstance(value, int):
    if value in (0, 1):
      return bool(value)
  if isinstance(value, str):
    text = value.strip().lower()
    if text in {"true", "1", "yes", "y"}:
      return True
    if text in {"false", "0", "no", "n"}:
      return False
  return None


def _offering_has_bespoke_flag(offering: Dict[str, Any]) -> Optional[bool]:
  # Try a few common keys that may appear in search metadata.
  for key in (
    "locationHasBespoke",
    "hasBespoke",
    "has_bespoke",
    "location_has_bespoke",
  ):
    if key in offering:
      coerced = _coerce_bool(offering.get(key))
      if coerced is not None:
        return coerced
  # Nested location meta occasionally appears.
  loc = offering.get("location")
  if isinstance(loc, dict):
    for key in ("hasBespoke", "locationHasBespoke", "has_bespoke"):
      if key in loc:
        coerced = _coerce_bool(loc.get(key))
        if coerced is not None:
          return coerced
  return None


def _parse_has_bespoke_from_variables(raw: Any) -> Optional[bool]:
  """Parse hasBespoke signal from get_bespoke_variables response."""
  if isinstance(raw, dict):
    # Common error payloads should fail closed.
    if raw.get("error"):
      return False

    value = _coerce_bool(raw.get("hasBespoke"))
    if value is not None:
      return value

    # Some implementations wrap variables under a known key.
    for key in ("variables", "data", "items", "results"):
      block = raw.get(key)
      if isinstance(block, list):
        return True if len(block) > 0 else False

    for key in ("location", "meta"):
      block = raw.get(key)
      if isinstance(block, dict):
        value = _coerce_bool(block.get("hasBespoke"))
        if value is not None:
          return value
    return None
  if isinstance(raw, list):
    # Most commonly the API returns a list of bespoke variables. Treat any
    # non-empty list as bespoke-capable.
    if len(raw) == 0:
      return False
    for entry in raw:
      if not isinstance(entry, dict):
        continue
      value = _coerce_bool(entry.get("hasBespoke"))
      if value is not None:
        return value
      value = _coerce_bool(entry.get("locationHasBespoke"))
      if value is not None:
        return value
      # If the list contains a structured error, fail closed.
      if entry.get("error"):
        return False

    return True
  return None


def _filter_bespoke_locations(search_payload: Any, metadata: Optional[Dict[str, Any]]) -> List[Dict[str, Any]]:
  """Return distinct locations where bespoke capability is verified true."""
  if not isinstance(search_payload, list):
    return []

  # If we have a local index, use it as the source of truth for existence and
  # bespoke capability.
  local_index = _load_location_index()

  # Collect distinct location candidates with best-effort hasBespoke flags.
  candidates_by_id: Dict[str, Dict[str, Any]] = {}
  flags_by_id: Dict[str, Optional[bool]] = {}
  candidate_order: List[str] = []

  for offering in search_payload:
    if not isinstance(offering, dict):
      continue
    loc_id = offering.get("locationId")
    loc_name = offering.get("locationName")
    if loc_id is None or not isinstance(loc_name, str) or not loc_name.strip():
      continue
    loc_id_str = str(loc_id)
    if local_index:
      indexed = local_index.get(loc_id_str)
      if not indexed:
        continue
      if indexed.get("hasBespoke") is not True:
        continue
    if loc_id_str not in candidates_by_id:
      image_url = offering.get("imageUrl")
      loc_desc = offering.get("locationDescription") or offering.get("location_description") or offering.get("location_short_description")
      if not loc_desc:
        loc_desc = offering.get("locationShortDescription")
      loc_desc = loc_desc.strip() if isinstance(loc_desc, str) else ""
      candidates_by_id[loc_id_str] = {
        "locationId": loc_id_str,
        "locationName": loc_name,
        "imageUrl": image_url if isinstance(image_url, str) else "",
        "description": loc_desc,
      }
      flags_by_id[loc_id_str] = _offering_has_bespoke_flag(offering)
      candidate_order.append(loc_id_str)
    else:
      # If we have no image yet, fill it.
      if not candidates_by_id[loc_id_str].get("imageUrl") and isinstance(offering.get("imageUrl"), str):
        candidates_by_id[loc_id_str]["imageUrl"] = offering.get("imageUrl")
      # If we have no description yet, fill it.
      if not candidates_by_id[loc_id_str].get("description"):
        loc_desc = offering.get("locationDescription") or offering.get("location_description") or offering.get("location_short_description")
        if not loc_desc:
          loc_desc = offering.get("locationShortDescription")
        loc_desc = loc_desc.strip() if isinstance(loc_desc, str) else ""
        if loc_desc:
          candidates_by_id[loc_id_str]["description"] = loc_desc
      # If we don't yet have a flag, try to infer.
      if flags_by_id.get(loc_id_str) is None:
        flags_by_id[loc_id_str] = _offering_has_bespoke_flag(offering)

  if not candidates_by_id:
    return []

  # If we have a local index, candidates are already verified.
  if local_index:
    verified: List[Dict[str, Any]] = []
    for loc_id_str in candidate_order:
      loc = candidates_by_id.get(loc_id_str)
      if not isinstance(loc, dict):
        continue
      verified.append({
        "locationId": str(loc.get("locationId") or loc_id_str),
        "locationName": str(loc.get("locationName") or "").strip(),
        "imageUrl": str(loc.get("imageUrl") or ""),
        "description": str(loc.get("description") or ""),
      })
    return [
      loc for loc in verified
      if isinstance(loc, dict)
      and isinstance(loc.get("locationId"), str) and loc.get("locationId")
      and isinstance(loc.get("locationName"), str) and loc.get("locationName")
      and isinstance(loc.get("imageUrl"), str)
      and isinstance(loc.get("description"), str)
    ]

  # Always verify bespoke capability via JourneyMate before returning locations.
  # This avoids stale/incorrect `locationHasBespoke` metadata (and prevents
  # showing locations that don't exist in the bespoke system).
  MAX_VERIFY = 25
  verified: List[Dict[str, Any]] = []

  to_verify: List[str] = []
  for loc_id_str in candidate_order:
    flag = flags_by_id.get(loc_id_str)
    if flag is False:
      continue
    # JourneyMate bespoke endpoints require numeric IDs.
    if not loc_id_str.isdigit():
      continue
    to_verify.append(loc_id_str)

  for loc_id_str in to_verify[:MAX_VERIFY]:
    try:
      raw = get_bespoke_variables(location_id=loc_id_str)
      parsed = json.loads(raw) if isinstance(raw, str) else raw
      has_bespoke = _parse_has_bespoke_from_variables(parsed)
      if has_bespoke is True:
        loc = candidates_by_id[loc_id_str]
        verified.append({
          "locationId": str(loc.get("locationId") or loc_id_str),
          "locationName": str(loc.get("locationName") or "").strip(),
          "imageUrl": str(loc.get("imageUrl") or ""),
          "description": str(loc.get("description") or ""),
        })
    except Exception as e:
      logger.info(f"Skipping bespoke verification for location_id={loc_id_str}: {e}")

  # Filter out any incomplete entries (defensive).
  return [
    loc for loc in verified
    if isinstance(loc, dict)
    and isinstance(loc.get("locationId"), str) and loc.get("locationId")
    and isinstance(loc.get("locationName"), str) and loc.get("locationName")
    and isinstance(loc.get("imageUrl"), str)
    and isinstance(loc.get("description"), str)
  ]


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
  # Allow search even if bespoke keywords are present, as long as search keywords are also found
  # (e.g. "what locations offer bespoke packages")
  return any(keyword in text for keyword in _SEARCH_KEYWORDS)


def _should_run_auto_builder(message: str, metadata: Optional[Dict[str, Any]]) -> bool:
  if _is_identity_query(message, metadata):
    return False
  # Discovery questions should not trigger a builder draft.
  if _is_bespoke_discovery_query(message, metadata):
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
    r"with\s+([A-Za-z][A-Za-z\s&'\-]+)",
    r"(?:operator|company|provider)\s*[:\-]\s*([A-Za-z][A-Za-z\s&'\-]+)",
  ]
  for pattern in patterns:
    match = re.search(pattern, message, re.IGNORECASE)
    if match:
      candidate = match.group(1)
      candidate = re.split(r"\b(?:tour|trip|package|experience|activity|adventure)s?\b", candidate, 1)[0]
      candidate = candidate.strip()
      if candidate:
        return candidate
  # Fallback: pick a likely proper-noun phrase from the message.
  stripped = message.strip()
  if not stripped:
    return None

  # Find sequences of capitalized words (e.g., "Appellation Wine Tours").
  candidates = re.findall(r"\b([A-Z][A-Za-z&'\-]+(?:\s+[A-Z][A-Za-z&'\-]+){1,6})\b", stripped)
  if candidates:
    # Prefer phrases that look like operators.
    preferred = [c for c in candidates if re.search(r"\b(Tours|Wine|Winery|Vineyards|Estate)\b", c)]
    pick_from = preferred or candidates
    # Choose the last such phrase (often the most specific at end of sentence).
    chosen = pick_from[-1].strip()
    if chosen:
      return chosen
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


def _extract_offering_removal_hint(message: str) -> Optional[str]:
  """Extract an offering name the user wants removed/excluded."""
  if not isinstance(message, str):
    return None
  text = message.strip()
  if not text:
    return None

  # Some clients append UI metadata like "Filters:" on subsequent lines.
  # Only parse the user-intent portion to avoid missing matches.
  head = text.split("\n\nFilters:", 1)[0].strip()
  if head:
    text = head

  # Prefer an explicitly quoted name if present (handles straight + curly quotes).
  quoted = re.findall(r"[\"\u201c\u201d\u2018\u2019']([^\"\u201c\u201d\u2018\u2019']+)[\"\u201c\u201d\u2018\u2019']", text)
  if quoted:
    candidate = quoted[-1].strip()
    if candidate:
      return candidate

  patterns = [
    r"\b(?:i\s+)?do\s+not\s+want\s+([^\n\r]+)",
    r"\b(?:i\s+)?don't\s+want\s+([^\n\r]+)",
    r"\bremove\s+([^\n\r]+)",
    r"\bexclude\s+([^\n\r]+)",
    r"\bomit\s+([^\n\r]+)",
    r"\bwithout\s+([^\n\r]+)",
    r"\b(?:do\s+not|don't)\s+include\s+([^\n\r]+)",
  ]
  for pat in patterns:
    match = re.search(pat, text, re.IGNORECASE)
    if match:
      candidate = match.group(1).strip().strip("\"'\u201c\u201d\u2018\u2019")
      # Trim common filler phrasing.
      candidate = re.sub(r"^(?:to\s+include|include|to\s+have|have|any|the)\s+", "", candidate, flags=re.IGNORECASE).strip()
      return candidate or None
  return None


def _normalize_text(value: Any) -> str:
  if not isinstance(value, str):
    return ""
  text = unicodedata.normalize("NFKD", value)
  text = text.lower().strip()
  # Normalize common curly quotes to reduce mismatch.
  text = (
    text.replace("\u2018", "'")
        .replace("\u2019", "'")
        .replace("\u201c", '"')
        .replace("\u201d", '"')
  )
  # Keep alphanumerics and whitespace; treat punctuation as separators.
  text = re.sub(r"[^a-z0-9\s]+", " ", text)
  return re.sub(r"\s+", " ", text).strip()


def _normalize_offering_name(value: str) -> str:
  norm = _normalize_text(value)
  # Remove common stopwords that often differ between user phrasing and catalog.
  norm = re.sub(r"\b(and|the|a|an|at)\b", " ", norm)
  return re.sub(r"\s+", " ", norm).strip()


def _apply_offering_removal_to_payload(prior_payload: Any, offering_name: str) -> Optional[Dict[str, Any]]:
  """Remove offerings by (case-insensitive) name match from prior builder payload."""
  if not offering_name or not isinstance(offering_name, str):
    return None
  if not isinstance(prior_payload, dict):
    return None
  enquiry = prior_payload.get("enquiry")
  if not isinstance(enquiry, dict):
    return None
  offerings = enquiry.get("offerings")
  if not isinstance(offerings, list):
    return None

  target_norm = _normalize_offering_name(offering_name)
  if not target_norm:
    return None

  kept: List[Dict[str, Any]] = []
  removed = 0
  for off in offerings:
    if not isinstance(off, dict):
      continue
    name = off.get("name")
    name_norm = _normalize_offering_name(name) if isinstance(name, str) else ""
    # Remove if exact match or strong substring match.
    if name_norm and (name_norm == target_norm or target_norm in name_norm or name_norm in target_norm):
      removed += 1
      continue
    kept.append(off)

  if removed == 0:
    return None

  updated = dict(prior_payload)
  updated_enquiry = dict(enquiry)
  updated_enquiry["offerings"] = kept

  # Recompute estimated cost based on remaining offerings.
  try:
    location_id = str(updated_enquiry.get("locationId") or "").strip()
    participants = updated_enquiry.get("participants")
    pax = participants if isinstance(participants, int) and participants > 0 else 1
    currency = "NZD"
    est_cost = updated_enquiry.get("estCost")
    if isinstance(est_cost, dict) and isinstance(est_cost.get("currency"), str) and est_cost.get("currency").strip():
      currency = est_cost.get("currency").strip()
    offering_ids = [str(o.get("id")) for o in kept if isinstance(o, dict) and o.get("id")]
    if location_id and offering_ids:
      updated_enquiry["estCost"] = compute_bespoke_est_cost(
        location_id=location_id,
        offering_ids=offering_ids,
        participants=pax,
        currency=currency,
      )
    else:
      updated_enquiry["estCost"] = {"amount": "0", "currency": currency}
  except Exception:
    pass

  updated["enquiry"] = updated_enquiry
  return updated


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

  def _verify_bespoke_location_id(loc_id_str: str) -> bool:
    """Return True only if JourneyMate indicates bespoke is available."""
    if not isinstance(loc_id_str, str) or not loc_id_str.strip().isdigit():
      return False
    try:
      raw = get_bespoke_variables(location_id=loc_id_str.strip())
      parsed = json.loads(raw) if isinstance(raw, str) else raw
      return _parse_has_bespoke_from_variables(parsed) is True
    except Exception:
      return False

  # Prefer explicit numeric location id from metadata (server/UI selection).
  meta_location_id = None
  meta_location_name = None
  if isinstance(metadata, dict):
    # Strong preference: if we already have a draft, always trust its location.
    builder_payload = metadata.get("builder_payload")
    if isinstance(builder_payload, dict):
      enquiry = builder_payload.get("enquiry")
      if isinstance(enquiry, dict):
        draft_loc_id = enquiry.get("locationId") or enquiry.get("location_id")
        draft_loc_name = enquiry.get("locationName") or enquiry.get("location_name")
        if isinstance(draft_loc_id, (str, int)) and str(draft_loc_id).strip().isdigit():
          meta_location_id = str(draft_loc_id).strip()
        if isinstance(draft_loc_name, str) and draft_loc_name.strip():
          meta_location_name = draft_loc_name.strip()

    # Fall back to explicit metadata fields.
    meta_location_id = metadata.get("location_id") or metadata.get("locationId")
    meta_location_name = metadata.get("location_name") or metadata.get("locationName")

  if isinstance(meta_location_id, (str, int)) and str(meta_location_id).strip().isdigit():
    candidate_id = str(meta_location_id).strip()
    # Guardrail: reject numeric ids that don't actually have bespoke variables.
    if _verify_bespoke_location_id(candidate_id):
      builder_fn = build_bespoke_builder
      kwargs["location_id"] = candidate_id
      if isinstance(meta_location_name, str) and meta_location_name.strip():
        kwargs["location_name"] = meta_location_name.strip()
      elif location_hint:
        kwargs["location_name"] = location_hint

  if location_hint and "location_id" not in kwargs:
    # If we only have a human name, try to resolve a numeric locationId via search.
    resolved_location_id: Optional[str] = None
    resolved_location_name: Optional[str] = None
    _, payload = _execute_search(location_hint, metadata)
    if isinstance(payload, list):
      hint_norm = (location_hint or "").strip().lower()
      # Collect candidate ids in priority order, then verify bespoke.
      candidates: List[Tuple[str, str]] = []
      seen_ids: set[str] = set()
      for offering in payload:
        if not isinstance(offering, dict):
          continue
        loc_name = offering.get("locationName")
        loc_id = offering.get("locationId")
        if not (isinstance(loc_name, str) and isinstance(loc_id, (str, int))):
          continue
        loc_id_str = str(loc_id).strip()
        loc_name_str = loc_name.strip()
        if not loc_id_str or not loc_id_str.isdigit() or loc_id_str in seen_ids:
          continue
        # Prefer names that match the hint.
        priority = 0 if (hint_norm and hint_norm in loc_name_str.lower()) else 1
        candidates.append((str(priority), loc_id_str + "|" + loc_name_str))
        seen_ids.add(loc_id_str)

      # Sort by priority while keeping stable order for same priority.
      candidates_sorted: List[Tuple[str, str]] = sorted(candidates, key=lambda x: x[0])
      for _prio, packed in candidates_sorted:
        loc_id_str, loc_name_str = packed.split("|", 1)
        if _verify_bespoke_location_id(loc_id_str):
          resolved_location_id = loc_id_str
          resolved_location_name = loc_name_str
          break

    if resolved_location_id and resolved_location_id.isdigit():
      builder_fn = build_bespoke_builder
      kwargs["location_id"] = resolved_location_id
    kwargs["location_name"] = resolved_location_name or location_hint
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

  # If the LLM claims a bespoke_builder, always enforce the canonical
  # tool-generated payload shape to avoid hallucinated IDs and schemas.
  if finalized.get("type") == "bespoke_builder":
    # Always prefer the tool-built payload when available (auto_builder)
    # so the LLM cannot fabricate offering IDs or schemas.
    if builder_payload is not None:
      finalized["payload"] = builder_payload
      if not finalized.get("message"):
        finalized["message"] = "Here is a bespoke draft based on your request."
      if not finalized["suggestedActions"]:
        finalized["suggestedActions"] = [
          {"label": "Adjust draft", "value": "update draft", "type": "button"},
          {"label": "Confirm draft", "value": "confirm draft", "type": "button"},
        ]
    else:
      # Rebuild via tools using best-effort hints. Even if the LLM payload
      # *looks* like a tool payload, we don't trust it.
      payload = finalized.get("payload")
      hint_meta = dict(metadata or {})
      if isinstance(payload, dict):
        # Accept either camelCase or snake_case.
        loc_id = payload.get("locationId") or payload.get("location_id")
        loc_name = payload.get("locationName") or payload.get("location_name")
        if isinstance(loc_id, (str, int)):
          hint_meta["location_id"] = str(loc_id).strip()
        if isinstance(loc_name, str) and loc_name.strip():
          hint_meta["location_name"] = loc_name.strip()

        participants = payload.get("participants")
        if isinstance(participants, int) and participants > 0:
          hint_meta["participants"] = participants
        interests = payload.get("interests")
        if isinstance(interests, list):
          hint_meta["interests"] = [str(i) for i in interests if isinstance(i, (str, int))]

        budget = payload.get("budget")
        if isinstance(budget, str) and budget.strip():
          hint_meta["budget"] = budget.strip()
        currency = payload.get("currency")
        if isinstance(currency, str) and currency.strip():
          hint_meta["currency"] = currency.strip()

      _, rebuilt = _execute_builder(user_query, hint_meta)
      if rebuilt is not None:
        finalized["payload"] = rebuilt
        if not finalized.get("message"):
          finalized["message"] = "Here is a bespoke draft based on your request."
        if not finalized["suggestedActions"]:
          finalized["suggestedActions"] = [
            {"label": "Adjust draft", "value": "update draft", "type": "button"},
            {"label": "Confirm draft", "value": "confirm draft", "type": "button"},
          ]

  # If the LLM returns a location_selection, never trust its payload.
  # Rebuild it from real data sources to prevent nonexistent/non-bespoke locations.
  if finalized.get("type") == "location_selection":
    locations = _bespoke_locations_from_index(limit=10)
    if not locations:
      final_search_payload = search_payload
      if final_search_payload is None:
        _, final_search_payload = _execute_search(user_query, metadata)
      locations = _filter_bespoke_locations(final_search_payload, metadata)

    if locations:
      finalized["type"] = "location_selection"
      finalized["payload"] = locations
      if not finalized.get("message"):
        finalized["message"] = "Here are locations that offer bespoke experiences. Please select one to continue."
      finalized["suggestedActions"] = [
        {
          "label": f"Select {loc.get('locationName')}",
          "value": str(loc.get("locationId")),
          "type": "button",
        }
        for loc in locations
        if isinstance(loc, dict) and loc.get("locationId") and loc.get("locationName")
      ]
      return _normalize_response_schema(finalized)

    finalized["type"] = "text"
    finalized["payload"] = None
    finalized["message"] = "Sorry, I couldn't find any bespoke-enabled locations at the moment. Would you like to explore standard experiences instead?"
    finalized["suggestedActions"] = finalized.get("suggestedActions") or []
    return _normalize_response_schema(finalized)

  # Bespoke discovery routing: always return location_selection using distinct
  # locations derived from search_offerings results.
  if _is_bespoke_discovery_query(user_query, metadata):
    final_search_payload = search_payload
    if final_search_payload is None:
      _, final_search_payload = _execute_search(user_query, metadata)
    locations = _filter_bespoke_locations(final_search_payload, metadata)

    if locations:
      finalized["type"] = "location_selection"
      finalized["payload"] = locations
      if not finalized.get("message"):
        finalized["message"] = "Here are locations that offer bespoke experiences. Please select one to continue."
      # Ensure suggested actions align to payload (LLM may hallucinate wrong IDs).
      finalized["suggestedActions"] = [
        {
          "label": f"Select {loc.get('locationName')}",
          "value": str(loc.get("locationId")),
          "type": "button",
        }
        for loc in locations
        if isinstance(loc, dict) and loc.get("locationId") and loc.get("locationName")
      ]
      # Never allow a builder payload for discovery.
      return _normalize_response_schema(_normalize_response_schema(finalized))

    # If no locations are found, provide a safe text fallback.
    finalized["type"] = "text"
    finalized["payload"] = None
    if not finalized.get("message"):
      finalized["message"] = "Sorry, I couldn't find any bespoke-enabled locations at the moment. Would you like to explore a different category instead?"
    finalized["suggestedActions"] = finalized.get("suggestedActions") or []
    return _normalize_response_schema(finalized)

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

  # Guardrail: never publish individual offering prices in any circumstance.
  # Strip common price-related fields from any outgoing payload.
  PRICE_KEYS = {
    "price",
    "pricingType",
    "pricing_type",
    "childPrice",
    "child_price",
    "adultPrice",
    "adult_price",
    "perPersonPrice",
    "per_person_price",
    "fixedPrice",
    "fixed_price",
    "cost",
  }

  def _redact_prices(value: Any) -> Any:
    if isinstance(value, list):
      return [_redact_prices(v) for v in value]
    if isinstance(value, dict):
      cleaned: Dict[str, Any] = {}
      for k, v in value.items():
        if k in PRICE_KEYS:
          continue
        cleaned[k] = _redact_prices(v)
      return cleaned
    return value

  payload = response.get("payload")
  if payload is not None:
    response["payload"] = _redact_prices(payload)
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
    draft["totalPriceEstimate"] = {"amount": 0, "currency": "NZD", "isEstimate": True}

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

  # If we have an existing bespoke builder payload and the user is requesting
  # to remove an offering, apply the edit deterministically.
  prebuilt_builder_payload: Any | None = None
  prebuilt_builder_payload_raw: str | None = None

  prior_builder_payload = None
  if normalized_metadata and isinstance(normalized_metadata.get("builder_payload"), dict):
    prior_builder_payload = normalized_metadata.get("builder_payload")
  removal_hint = _extract_offering_removal_hint(original_message)
  if removal_hint:
    logger.debug(
      "Offering removal requested; hint='%s'; prior_builder_payload=%s",
      removal_hint,
      True if prior_builder_payload else False,
    )
  if prior_builder_payload and removal_hint:
    updated = _apply_offering_removal_to_payload(prior_builder_payload, removal_hint)
    if updated is not None:
      try:
        before_count = len(prior_builder_payload.get("enquiry", {}).get("offerings", []))
        after_count = len(updated.get("enquiry", {}).get("offerings", []))
        logger.debug("Offering removal applied; offerings %s -> %s", before_count, after_count)
      except Exception:
        pass
      # Treat as an auto_builder result so the response contract will enforce it.
      prebuilt_builder_payload_raw = json.dumps(updated)
      prebuilt_builder_payload = updated
      if normalized_metadata is None:
        normalized_metadata = {}
      normalized_metadata["builder_payload"] = prebuilt_builder_payload
      # Ensure the agent sees the updated draft in-context.
      agent_message = f"{agent_message.rstrip()}\n\n[Bespoke Draft]\n{prebuilt_builder_payload_raw}"
    else:
      logger.debug("Offering removal could not be applied (no match found).")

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

  # If we prebuilt a builder payload (e.g., remove offering), prefer it over
  # re-running the builder tool.
  builder_payload_raw: str | None = None
  builder_payload: Any | None = None
  auto_builder = False
  if prebuilt_builder_payload is not None:
    auto_builder = True
    builder_payload = prebuilt_builder_payload
    builder_payload_raw = prebuilt_builder_payload_raw
  else:
    auto_builder = _should_run_auto_builder(original_message, normalized_metadata)
    if auto_builder:
      builder_payload_raw, builder_payload = _execute_builder(original_message, normalized_metadata)

      # Fallback: if the user asked to remove an offering but we didn't have a
      # prior payload to edit, apply the removal to the freshly built payload.
      if removal_hint and isinstance(builder_payload, dict):
        updated = _apply_offering_removal_to_payload(builder_payload, removal_hint)
        if updated is not None:
          try:
            before_count = len(builder_payload.get("enquiry", {}).get("offerings", []))
            after_count = len(updated.get("enquiry", {}).get("offerings", []))
            logger.debug(
              "Offering removal applied post-build; hint='%s'; offerings %s -> %s",
              removal_hint,
              before_count,
              after_count,
            )
          except Exception:
            logger.debug("Offering removal applied post-build; hint='%s'", removal_hint)
          builder_payload = updated
          builder_payload_raw = json.dumps(updated)
          if normalized_metadata is None:
            normalized_metadata = {}
          normalized_metadata["builder_payload"] = updated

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