
import os
import re
import logging
from typing import List, Dict, Any, Optional, Tuple
import json
import requests
from openai import AzureOpenAI
from pinecone import Pinecone

# Set up logging
logger = logging.getLogger(__name__)

# Configuration (defaults match location_embeddor.py)
AZURE_OPENAI_ENDPOINT = os.getenv("AZURE_OPENAI_ENDPOINT", "https://kaart-mbvvcj12-eastus2.cognitiveservices.azure.com/")
AZURE_OPENAI_DEPLOYMENT = os.getenv("AZURE_OPENAI_DEPLOYMENT", "text-embedding-3-small")
AZURE_OPENAI_API_VERSION = os.getenv("AZURE_OPENAI_API_VERSION", "2024-12-01-preview")
AZURE_OPENAI_KEY = os.getenv("AZURE_OPENAI_KEY") or os.getenv("AZURE_API_KEY")

PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
PINECONE_INDEX_NAME = os.getenv("PINECONE_INDEX_NAME", "location-offerings")

# JourneyMate API configuration
JOURNEYMATE_API_URL = os.getenv("JOURNEYMATE_API_URL", "https://api.getjourneymate.com")
JOURNEYMATE_API_KEY = os.getenv("JOURNEYMATE_API_KEY")
# Runtime override from incoming API requests; prefer this over env
JOURNEYMATE_BEARER: Optional[str] = None


def _coerce_numeric_id(value: Any) -> Optional[str]:
    """Return a numeric id string if `value` looks like an integer id."""
    if value is None:
        return None
    if isinstance(value, int):
        return str(value) if value >= 0 else None
    if isinstance(value, str):
        text = value.strip()
        if text.isdigit():
            return text
    return None


def _select_location_id(metadata: Dict[str, Any]) -> Optional[str]:
    """Select the best location id from inconsistent metadata.

    JourneyMate expects a numeric `locationId`. Prefer numeric candidates when
    multiple identifiers exist (some indexes store a slug like `loc_*`).
    """
    if not isinstance(metadata, dict):
        return None

    candidate_keys = (
        "locationId",
        "location_id",
        "locationid",
        "location_location_id",
        "location_locationId",
    )

    # 1) Prefer a numeric id from any key.
    for key in candidate_keys:
        numeric = _coerce_numeric_id(metadata.get(key))
        if numeric:
            return numeric

    # 2) Otherwise, fall back to the first non-empty identifier.
    for key in candidate_keys:
        value = metadata.get(key)
        if value is None:
            continue
        if isinstance(value, (int, str)):
            text = str(value).strip()
            if text:
                return text
    return None

def set_journeymate_bearer(token: Optional[str]) -> None:
    """Set a runtime Bearer token for JourneyMate API calls.

    When provided, this token will be used for Authorization headers
    instead of any environment variable.
    """
    global JOURNEYMATE_BEARER
    JOURNEYMATE_BEARER = token if token else None

class OfferingSearcher:
    def __init__(self):
        if not AZURE_OPENAI_KEY:
            logger.error("AZURE_OPENAI_KEY not found in environment variables")
        if not PINECONE_API_KEY:
            logger.error("PINECONE_API_KEY not found in environment variables")
            
        self.azure_client = AzureOpenAI(
            api_version=AZURE_OPENAI_API_VERSION,
            azure_endpoint=AZURE_OPENAI_ENDPOINT,
            api_key=AZURE_OPENAI_KEY
        )
        
        self.pinecone_client = Pinecone(api_key=PINECONE_API_KEY)
        self.index = self.pinecone_client.Index(PINECONE_INDEX_NAME)

    def create_embedding(self, text: str) -> List[float]:
        """Create embedding for query text"""
        try:
            response = self.azure_client.embeddings.create(
                input=[text],
                model=AZURE_OPENAI_DEPLOYMENT
            )
            return response.data[0].embedding
        except Exception as e:
            logger.error(f"Error creating embedding: {e}")
            raise

    def search(self, query: str, limit: int = 5, filters: Dict = None) -> List[Dict[str, Any]]:
        """
        Search for offerings using vector similarity.
        
        Args:
            query: The search query string
            limit: Number of results to return
            filters: Optional metadata filters (e.g., {'location_region': 'Canterbury'})
        """
        try:
            logger.info(f"Searching for: {query}")
            vector = self.create_embedding(query)
            
            # Default filter to only show offerings (unless specified otherwise)
            search_filter = filters or {}
            if 'record_type' not in search_filter:
                search_filter['record_type'] = 'offering'
            
            results = self.index.query(
                vector=vector,
                top_k=limit,
                include_metadata=True,
                filter=search_filter
            )
            
            offerings = []
            for match in results['matches']:
                metadata = match.get('metadata')
                if not metadata:
                    continue

                # Location identifiers are inconsistently named in Pinecone metadata.
                # JourneyMate bespoke endpoints require numeric IDs; prefer numeric.
                location_id = _select_location_id(metadata)

                offerings.append({
                    'score': match.get('score'),
                    'id': metadata.get('id') or metadata.get('offering_id'),
                    'title': metadata.get('name') or metadata.get('offeringName'),
                    'description': metadata.get('description') or metadata.get('offering_description'),
                    'locationId': location_id,
                    'locationName': metadata.get('location_name'),
                    'locationDescription': metadata.get('location_description'),
                    'locationShortDescription': metadata.get('location_short_description'),
                    'category': metadata.get('location_attraction_name'),
                    'duration': metadata.get('duration'),
                    'price': metadata.get('price'),
                    'currency': metadata.get('currency'),
                    'provider': metadata.get('provider'),
                    'imageUrl': metadata.get('location_photo'),
                    # Optional metadata used for bespoke discovery filtering.
                    'locationHasBespoke': metadata.get('location_has_bespoke') if metadata.get('location_has_bespoke') is not None else metadata.get('locationHasBespoke'),
                })
                
            return offerings
            
        except Exception as e:
            logger.error(f"Error searching offerings: {e}")
            return []

# Initialize singleton
_searcher = None

def get_searcher():
    global _searcher
    if _searcher is None:
        try:
            _searcher = OfferingSearcher()
        except Exception as e:
            logger.error(f"Failed to initialize OfferingSearcher: {e}")
            return None
    return _searcher

def search_offerings(query: str, region: str = None) -> str:
    """
    Search for tours and activities matching the query. 
    Use this tool when the user asks for recommendations or specific activities.
    
    Args:
        query: The search query (e.g., "wine testing", "jet boat", "something relaxing").
        region: Optional region to filter by (e.g., "Canterbury", "Abel Tasman National Park").
    
    Returns:
        JSON string containing list of matching offerings with details.
    """
    searcher = get_searcher()
    if not searcher:
        return "Search service unavailable."
        
    filters = {}
    if region:
        filters['location_region'] = region
        
    # Heuristic: bespoke discovery queries typically need many locations, not just top-5 offerings.
    query_text = (query or "").lower()
    is_bespoke_discovery = (
        ("bespoke" in query_text or "custom" in query_text or "customize" in query_text or "customise" in query_text)
        and ("location" in query_text or "locations" in query_text or "operator" in query_text or "operators" in query_text)
        and ("offer" in query_text or "offers" in query_text or "have" in query_text or "has" in query_text or "support" in query_text)
    )
    limit = 30 if is_bespoke_discovery else 5

    results = searcher.search(query, limit=limit, filters=filters)
    
    return json.dumps(results, indent=2)


def get_bespoke_variables(location_id: Optional[str] = None) -> str:
    """
    Fetch bespoke variables from JourneyMate API.

    Makes a GET request to `{JOURNEYMATE_API_URL}/api/bespokeVariablesByLocation` and returns
    the JSON response as a pretty-formatted string. When `location_id` is provided,
    the request is scoped to that business via `?locationId={location_id}` to
    surface location-specific capabilities. If a Bearer token is provided at
    runtime via `set_journeymate_bearer`, it will be sent in the Authorization
    header. Environment `JOURNEYMATE_API_KEY` will not be used when a runtime
    token is present.

    Returns:
        A JSON string representing the bespoke variables (or error message).
    """
    logger.info(f"=== get_bespoke_variables called with location_id={location_id} ===")
    
    endpoint = f"{JOURNEYMATE_API_URL.rstrip('/')}/api/bespokeVariablesByLocation"
    logger.info(f"API URL: {JOURNEYMATE_API_URL}")
    logger.info(f"Full endpoint: {endpoint}")
    
    headers = {
        "Accept": "application/json",
        "Authorization": "Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJhdXRoU291cmNlIjoiZW1haWwiLCJlbWFpbCI6ImRldkBqb3VybmV5bWF0ZS5jby5ueiIsImV4cCI6MTc2OTkxMzU1OSwiaWF0IjoxNzY3MzIxNTU5LCJpc3MiOiJqb3VybmV5bWF0ZSIsInJvbGUiOiJhdXRoZW50aWNhdGVkIiwic3ViIjoiNThiMDE2OTMtYzcwOC00YTM0LWFjODQtNjg3OTVjN2Y0YzZhIiwidG9rZW5UeXBlIjoiY3VzdG9tZXIiLCJ1c2VySWQiOjV9.S9PfeiBiH9bUksKVJJXMC9yKIWyHiZNQAm4-2Z7S0HU",
    }
    params: Dict[str, Any] = {}
    if location_id:
        numeric_id = _coerce_numeric_id(location_id)
        if not numeric_id:
            logger.warning(f"Invalid locationId provided to get_bespoke_variables: {location_id}")
            return json.dumps({"error": "Invalid locationId", "locationId": str(location_id)}, indent=2)
        params["locationId"] = numeric_id
        logger.info(f"Added locationId parameter: {numeric_id}")
    else:
        logger.info("No location_id provided, fetching all variables")
    
    # Prefer runtime bearer token from API request
    token_source = "hardcoded"
    if JOURNEYMATE_BEARER:
        headers["Authorization"] = f"Bearer {JOURNEYMATE_BEARER}"
        token_source = "JOURNEYMATE_BEARER (runtime)"
        logger.info(f"Using runtime bearer token (first 20 chars): {JOURNEYMATE_BEARER[:20]}...")
    elif JOURNEYMATE_API_KEY:
        # Fallback to env only if no runtime token provided
        headers["Authorization"] = f"Bearer {JOURNEYMATE_API_KEY}"
        token_source = "JOURNEYMATE_API_KEY (env)"
        logger.info(f"Using env API key (first 20 chars): {JOURNEYMATE_API_KEY[:20]}...")
    else:
        logger.info("Using hardcoded bearer token")
    
    logger.info(f"Token source: {token_source}")
    logger.info(f"Request params: {params}")

    try:
        log_target = endpoint if not params else f"{endpoint}?locationId={params['locationId']}"
        logger.info(f"Making GET request to: {log_target}")
        
        resp = requests.get(endpoint, headers=headers, params=params or None, timeout=15)
        logger.info(f"Response status code: {resp.status_code}")
        logger.info(f"Response headers: {dict(resp.headers)}")
        
        resp.raise_for_status()
        
        data = resp.json()
        logger.info(f"Successfully fetched bespoke variables. Response keys: {list(data.keys()) if isinstance(data, dict) else 'not a dict'}")
        logger.info(f"Response data length: {len(str(data))} characters")
        
        result = json.dumps(data, indent=2)
        logger.info(f"Returning JSON string of length: {len(result)}")
        return result
    except requests.HTTPError as e:
        status = getattr(e.response, 'status_code', 'unknown')
        text = getattr(e.response, 'text', '')
        logger.error(f"HTTP error fetching bespoke variables: {status}")
        logger.error(f"Response body: {text}")
        logger.error(f"Request URL was: {log_target}")
        logger.error(f"Token source was: {token_source}")
        return f"Error fetching bespoke variables: HTTP {status}"
    except Exception as e:
        logger.error(f"Unexpected error fetching bespoke variables: {e}")
        logger.error(f"Exception type: {type(e).__name__}")
        logger.error(f"Request was to: {endpoint}")
        import traceback
        logger.error(f"Traceback: {traceback.format_exc()}")
        return "Error fetching bespoke variables."


def _normalize_text(value: Optional[str]) -> str:
    if not value:
        return ""
    cleaned = re.sub(r"[^a-z0-9]+", " ", value.lower()).strip()
    return re.sub(r"\s+", " ", cleaned)


def _clean_phrase(value: Optional[str]) -> str:
    if value is None:
        return ""
    return re.sub(r"\s+", " ", str(value)).strip()


def _extract_bespoke_dataset(data: Any) -> Tuple[List[Dict[str, Any]], Dict[str, Any], Optional[bool]]:
    variables: List[Dict[str, Any]] = []
    location_meta: Dict[str, Any] = {}
    has_bespoke: Optional[bool] = None

    if isinstance(data, dict):
        for key in ("variables", "items", "data", "offerings"):
            candidate = data.get(key)
            if isinstance(candidate, list):
                variables = [v for v in candidate if isinstance(v, dict)]
                break
        if not variables and isinstance(data.get("results"), list):
            variables = [v for v in data.get("results") if isinstance(v, dict)]
        if isinstance(data.get("location"), dict):
            location_meta = data.get("location")
        elif isinstance(data.get("meta"), dict):
            location_meta = data.get("meta")
        has_bespoke = data.get("hasBespoke")
        if has_bespoke is None and isinstance(location_meta, dict):
            has_bespoke = location_meta.get("hasBespoke")
    elif isinstance(data, list):
        variables = [v for v in data if isinstance(v, dict)]
        for v in variables:
            if v.get("hasBespoke") is not None:
                has_bespoke = bool(v.get("hasBespoke"))
                break
            if v.get("locationHasBespoke") is not None:
                has_bespoke = bool(v.get("locationHasBespoke"))
                break

    if not isinstance(location_meta, dict):
        location_meta = {}

    return variables, location_meta, has_bespoke


def _compose_capability_label(variable: Dict[str, Any]) -> str:
    name = _clean_phrase(variable.get("name"))
    summary_fields = [
        _clean_phrase(variable.get("tagline")),
        _clean_phrase(variable.get("shortDescription")),
        _clean_phrase(variable.get("description")),
    ]
    summary = next((s for s in summary_fields if s), "")
    if name and summary:
        return f"{name}: {summary}"
    return name or summary


def _build_services_catalog(variables: List[Dict[str, Any]]) -> Tuple[List[str], List[Dict[str, Any]]]:
    capabilities: List[str] = []
    services: List[Dict[str, Any]] = []
    seen_caps: set[str] = set()

    for idx, variable in enumerate(variables):
        if not isinstance(variable, dict):
            continue
        label = _compose_capability_label(variable)
        if label and label not in seen_caps:
            capabilities.append(label)
            seen_caps.add(label)

        offer: Dict[str, Any] = {
            "id": str(variable.get("id") or variable.get("uuid") or f"var_{idx}"),
            "name": variable.get("name", "Service"),
            "description": variable.get("description") or variable.get("tagline") or "Customizable service",
            "category": "service",
        }
        attrs: Dict[str, Any] = {
            "Pricing Type": variable.get("pricingType"),
            "Duration (mins)": variable.get("duration"),
            "Availability": variable.get("availability"),
            "Active": variable.get("isActive"),
            "Price": variable.get("price"),
        }
        offer["attributes"] = {k: v for k, v in attrs.items() if v is not None}
        services.append(offer)

    return capabilities, services


def _match_requests_to_capabilities(requests: Optional[List[str]], variables: List[Dict[str, Any]]) -> Tuple[List[str], List[str]]:
    if not requests:
        return [], []

    catalog: List[Tuple[str, str]] = []
    for variable in variables:
        if not isinstance(variable, dict):
            continue
        candidates = [variable.get("name"), variable.get("description"), variable.get("tagline")]
        for candidate in candidates:
            norm_candidate = _normalize_text(candidate)
            if norm_candidate:
                catalog.append((norm_candidate, str(variable.get("name") or candidate)))

    matched: List[str] = []
    missing: List[str] = []
    for requested in requests:
        norm_req = _normalize_text(requested)
        if not norm_req:
            continue
        match = next((label for token, label in catalog if norm_req in token or token in norm_req), None)
        if match:
            matched.append(match)
        else:
            missing.append(requested)

    return matched, missing


def _list_to_sentence(items: List[str]) -> str:
    if not items:
        return ""
    if len(items) == 1:
        return items[0]
    if len(items) == 2:
        return f"{items[0]} and {items[1]}"
    return ", ".join(items[:-1]) + f", and {items[-1]}"


def build_bespoke_builder(
    location_id: str,
    location_name: str,
    description: str = "",
    image_url: str = "",
    budget: str = "standard",
    participants: int = 2,
    interests: Optional[List[str]] = None,
    currency: str = "USD"
) -> str:
    """
    Compose an enquiry-style BespokeBuilderPayload summarizing what the business
    can already offer plus the unresolved special requests that need manual
    follow-up.

    Args:
        location_id: Numeric identifier of the location (e.g., "38").
        location_name: Human-readable name of the location.
        description: Optional enquiry summary supplied by the agent.
        image_url: Optional hero image for the card.
        budget: Preference string (e.g., "luxury", "standard").
        participants: Number of participants.
        interests: List of user requirements to cross-check with capabilities.
        currency: Currency code for estimates.

    Returns:
        JSON string of BespokeBuilderPayload suitable for AgentResponse.payload.
    """
    description = description or ""
    image_url = image_url or ""
    interests = interests or []

    dataset: Any = []
    try:
        # Only call the API when we have a valid numeric ID.
        if _coerce_numeric_id(location_id):
            raw = get_bespoke_variables(location_id=location_id)
            dataset = json.loads(raw)
    except Exception as e:
        logger.error(f"Failed to load bespoke variables: {e}")
        dataset = []

    variables, location_meta, has_bespoke = _extract_bespoke_dataset(dataset)
    if has_bespoke is False:
        raise ValueError(f"{location_name} does not accept bespoke enquiries.")

    capabilities, services_offerings = _build_services_catalog(variables)
    matched_capabilities, missing_requests = _match_requests_to_capabilities(interests, variables)

    special_requests_payload = [
        {
            "id": f"req_{idx+1}",
            "description": request,
            "status": "pending",
        }
        for idx, request in enumerate(missing_requests, start=1)
    ]

    enquiry_title = f"Bespoke enquiry with {location_name}"
    
    # Convert services to simple offerings format
    offerings_list = [
        {
            "id": service["id"],
            "name": service["name"],
            "description": service["description"]
        }
        for service in services_offerings
    ]
    
    # Convert special requests to simple string array
    special_requests_list = [req for req in missing_requests]
    
    payload = {
        "enquiry": {
            "title": enquiry_title,
            "date": "",  # To be filled by caller or agent
            "participants": participants,
            "offerings": offerings_list,
            "specialRequests": special_requests_list,
            "estCost": {
                "amount": "0",
                "currency": currency
            }
        }
    }

    return json.dumps(payload, indent=2)


def start_bespoke_builder(
    location_id: str = "",
    location_name: str = "Custom Experience",
    description: str = "",
    image_url: str = "",
    budget: str = "standard",
    participants: int = 2,
    interests: Optional[List[str]] = None,
    currency: str = "USD"
) -> str:
    """
    Convenience tool to start a bespoke enquiry payload without requiring known
    location details. Falls back to generic identifiers when a specific
    location cannot be resolved.
    """
    return build_bespoke_builder(
        location_id=location_id,
        location_name=location_name,
        description=description,
        image_url=image_url,
        budget=budget,
        participants=participants,
        interests=interests,
        currency=currency,
    )
