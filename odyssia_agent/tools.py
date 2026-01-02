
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

                offerings.append({
                    'score': match.get('score'),
                    'id': metadata.get('id') or metadata.get('offering_id'),
                    'title': metadata.get('name') or metadata.get('offeringName'),
                    'description': metadata.get('description') or metadata.get('offering_description'),
                    'locationId': metadata.get('locationId') or metadata.get('location_id'),
                    'locationName': metadata.get('location_name'),
                    'category': metadata.get('location_attraction_name'),
                    'duration': metadata.get('duration'),
                    'price': metadata.get('price'),
                    'currency': metadata.get('currency'),
                    'provider': metadata.get('provider'),
                    'imageUrl': metadata.get('location_photo')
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
        
    results = searcher.search(query, limit=5, filters=filters)
    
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
    endpoint = f"{JOURNEYMATE_API_URL.rstrip('/')}/api/bespokeVariablesByLocation"
    headers = {
        "Accept": "application/json",
        "Authorization": "Bearer ",
    }
    params: Dict[str, Any] = {}
    if location_id:
        params["locationId"] = location_id
    # Prefer runtime bearer token from API request
    if JOURNEYMATE_BEARER:
        headers["Authorization"] = f"Bearer {JOURNEYMATE_BEARER}"
    elif JOURNEYMATE_API_KEY:
        # Fallback to env only if no runtime token provided
        headers["Authorization"] = f"Bearer {JOURNEYMATE_API_KEY}"

    try:
        log_target = endpoint if not params else f"{endpoint}?locationId={params['locationId']}"
        logger.info(f"Fetching bespoke variables from: {log_target}")
        resp = requests.get(endpoint, headers=headers, params=params or None, timeout=15)
        resp.raise_for_status()
        data = resp.json()
        return json.dumps(data, indent=2)
    except requests.HTTPError as e:
        status = getattr(e.response, 'status_code', 'unknown')
        text = getattr(e.response, 'text', '')
        logger.error(f"HTTP error fetching bespoke variables: {status} {text}")
        return f"Error fetching bespoke variables: HTTP {status}"
    except Exception as e:
        logger.error(f"Unexpected error fetching bespoke variables: {e}")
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
        location_id: Identifier of the location (e.g., "loc_domaine_odyssia").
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

    try:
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

    guest_label = "guest" if participants == 1 else "guests"
    summary_parts = []
    if description.strip():
        summary_parts.append(description.strip())
    else:
        summary_parts.append(
            f"Your request will be sent to {location_name} as a bespoke enquiry for {participants} {guest_label}."
        )
    if budget:
        summary_parts.append(f"Budget preference: {budget}.")
    if interests:
        summary_parts.append(f"Key priorities: {_list_to_sentence(interests[:4])}.")
    summary_text = " ".join(summary_parts).strip()

    if matched_capabilities:
        reason_text = f"They already support {_list_to_sentence(matched_capabilities[:3])}, which aligns with your brief."
    elif capabilities:
        reason_text = f"They can accommodate bespoke services such as {_list_to_sentence(capabilities[:3])}."
    else:
        reason_text = f"{location_name} accepts bespoke enquiries and can tailor the experience to your preferences."

    enquiry_title = f"Bespoke enquiry with {location_name}"
    location_description = location_meta.get("description") or description
    hero_image = image_url or location_meta.get("imageUrl") or location_meta.get("photoUrl")

    payload = {
        "status": "enquiry",
        "currentDraft": {
            "id": f"enquiry_{location_id}",
            "name": enquiry_title,
            "location": {
                "id": location_id,
                "name": location_name,
                "description": location_description,
                "imageUrl": hero_image,
            },
            "summary": summary_text,
            "businessCapabilities": capabilities,
            "totalPriceEstimate": {"amount": 0, "currency": currency, "isEstimate": True},
            "selectedOfferings": [],
            "specialRequests": special_requests_payload,
            "preferences": {
                "budget": budget,
                "participants": participants,
                "interests": interests,
            },
        },
        "availableCategories": [
            {
                "name": "Services",
                "offerings": services_offerings,
            }
        ] if services_offerings else [],
        "enquiry": {
            "title": enquiry_title,
            "summary": summary_text,
            "operator": {
                "name": location_name,
                "reason": reason_text,
                "hasBespoke": True if has_bespoke is None else bool(has_bespoke),
            },
            "businessCapabilities": capabilities,
            "matchedRequests": matched_capabilities,
            "specialRequests": special_requests_payload,
        },
    }

    return json.dumps(payload, indent=2)


def start_bespoke_builder(
    location_id: str = "loc_unknown",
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
