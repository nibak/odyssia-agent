
import os
import logging
from typing import List, Dict, Any, Optional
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
    
    logger.info("Search results: " + json.dumps(results, indent=2))
    return json.dumps(results, indent=2)


def get_bespoke_variables() -> str:
    """
    Fetch bespoke variables from JourneyMate API.

    Makes a GET request to `{JOURNEYMATE_API_URL}/bespoke-variables` and returns
    the JSON response as a pretty-formatted string. If a Bearer token is provided
    at runtime via `set_journeymate_bearer`, it will be sent in the Authorization
    header. Environment `JOURNEYMATE_API_KEY` will not be used when a runtime
    token is present.

    Returns:
        A JSON string representing the list of bespoke variables, or an error message.
    """
    endpoint = f"{JOURNEYMATE_API_URL.rstrip('/')}/bespoke-variables"
    headers = {
        "Accept": "application/json",
    }
    # Prefer runtime bearer token from API request
    if JOURNEYMATE_BEARER:
        headers["Authorization"] = f"Bearer {JOURNEYMATE_BEARER}"
    elif JOURNEYMATE_API_KEY:
        # Fallback to env only if no runtime token provided
        headers["Authorization"] = f"Bearer {JOURNEYMATE_API_KEY}"

    try:
        logger.info(f"Fetching bespoke variables from: {endpoint}")
        resp = requests.get(endpoint, headers=headers, timeout=15)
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
    Compose a BespokeBuilderPayload using JourneyMate bespoke variables as a "Services" category.

    Args:
        location_id: Identifier of the location (e.g., "loc_domaine_odyssia").
        location_name: Human-readable name of the location.
        description: Optional description for the location card.
        image_url: Optional image URL.
        budget: Preference string (e.g., "luxury", "standard").
        participants: Number of participants.
        interests: List of interests.
        currency: Currency code for estimates.

    Returns:
        JSON string of BespokeBuilderPayload suitable for AgentResponse.payload.
    """
    try:
        raw = get_bespoke_variables()
        variables = json.loads(raw)
    except Exception as e:
        logger.error(f"Failed to load bespoke variables: {e}")
        variables = []

    # Map variables to Offering objects under Services category
    services_offerings = []
    for v in variables if isinstance(variables, list) else []:
        offer: Dict[str, Any] = {
            "id": str(v.get("id")),
            "name": v.get("name", "Service"),
            "description": v.get("description", ""),
            "category": "service",
        }
        attrs: Dict[str, Any] = {
            "Pricing Type": v.get("pricingType"),
            "Duration (mins)": v.get("duration"),
            "Availability": v.get("availability"),
            "Active": v.get("isActive"),
            "Price": v.get("price"),
        }
        # Remove None values from attributes
        offer["attributes"] = {k: val for k, val in attrs.items() if val is not None}
        services_offerings.append(offer)

    payload = {
        "status": "draft",
        "currentDraft": {
            "id": f"draft_{location_id}",
            "name": f"Custom Experience at {location_name}",
            "location": {
                "id": location_id,
                "name": location_name,
                "description": description,
                "imageUrl": image_url or None,
            },
            "totalPriceEstimate": {"amount": 0, "currency": currency, "isEstimate": True},
            "selectedOfferings": [],
            "specialRequests": [],
            "preferences": {
                "budget": budget,
                "participants": participants,
                "interests": interests or [],
            },
        },
        "availableCategories": [
            {
                "name": "Services",
                "offerings": services_offerings,
            }
        ],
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
    Convenience tool to start a Bespoke Builder without requiring known location details.
    Uses default identifiers and includes JourneyMate Services category.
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
