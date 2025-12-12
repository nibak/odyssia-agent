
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
                offerings.append({
                    'score': match['score'],
                    **match['metadata']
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


def get_bespoke_variables() -> str:
    """
    Fetch bespoke variables from JourneyMate API.

    Makes a GET request to `{JOURNEYMATE_API_URL}/bespoke-variables` and returns
    the JSON response as a pretty-formatted string. If an API key is provided via
    `JOURNEYMATE_API_KEY`, it will be sent as a Bearer token.

    Returns:
        A JSON string representing the list of bespoke variables, or an error message.
    """
    endpoint = f"{JOURNEYMATE_API_URL.rstrip('/')}/bespoke-variables"
    headers = {
        "Accept": "application/json",
    }
    if JOURNEYMATE_API_KEY:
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
