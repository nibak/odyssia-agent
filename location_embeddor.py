#!/usr/bin/env python3

import json
import os
import requests
from typing import List, Dict, Any
import logging
from openai import AzureOpenAI
from pinecone import Pinecone, ServerlessSpec
import time
from dotenv import load_dotenv

load_dotenv('.env')

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class LocationEmbedder:
    def __init__(self):
        # Azure OpenAI configuration
        self.azure_openai_api_key = os.getenv("AZURE_API_KEY")
        self.azure_openai_endpoint = os.getenv("AZURE_OPENAI_ENDPOINT", "https://kaart-mbvvcj12-eastus2.cognitiveservices.azure.com/")
        self.azure_openai_deployment = os.getenv("AZURE_OPENAI_DEPLOYMENT", "text-embedding-3-small")
        self.azure_openai_api_version = os.getenv("AZURE_OPENAI_API_VERSION", "2024-12-01-preview")
        
        # Pinecone configuration
        self.pinecone_api_key = os.getenv("PINECONE_API_KEY")
        self.pinecone_environment = os.getenv("PINECONE_ENVIRONMENT", "us-east-1")
        self.pinecone_index_name = os.getenv("PINECONE_INDEX_NAME", "location-offerings")
        
        if not self.azure_openai_api_key:
            raise ValueError("AZURE_API_KEY environment variable is required")
        if not self.pinecone_api_key:
            raise ValueError("PINECONE_API_KEY environment variable is required")
        
        self.azure_openai_client = AzureOpenAI(
            api_version=self.azure_openai_api_version,
            azure_endpoint=self.azure_openai_endpoint,
            api_key=self.azure_openai_api_key
        )
        self.pinecone_client = Pinecone(api_key=self.pinecone_api_key)
        
        # API endpoints
        self.locations_endpoint = "https://api.getjourneymate.com/locations"
        
        # Use the provided token
        self.bearer_token = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJhdXRoU291cmNlIjoiZW1haWwiLCJlbWFpbCI6InRlc3RAZ21haWwuY29tIiwiZXhwIjoxNzY2MzAxOTY2LCJmb3JjZVBhc3N3b3JkUmVzZXQiOmZhbHNlLCJpYXQiOjE3NjYyMTU1NjYsImlzcyI6ImpvdXJuZXltYXRlIiwicm9sZSI6ImlzZGV2Iiwic2NvcGUiOlsicmVhZC1sb2NhdGlvbnMiLCJ3cml0ZS1sb2NhdGlvbnMiLCJyZWFkLWJvb2tpbmciLCJ3cml0ZS1ib29raW5nIiwicmVhZC1hbmFseXRpY3MiXSwidG9rZW5UeXBlIjoiYnVzaW5lc3MiLCJ1c2VySWQiOjJ9.eq9b_MGkjE2swf9GwNLH2EJ1RUWffxTXtY5_rxzVMXc"
        
    def delete_all_vectors(self):
        """Delete all vectors from Pinecone index"""
        try:
            index = self.get_or_create_index()
            logger.info("Deleting all vectors from Pinecone index...")
            
            # Delete all vectors by not specifying any filter
            index.delete(delete_all=True)
            
            logger.info("Successfully deleted all vectors from Pinecone")
            time.sleep(2)  # Wait for deletion to complete
            
        except Exception as e:
            logger.error(f"Error deleting vectors: {e}")
            raise
    
    def fetch_locations(self, json_file_path: str = None) -> List[Dict[str, Any]]:
        """Fetch locations from API or JSON file"""
        if json_file_path:
            try:
                logger.info(f"Loading locations from JSON file: {json_file_path}")
                with open(json_file_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)

                # If it's a single location object, wrap it in a list
                if isinstance(data, dict):
                    data = [data]

                logger.info(f"Successfully loaded {len(data)} locations from JSON file")
                return data

            except Exception as e:
                logger.error(f"Error loading JSON file {json_file_path}: {e}")
                raise
        else:
            try:
                headers = {
                    "Authorization": f"Bearer {self.bearer_token}",
                    "Content-Type": "application/json"
                }

                logger.info(f"Fetching locations from {self.locations_endpoint}")
                response = requests.get(self.locations_endpoint, headers=headers, timeout=30)
                response.raise_for_status()

                data = response.json()
                logger.info(f"Successfully fetched {len(data)} locations")
                return data

            except requests.exceptions.RequestException as e:
                logger.error(f"Error fetching locations: {e}")
                raise
    
    def create_location_embedding_text(self, location: Dict[str, Any]) -> str:
        """Create comprehensive text for embedding based on location data"""
        text_parts = []
        
        # Basic location information
        text_parts.append(f"Location: {location.get('name', '')}")
        text_parts.append(f"Type: {location.get('type', '')}")
        text_parts.append(f"Region: {location.get('region', '')}")
        
        # Address information
        if location.get('streetAddress'):
            text_parts.append(f"Address: {location['streetAddress']}")
        
        # Description
        if location.get('description'):
            text_parts.append(f"Description: {location['description']}")
        
        # Short description
        if location.get('shortDescription'):
            text_parts.append(f"Summary: {location['shortDescription']}")
        
        # Attraction category
        attraction = location.get('attraction', {})
        if attraction and attraction.get('name'):
            text_parts.append(f"Category: {attraction['name']}")
        
        # Offerings information
        offerings = location.get('offerings', [])
        if offerings:
            offering_descriptions = []
            for offering in offerings:
                offering_text = f"{offering.get('name', '')}"
                if offering.get('description'):
                    offering_text += f": {offering['description']}"
                if offering.get('category'):
                    offering_text += f" (Category: {offering['category']})"
                offering_descriptions.append(offering_text)
            
            if offering_descriptions:
                text_parts.append(f"Offerings: {' | '.join(offering_descriptions)}")
        
        return " | ".join(text_parts)
    
    def create_offering_embedding_text(self, offering: Dict[str, Any], location: Dict[str, Any]) -> str:
        """Create comprehensive text for embedding based on offering and location data"""
        text_parts = []
        
        # Offering information
        text_parts.append(f"Offering: {offering.get('name', '')}")
        if offering.get('category'):
            text_parts.append(f"Category: {offering['category']}")
        if offering.get('description'):
            text_parts.append(f"Description: {offering['description']}")
        if offering.get('price'):
            text_parts.append(f"Price: ${offering['price']}")
        if offering.get('pricingType'):
            text_parts.append(f"Pricing Type: {offering['pricingType']}")
        if offering.get('duration'):
            text_parts.append(f"Duration Minutes: {offering['duration']}")
            
        # Location context
        text_parts.append(f"Location: {location.get('name', '')}")
        text_parts.append(f"Region: {location.get('region', '')}")
        if location.get('type'):
            text_parts.append(f"Location Type: {location['type']}")
        if location.get('streetAddress'):
            text_parts.append(f"Address: {location['streetAddress']}")

        location_description_parts = []
        if location.get('shortDescription'):
            location_description_parts.append(location['shortDescription'])
        if location.get('description'):
            location_description_parts.append(location['description'])

        if location_description_parts:
            text_parts.append(f"Location Summary: {' '.join(location_description_parts)}")
            
        return " | ".join(text_parts)
    
    def create_embedding(self, text: str) -> List[float]:
        """Create embedding using Azure OpenAI's text-embedding-3-small model"""
        try:
            response = self.azure_openai_client.embeddings.create(
                input=[text],
                model=self.azure_openai_deployment
            )
            return response.data[0].embedding
        except Exception as e:
            logger.error(f"Error creating embedding: {e}")
            raise
    
    def prepare_location_metadata(self, location: Dict[str, Any]) -> Dict[str, Any]:
        """Prepare metadata for Pinecone"""
        
        location_id = location.get('id')
        if not location_id:
            raise ValueError("Location record missing 'id' field; cannot prepare metadata")

        # Basic location metadata
        metadata = {
            'record_type': 'location',
            'id': location_id,
            'location_id': location_id,
            'locationId': location_id,
            'name': location.get('name', ''),
            'type': location.get('type', ''),
            'description': location.get('description', ''),
            'short_description': location.get('shortDescription', ''),
            'region': location.get('region', ''),
            'street_address': location.get('streetAddress', ''),
            'postcode': location.get('postcode', ''),
            'has_bespoke': location.get('hasBespoke', False)
        }
        
        # Attraction information
        attraction = location.get('attraction', {})
        if attraction:
            metadata['attraction_name'] = attraction.get('name', '')
            metadata['attraction_id'] = attraction.get('id')
        
        # Offerings summary
        offerings = location.get('offerings', [])
        if offerings:
            metadata['offering_count'] = len(offerings)
            metadata['offering_names'] = [offering.get('name', '') for offering in offerings if offering.get('name')]
            
            # Calculate price range
            prices = [offering.get('price') for offering in offerings if offering.get('price') is not None]
            if prices:
                metadata['min_price'] = min(prices)
                metadata['max_price'] = max(prices)
                metadata['avg_price'] = sum(prices) / len(prices)
            
            # Get categories from offerings
            categories = [offering.get('category') for offering in offerings if offering.get('category')]
            if categories:
                metadata['offering_categories'] = list(set(categories))
        
        # Remove None values
        metadata = {k: v for k, v in metadata.items() if v is not None and v != ''}
        
        return metadata

    def prepare_offering_metadata(self, offering: Dict[str, Any], location: Dict[str, Any]) -> Dict[str, Any]:
        """Prepare metadata for Pinecone for an offering"""
        location_description_parts = []
        if location.get('description'):
            location_description_parts.append(location['description'])
        if location.get('shortDescription'):
            location_description_parts.append(location['shortDescription'])
        location_description = " ".join(location_description_parts).strip()
        
        metadata = {
            'record_type': 'offering',
            'id': offering.get('id'),
            'offering_id': offering.get('id'),
            'name': offering.get('name', ''),
            'offeringName': offering.get('name', ''),
            'description': offering.get('description', ''),
            'offering_description': offering.get('description', ''),
            'category': offering.get('category', ''),
            'price': offering.get('price'),
            'duration': offering.get('duration'),
            'pricing_type': offering.get('pricingType', ''),
            'pricingType': offering.get('pricingType', ''),
            
            # Link to location
            'location_id': location.get('id'),
            'locationId': location.get('id'),
            'locationid': location.get('id'),
            'location_name': location.get('name', ''),
            'location_description': location_description,
            'location_region': location.get('region', ''),
            'location_type': location.get('type', ''),
            'location_photo': location.get('locationPhoto', [{}])[0].get('photoUrl', '') if location.get('locationPhoto') else ''
        }
        
        # Remove None values
        metadata = {k: v for k, v in metadata.items() if v is not None and v != ''}
        
        return metadata
    
    def get_or_create_index(self):
        """Get existing Pinecone index or create a new one"""
        try:
            existing_indexes = [index.name for index in self.pinecone_client.list_indexes()]
            
            if self.pinecone_index_name in existing_indexes:
                logger.info(f"Using existing index: {self.pinecone_index_name}")
                return self.pinecone_client.Index(self.pinecone_index_name)
            else:
                logger.info(f"Creating new index: {self.pinecone_index_name}")
                self.pinecone_client.create_index(
                    name=self.pinecone_index_name,
                    dimension=1536,  # text-embedding-3-small dimension
                    metric='cosine',
                    spec=ServerlessSpec(
                        cloud='aws',
                        region=self.pinecone_environment
                    )
                )
                
                # Wait for index to be ready
                while True:
                    desc = self.pinecone_client.describe_index(self.pinecone_index_name)
                    if desc.status['ready']:
                        break
                    logger.info("Waiting for index to be ready...")
                    time.sleep(2)
                
                return self.pinecone_client.Index(self.pinecone_index_name)
                
        except Exception as e:
            logger.error(f"Error with Pinecone index: {e}")
            raise
    
    def upsert_to_pinecone(self, vectors_data: List[Dict[str, Any]]):
        """Upsert vectors to Pinecone in batches"""
        try:
            index = self.get_or_create_index()
            
            batch_size = 100
            for i in range(0, len(vectors_data), batch_size):
                batch = vectors_data[i:i + batch_size]
                index.upsert(vectors=batch)
                logger.info(f"Upserted batch {i//batch_size + 1}/{(len(vectors_data)-1)//batch_size + 1}")
                time.sleep(0.1)  # Small delay to avoid rate limiting
                
            logger.info(f"Successfully upserted {len(vectors_data)} vectors to Pinecone")
            
        except Exception as e:
            logger.error(f"Error upserting to Pinecone: {e}")
            raise
    
    def process_locations(self, json_file_path: str = None, skip_delete: bool = False):
        """Main processing function"""
        try:
            # Delete all existing vectors first
            self.delete_all_vectors()
            
            # Delete all existing vectors first (unless skipped)
            # if not skip_delete:
            #     self.delete_all_vectors()

            # Fetch locations
            locations = self.fetch_locations(json_file_path)
            
            if not locations:
                logger.warning("No locations found")
                return
            
            vectors_data = []
            
            for i, location in enumerate(locations, 1):
                location_id = location.get('id')
                if not location_id:
                    logger.error("Skipping location without id: %s", location)
                    continue
                location_name = location.get('name', 'Unknown')
                logger.info(f"Processing location {i}/{len(locations)}: {location_name} (ID: {location_id})")

                offerings = location.get('offerings', [])
                if not offerings:
                    logger.warning(f"No offerings found for location {location_name} (ID: {location_id}), skipping")
                    continue

                for offering in offerings:
                    try:
                        offering_id = offering.get('id')
                        offering_name = offering.get('name', 'Unknown')
                        
                        logger.info(f"Processing offering: {offering_name} (ID: {offering_id}) for location {location_name}")
                        
                        # Create embedding text
                        embedding_text = self.create_offering_embedding_text(offering, location)
                        
                        # Create embedding
                        embedding = self.create_embedding(embedding_text)
                        
                        # Prepare metadata
                        metadata = self.prepare_offering_metadata(offering, location)
                        location_metadata = self.prepare_location_metadata(location)

                        # Pinecone only supports scalars or list[str] in metadata, so
                        # flatten the location metadata with a prefix for clarity.
                        for key, value in location_metadata.items():
                            prefixed_key = f"location_{key}"
                            if isinstance(value, list):
                                value = [str(item) for item in value]
                            elif isinstance(value, (dict, set, tuple)):
                                value = str(value)
                            metadata[prefixed_key] = value
                        
                        # Create vector data for Pinecone
                        vector_data = {
                            'id': f"offering_{offering_id}",
                            'values': embedding,
                            'metadata': metadata
                        }
                        
                        vectors_data.append(vector_data)
                        
                    except Exception as e:
                        logger.error(f"Error processing offering {offering.get('id', 'unknown')}: {e}")
                        continue
            
            if vectors_data:
                logger.info(f"Upserting {len(vectors_data)} vectors to Pinecone...")
                self.upsert_to_pinecone(vectors_data)
                logger.info("Processing completed successfully!")
            else:
                logger.warning("No vectors to upsert")
                
        except Exception as e:
            logger.error(f"Error in main processing: {e}")
            raise

def main():
    """Main entry point"""
    import sys

    try:
        logger.info("Starting Location Embedder")

        # Parse command line arguments
        json_file = None
        skip_delete = False

        if len(sys.argv) > 1:
            for arg in sys.argv[1:]:
                if arg.endswith('.json'):
                    json_file = arg
                elif arg == '--skip-delete':
                    skip_delete = True

        if json_file:
            # Default to skip_delete when processing JSON files (unless explicitly overridden with --delete-all)
            if '--delete-all' not in sys.argv:
                skip_delete = True
            logger.info(f"Processing JSON file: {json_file} (skip_delete: {skip_delete})")
        else:
            logger.info("Processing from API")

        embedder = LocationEmbedder()
        embedder.process_locations(json_file_path=json_file, skip_delete=skip_delete)
        logger.info("Script completed successfully")

    except Exception as e:
        logger.error(f"Script failed: {e}")
        return 1

    return 0

if __name__ == "__main__":
    exit(main())