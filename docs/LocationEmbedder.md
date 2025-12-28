# Location Embedder Guide

## Overview

The `LocationEmbedder` class defined in [location_embeddor.py](location_embeddor.py) ingests Journeymate location data, transforms each offering into an Azure OpenAI text embedding, and persists the vectors plus descriptive metadata inside a Pinecone index. The script can read directly from the Journeymate `/locations` endpoint or from a local JSON export, making it useful for both batch backfills and offline experiments.

```
Journeymate Locations (API or JSON)
          │
          ▼
 create_offering_embedding_text()
          │  (context-rich text payload)
          ▼
 Azure OpenAI text-embedding-3-small
          │  (1536-d float vector)
          ▼
 prepare_offering_metadata()
          │  (structured metadata)
          ▼
Pinecone location-offerings index
```

## Prerequisites

- `.env` file or exported variables for:
  - `AZURE_API_KEY`, `AZURE_OPENAI_ENDPOINT`, `AZURE_OPENAI_DEPLOYMENT`, `AZURE_OPENAI_API_VERSION`
  - `PINECONE_API_KEY`, `PINECONE_ENVIRONMENT`, `PINECONE_INDEX_NAME`
- A valid bearer token for Journeymate's Locations API (currently hard-coded in [location_embeddor.py](location_embeddor.py); replace with a secure secret store in production).
- Python dependencies listed in `requirements.txt` (notably `openai`, `pinecone-client`, `python-dotenv`, `requests`).

## Lifecycle

1. **Bootstrap** – Environment variables are read via `load_dotenv('.env')`; API clients for Azure OpenAI and Pinecone are created in `LocationEmbedder.__init__()`.
2. **Ingest locations** – `fetch_locations()` either loads a JSON file or calls `https://api.getjourneymate.com/locations` with the configured bearer token.
3. **Enrich offerings** – For each offering within every location, `create_offering_embedding_text()` builds a context-rich string that mixes offering details (name, category, description, price) with location metadata (region, summary).
4. **Generate embeddings** – `create_embedding()` sends the string to Azure OpenAI's `text-embedding-3-small` deployment and returns the resulting 1,536-dimensional vector.
5. **Compile metadata** – `prepare_offering_metadata()` normalizes useful structured attributes (IDs, categories, prices, region, linked photo) to accompany each vector.
6. **Persist in Pinecone** – `get_or_create_index()` ensures the `location-offerings` index exists (using `ServerlessSpec` for AWS `us-east-1` by default). `upsert_to_pinecone()` batches vectors (100 at a time) and stores them with cosine similarity metric.
7. **Command-line entrypoint** – `process_locations()` orchestrates the entire pipeline, while `main()` wires command-line flags and kicks everything off.

## Key Components

- **Deletion utility** – `delete_all_vectors()` wipes the target index. The call is commented out in `process_locations()` to prevent accidental data loss; re-enable cautiously when a full reindex is required.
- **Location metadata attachment** – Each offering vector now carries the flattened output of `prepare_location_metadata()` (prefixed fields like `location_region`, `location_offering_categories`, etc.), keeping Pinecone metadata compliant while still enabling rich location-aware filtering without separate location vectors.
- **Metadata hygiene** – Helper methods drop `None`/empty values before upserts, keeping Pinecone metadata lean and search-friendly.
- **Resilience** – Logging around every critical step plus granular `try/except` blocks ensure one malformed offering does not halt the entire batch.

## Running the Script

```bash
# Default: fetch from the API
python3 location_embeddor.py

# Process a local JSON export and skip deleting existing vectors
python3 location_embeddor.py data/locations_snapshot.json --skip-delete

# Force a full reindex (only after uncommenting delete calls)
python3 location_embeddor.py --delete-all
```

### Flags

- `JSON_FILE` (positional): any argument ending in `.json` is interpreted as a local dataset path.
- `--skip-delete`: prevents the optional pre-run cleanup (default when reading JSON unless `--delete-all` is passed).
- `--delete-all`: opt into clearing the entire index before reingesting.

## Operational Notes

- **Rate limits** – `upsert_to_pinecone()` includes a short sleep between batches; tune `batch_size` or the delay if you see throttling by Pinecone or Azure OpenAI.
- **Data freshness** – Schedule periodic runs (e.g., cron or CI) to keep Pinecone synchronized with Journeymate's latest offerings.
- **Security** – Move the hard-coded bearer token into a secret manager and rotate all API keys regularly.
- **Observability** – Logging already includes location/offering IDs, making it straightforward to trace failures when combined with your orchestration platform's log viewer.
