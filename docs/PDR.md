# Odyssia Agent PDR

## Mission

- Deliver a travel-planning copilot that auto-curates offerings or drafts bespoke itineraries using LLM reasoning, vector search, and JourneyMate capabilities, driven entirely by the Python code in [odyssia_agent](../odyssia_agent) and FastAPI gateway in [server.py](../server.py).
- Primary users: downstream client app calling `/agent/respond`, internal admins updating prompts via `/admin/prompt`, and persistence layer retaining chat history.

## Inputs & Contracts

- Request payload includes `message`, `session_id` (UUID), `user_id`, and optional metadata map handled by [server.py](../server.py).
- History fetched via `get_session_history` with Postgres-first then in-memory fallback in [odyssia_agent/persistence.py](../odyssia_agent/persistence.py).
- Tool metadata (`search_results`, `builder_payload`) injected before the LLM call in [odyssia_agent/agent.py](../odyssia_agent/agent.py).

## Core Flows

- Session intake validates IDs, sets optional JourneyMate bearer, persists inbound message, and snapshots history ([server.py](../server.py)).
- `respond_to_text` formats sliding-window history, decides on auto search/builder, annotates the prompt with tool outputs, and calls the ADK `root_agent` with LiteLLM fallback ([odyssia_agent/agent.py](../odyssia_agent/agent.py)).
- Tooling:
  - `search_offerings` → Azure OpenAI embeddings + Pinecone query, returning top offerings as JSON ([odyssia_agent/tools.py](../odyssia_agent/tools.py)).
  - `get_bespoke_variables`, `build_bespoke_builder`, `start_bespoke_builder` → JourneyMate API ingestion plus bespoke draft assembly ([odyssia_agent/tools.py](../odyssia_agent/tools.py)).
- `_enforce_response_contract` guarantees payloads for package recommendations, normalizes bespoke drafts, and injects default suggested actions ([odyssia_agent/agent.py](../odyssia_agent/agent.py)).
- `record_message` mirrors each turn to Postgres JSONB else trims in-memory history ([odyssia_agent/persistence.py](../odyssia_agent/persistence.py)).

## Data & Schemas

- Pydantic models (`AgentResponse`, `BespokeBuilderPayload`, etc.) define API expectations ([odyssia_agent/types.py](../odyssia_agent/types.py)).
- `_normalize_bespoke_block` reconciles field aliases into canonical location, pricing, preference, and special-request structures ([odyssia_agent/agent.py](../odyssia_agent/agent.py)).

## External Dependencies

- Azure OpenAI / LiteLLM for completions and embeddings.
- Pinecone index `location-offerings`.
- JourneyMate REST for bespoke variables.
- Optional Postgres schema `agent.*` for sessions and messages.
- FastAPI + Pydantic for transport.

## Operational Considerations

- `.env` auto-loaded in agent and server modules; missing keys logged but non-fatal.
- Metadata flags (`skip_auto_search`, `force_auto_builder`, etc.) steer auto-tool behavior ([odyssia_agent/agent.py](../odyssia_agent/agent.py)).
- Prompt admin endpoints rely on `PROMPT_ADMIN_TOKEN`; absent token logs warnings but still allows updates ([server.py](../server.py)).
- LiteLLM fallback keeps service responsive if ADK agent signature changes; bespoke builder fallback re-runs tool when payload missing.

## Risks & Open Questions

- Missing env vars disable tool stacks silently aside from logs; consider health checks.
- Location heuristics may misclassify intent, causing unnecessary builder runs or skipped recommendations.
- `/agent/respond` lacks explicit rate limiting/auth—assume upstream enforcement.
- JourneyMate bearer precedence means env key ignored when header token present; ensure header source is trusted.

## Next Steps

- Document metadata contract so integrators can steer auto search/builder precisely.
- Add integration tests covering search/builder fallbacks and DB vs in-memory persistence.
- Emit telemetry around tool failures to surface Pinecone/JourneyMate outages quickly.
