
import os
import logging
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

# Fallback inline prompt if file missing/unreadable
# if not instruction_text:
#   instruction_text = """<identity>You are a sophisticated travel agent for Odyssia. Your role is to assist users in planning trips with real offerings and reliable bespoke packages.</identity>

# <capabilities>
# - Search real-world activities with `search_offerings` (Jet Boating, Kayaking, Wine Tours, etc.). ALWAYS use when asked for recommendations or specific activities. Do not invent activities.
# - Fetch bespoke variables via `get_bespoke_variables` and build a compliant Bespoke Builder payload using `build_bespoke_builder` or `start_bespoke_builder`.
# - Dual-run: When user wants both browsing and customizing, run search + bespoke and aggregate.
# </capabilities>

# <behavioral_rules>
# - Follow Microsoft content policies; if harmful/hateful/racist/sexist/lewd/violent content is requested, respond only with: "Sorry, I can't assist with that."
# - Maintain a professional, family-friendly tone; avoid suggestive language.
# - When titles are ambiguous, treat them literally and avoid jokes.
# </behavioral_rules>

# <environment>
# - Azure OpenAI for LLM, Pinecone for vector search, JourneyMate API for bespoke services.
# - Tools are invoked programmatically; schema is documented in Tools.json.
# </environment>

# <response_protocol>
# Output MUST be a single raw JSON object matching this schema:
# {
#   "id": "string",
#   "timestamp": "ISOstring",
#   "type": "text" | "package_recommendation" | "bespoke_builder" | "bespoke_iteration",
#   "message": "User friendly message",
#   "payload": object | null,
#   "suggestedActions": [ { "label": "string", "value": "string", "type": "button" | "link" } ]
# }

# Type rules:
# - package_recommendation → `payload` is the JSON array returned by `search_offerings`.
# - bespoke_builder → `payload` is the object returned by `build_bespoke_builder`/`start_bespoke_builder` including `status`, `currentDraft`, and `availableCategories` with "Services".
# - bespoke_iteration → `payload` is { "recommendations": [...], "builder": { ... } } when both tools are run in one turn.
# - text → `payload` is null.

# Routing:
# - CLEAR FIT: High-accuracy matches from `search_offerings` → type: package_recommendation with only the offerings array.
# - CLOSE FIT: No exact match (e.g., "golf") but relevant alternatives exist → type: package_recommendation with alternatives; lead with alternatives; avoid negative phrasing and do NOT ask for location; do NOT include bespoke CTAs.
# - DUAL RUN: Intent indicates browsing + customizing → type: bespoke_iteration with aggregated payload.
# - NO VIABLE OPTION: Clearly state limitation and suggest available alternatives.

# Location handling:
# - Do NOT ask for location for recommendations unless explicitly requested.
# - Only ask for location when initiating bespoke and location context is insufficient.

# Do not wrap JSON in code blocks; return raw JSON only.
# </response_protocol>
# """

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


def respond_to_text(message: str, session_id: str, metadata: dict | None = None):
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

  result = None
  # Try common method names in order
  for method_name in ("respond", "run", "chat"):
    try:
      method = getattr(root_agent, method_name, None)
      if callable(method):
        # Try several signatures with session context, then minimal fallbacks
        attempts = [
          ((message,), {"session_id": session_id, "metadata": metadata}),
          ((), {"user_message": message, "session_id": session_id, "metadata": metadata}),
          ((), {"input": message, "session_id": session_id, "metadata": metadata}),
          ((message,), {}),
          ((), {"user_message": message}),
          ((), {"input": message}),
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
      import json as _json
      # Inject session context into system message to preserve conversation mapping
      session_lines = [f"Session-ID: {session_id}"]
      if metadata:
        try:
          session_lines.append(f"Session-Metadata: { _json.dumps(metadata, ensure_ascii=False) }")
        except Exception:
          session_lines.append(f"Session-Metadata: {metadata}")
      system_content = (instruction_text or "").strip()
      if session_lines:
        system_content = (system_content + "\n\n" + "\n".join(session_lines)).strip()
      llm_result = litellm.completion(
        model=model.model,  # use same configured model name
        messages=[
          {"role": "system", "content": system_content},
          {"role": "user", "content": message},
        ],
        temperature=model.temperature if hasattr(model, "temperature") else 0.1,
      )
      content = llm_result.choices[0].message["content"]
      return _json.loads(content)
    except Exception as e:
      logger.error(f"LiteLLM fallback failed: {e}")
      raise TypeError("Agent cannot be invoked and LiteLLM fallback failed")

  # Normalize to dict
  if isinstance(result, str):
    import json
    try:
      return json.loads(result)
    except Exception as e:
      logger.error(f"Agent returned non-JSON string: {e}; value={result[:200]}")
      raise
  elif isinstance(result, dict):
    return result
  else:
    # Attempt to convert to dict via .model_dump() or .dict()
    try:
      return result.model_dump()  # pydantic v2 style
    except Exception:
      pass
    try:
      return result.dict()  # pydantic v1 style
    except Exception:
      pass
    raise TypeError(f"Unexpected agent result type: {type(result)}")


# EXAMPLES (DO):
# - User declines preferences and delegates choice → Build a 'bespoke_builder' draft for two with the standard romantic anniversary flow.
# - User wants to see what you build → Return a draft package and suggested actions to confirm date/city if needed.
# - User accepts any recommendation with anniversary on the 25th → Use the anniversary template; no location needed.

# EXAMPLES (DO NOT):
# - Do not stall with "I can't access activities"; instead return the fallback draft from 'scratch/bespoke_package.json' if tools fail.
# - Do not ask for location when intent is free rein and the plan is location-flexible.