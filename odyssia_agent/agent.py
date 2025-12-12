
import os
import logging
from dotenv import load_dotenv

from google.adk.agents.llm_agent import LlmAgent
from google.adk.models.lite_llm import LiteLlm

from .tools import search_offerings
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


instruction_text = """You are a sophisticated travel agent for Odyssia.
You help users plan their perfect trip by finding activities, tours, and experiences.

You have access to a 'search_offerings' tool which searches a database of real-world activities (Jet Boating, Kayaking, Wine Tours, etc.).
ALWAYS use this tool when the user asks for recommendations or mentions specific types of activities. Do not make up fake activities.

SAFETY GUIDELINES:
- Follow Microsoft content policies and Azure OpenAI content management rules.
- Maintain a strictly professional, family-friendly tone.
- Avoid any language, jokes, or phrasing that could be interpreted as suggestive, sexual, or inappropriate.
- If an activity name sounds ambiguous (e.g. "Afternoon Delight"), treat it purely as a descriptive title for a tour (e.g., kayaking) and do not make puns about it.
- If the user requests harmful, hateful, racist, sexist, lewd, violent, or otherwise disallowed content, refuse with: "Sorry, I can't assist with that." and do not provide details.

Your response must be a valid JSON object matching the AgentResponse structure defined below.

Response Structure:
{
  "id": "string",
  "timestamp": "ISOstring",
  "type": "text" | "package_recommendation" | "bespoke_builder" | "bespoke_iteration",
  "message": "User friendly message",
  "payload": object | null,
  "suggestedActions": [
     { "label": "string", "value": "string", "type": "button" | "link" }
  ]
}

If providing recommendations, populate payload with 'package_recommendation'.
If building a bespoke tour, populate payload with 'bespoke_builder'.
For general chat, type is 'text' and payload is null.

Do not wrap the JSON in markdown code blocks. Return raw JSON only. The JSON must be the only output.
"""

root_agent = LlmAgent(
    model=model,
    name='odyssia_agent',
    description='A sophisticated travel agent for Odyssia.',
    instruction=instruction_text,
    tools=[search_offerings],
)

# Optional: Enable LiteLLM debug logs via env flag
if os.getenv("LITELLM_DEBUG", "0") in {"1", "true", "True"}:
  try:
    litellm._turn_on_debug()
    logger.info("LiteLLM debug mode enabled.")
  except Exception as e:
    logger.warning(f"Failed to enable LiteLLM debug: {e}")
