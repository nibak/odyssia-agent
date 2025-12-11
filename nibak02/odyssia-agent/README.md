# Odyssia Agent (Python)

This project implements the wine tour agent using **Google Agent Development Kit (ADK) for Python**.
It is configured to use **OpenAI (via LiteLLM)** as the model provider.

## Prerequisites

- Python 3.10+
- OpenAI API Key

## Setup

1.  **Environment Setup**:
    Create a virtual environment:
    ```bash
    python3 -m venv .venv
    source .venv/bin/activate
    ```

2.  **Install dependencies**:
    ```bash
    pip install -r requirements.txt
    ```

3.  **Configure Environment**:
    Create `.env` file from `.env.example` in the root:
    ```bash
    cp .env.example .env
    ```
    Edit `.env`:
    ```
    AZURE_API_KEY=your_azure_api_key
    AZURE_API_BASE=your_azure_api_base_url
    AZURE_API_VERSION=2024-02-15-preview
    AZURE_DEPLOYMENT_NAME=gpt-4o
    ```

## Running the Agent

### CLI Mode (Interactive)
To interact with the agent via the command line:

```bash
adk run odyssia_agent
```

### Web UI Mode
To launch the Google ADK Web UI:

```bash
adk web odyssia_agent
```
Then open your browser to [http://127.0.0.1:8000](http://127.0.0.1:8000).

## Structure

- `odyssia_agent/agent.py`: Agent logic using `google-adk`. It initializes `root_agent` using `LiteLlm` and `LlmAgent`.
- `odyssia_agent/types.py`: Pydantic models for response structure.
