
import os
import requests
from dotenv import load_dotenv
import litellm

# Load env from root
load_dotenv()

api_key = os.getenv("AZURE_API_KEY")
api_base = os.getenv("AZURE_API_BASE")
api_version = os.getenv("AZURE_API_VERSION")
deployment_name = os.getenv("AZURE_DEPLOYMENT_NAME", "gpt-4o")

print(f"DEBUG: Testing Azure Connection")
print(f"DEBUG: API Base: {api_base}")
print(f"DEBUG: API Version: {api_version}")
print(f"DEBUG: Deployment Name: {deployment_name}")
print(f"DEBUG: API Key: {api_key[:5]}...{api_key[-5:] if api_key else 'None'}")

if not api_key or not api_base:
    print("ERROR: Missing AZURE_API_KEY or AZURE_API_BASE")
    exit(1)

# Try to list deployments
print("\n--- Attempting to LIST deployments ---")
try:
    # Remove trailing slash if present
    base = api_base.rstrip("/")
    # Try the deployments endpoint
    list_url = f"{base}/openai/deployments?api-version=2023-05-15"
    headers = {"api-key": api_key}
    resp = requests.get(list_url, headers=headers)
    
    if resp.status_code == 200:
        data = resp.json()
        print("SUCCESS: Found deployments:")
        for item in data.get('data', []):
            print(f" - ID: {item.get('id')} | Model: {item.get('model')}")
    else:
        print(f"Could not list deployments. Status: {resp.status_code}")
        print(f"Body: {resp.text}")
except Exception as e:
    print(f"Error listing deployments: {e}")


common_deployments = ["gpt-4o", "gpt-4", "gpt-35-turbo", "gpt-4-turbo", "gpt-4-0125-preview", "gpt-4-vision-preview"]
common_deployments = ["gpt-4o", "gpt-4", "gpt-35-turbo", "gpt-4-turbo", "gpt-4-0125-preview", "gpt-4-vision-preview"]
forced_name = os.getenv("AZURE_DEPLOYMENT_NAME")

candidate_deployments = []
if forced_name:
    candidate_deployments.append(forced_name)
for d in common_deployments:
    if d not in candidate_deployments:
        candidate_deployments.append(d)

print(f"DEBUG: Will test deployments: {candidate_deployments}")

for name in candidate_deployments:
    print(f"\n--- Testing Deployment: {name} ---")
    try:
        response = litellm.completion(
            model=f"azure/{name}",
            messages=[{"role": "user", "content": "Hello"}],
            api_key=api_key,
            api_base=api_base,
            api_version=api_version,
        )
        print(f"SUCCESS: Deployment '{name}' works!")
        print("Response:", response.choices[0].message.content)
        break
    except Exception as e:
        print(f"FAILED '{name}': {e}")

