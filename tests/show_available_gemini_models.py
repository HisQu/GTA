import os
import asyncio
from dotenv import load_dotenv
from google import genai

async def list_available_models():
    """List all available models from Google Gemini API using the new v1 SDK."""
    
    # 1. Load Environment Variables
    # Helper to find .env if run from root or tests folder
    current_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(current_dir) if os.path.basename(current_dir) == "tests" else current_dir
    
    env_path = os.path.join(project_root, ".env")
    if os.path.exists(env_path):
        load_dotenv(dotenv_path=env_path)
    else:
        # Fallback to standard load if path logic fails
        load_dotenv()

    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        print("ERROR: GOOGLE_API_KEY not set. Please check your .env file.")
        return
    
    # 2. Initialize Client
    client = genai.Client(api_key=api_key)
    
    print("Available Gemini Models:")
    print("-" * 60)
    
    try:
        # 3. List Models
        # The new SDK returns an iterable of model objects
        for model in client.models.list():
            # Filter for generative models (those that can 'generateContent')
            # Note: SDK v1 uses 'supported_generation_methods' or 'supported_actions' depending on exact version
            methods = getattr(model, 'supported_generation_methods', []) or getattr(model, 'supported_actions', [])
            
            if 'generateContent' in methods:
                print(f"Model: {model.name}")
                print(f"  Display Name: {model.display_name}")
                print(f"  Supported methods: {methods}")
                print(f"  Input Token Limit: {getattr(model, 'input_token_limit', 'N/A')}")
                print(f"  Output Token Limit: {getattr(model, 'output_token_limit', 'N/A')}")
                print("-" * 20)

    except Exception as e:
        print(f"Failed to fetch models: {e}")

if __name__ == "__main__":
    asyncio.run(list_available_models())