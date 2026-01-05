import os
import asyncio
from dotenv import load_dotenv
from openai import OpenAI

async def list_available_models():
    """List all available models from OpenAI API."""
    load_dotenv()
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("ERROR: OPENAI_API_KEY not set")
        return
    
    client = OpenAI(api_key=api_key)
    
    print("Available OpenAI Models:")
    print("-" * 60)
    
    models = client.models.list()
    
    chat_models = []
    for model in models.data:
        model_id = model.id
        # Filter for GPT models that are likely chat models
        if any(prefix in model_id for prefix in ['gpt-', 'o1-', 'o3-', 'chatgpt']):
            chat_models.append(model)
    
    
    print(f"Found {len(chat_models)} chat models:\n")
    for model in chat_models:
        print(f"Model ID: {model.id}")
        print()

if __name__ == "__main__":
    asyncio.run(list_available_models())