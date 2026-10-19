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
    
    excluded_fragments = (
        "audio",
        "realtime",
        "tts",
        "transcribe",
        "image",
        "dall-e",
        "whisper",
        "embedding",
        "moderation",
    )

    models = client.models.list()
    
    # Keep models with unknown or supported chat capability. Exclude only
    # known non-chat model families and models explicitly marked as
    # ``supports_chat=False`` by a provider capability response.
    chat_models = [
        model
        for model in models.data
        if not any(fragment in model.id.lower() for fragment in excluded_fragments)
        and getattr(model, "supports_chat", None) is not False
    ]

    
    
    print(f"Found {len(chat_models)} chat models:\n")
    for model in chat_models:
        print(f"Model ID: {model.id}")
        print()

if __name__ == "__main__":
    asyncio.run(list_available_models())
