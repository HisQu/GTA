import asyncio

from dotenv import load_dotenv
from openai import OpenAI

from gta.model_definitions import get_kisski_api_key, get_kisski_base_url


async def list_available_models() -> None:
    """List all available models from the KISSKI OpenAI-compatible API."""
    load_dotenv()
    api_key = get_kisski_api_key()
    if not api_key:
        print("ERROR: KISSKI_API_KEY not set")
        return

    base_url = get_kisski_base_url()
    client = OpenAI(api_key=api_key, base_url=base_url)
    
    print("Available KISSKI Models:")
    print(f"Base URL: {base_url}")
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
    
    # The models endpoint provides no reliable chat capability metadata. Keep
    # text/reasoning models regardless of their name and exclude only clearly
    # non-chat model families.
    chat_models = [
        model
        for model in models.data
        if not any(fragment in model.id.lower() for fragment in excluded_fragments)
        and getattr(model, "supports_chat", None) is not False
    ]  



    try:
        models = client.models.list()
        for model in sorted(models.data, key=lambda item: item.id):
            print(f"Model ID: {model.id}")
    except Exception as exc:
        print(f"Failed to fetch models: {exc}")


if __name__ == "__main__":
    asyncio.run(list_available_models())
