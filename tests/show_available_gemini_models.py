import os
import asyncio
from dotenv import load_dotenv
import google.generativeai as genai

async def list_available_models():
    """List all available models from Google Gemini API."""
    load_dotenv()
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        print("ERROR: GOOGLE_API_KEY not set")
        return
    
    genai.configure(api_key=api_key)
    
    print("Available Gemini Models:")
    print("-" * 60)
    
    # List all models
    models = genai.list_models()
    
    for model in models:
        # Filter for generative models
        if 'generateContent' in model.supported_generation_methods:
            print(f"Model: {model.name}")
            print(f"  Display Name: {model.display_name}")
            print(f"  Supported methods: {model.supported_generation_methods}")
            print()

if __name__ == "__main__":
    asyncio.run(list_available_models())