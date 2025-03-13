import asyncio
from openai import AsyncOpenAI, RateLimitError
import backoff
import os
import json
from dotenv import load_dotenv
import logging
from datetime import datetime

logger = logging.getLogger(__name__)
logging.basicConfig(filename=datetime.now().strftime("logs/chat_api_%H_%M_%S_%d_%m_%Y.log"), encoding='utf-8',
                    level=logging.DEBUG)

def show_json(data):
    print(json.loads(data.model_dump_json()))


class ChatAPIClient:
    def __init__(self, prompt="", model="gpt-4o"):
        logger.info("Initializing APIClient")
        env_path = os.path.join(os.path.dirname(__file__), '.env')
        if not load_dotenv(env_path):
            logger.warning("Failed to load .env file")

        self.api_key = os.getenv('OPENAI_API_KEY')
        if not self.api_key:
            logger.error("OPENAI_API_KEY not found. Please check your .env file.")
            raise ValueError("OPENAI_API_KEY is missing or not loaded properly.")

        self.client = AsyncOpenAI(api_key=self.api_key)
        self.model = model
        self.conversation_history = []
        self.prompt = prompt

    @backoff.on_exception(backoff.expo, RateLimitError)
    async def send_message(self, message):
        """
        Sends a message to the model and updates conversation history.
        """
        try:
            self.conversation_history.append({"role": "user", "content": message})

            # Call chat completions endpoint
            response = await self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": self.prompt},
                    {
                        "role": "user",
                        "content": message,
                    },
                ]
            )

            gpt_message = response.choices[0].message.content
            self.conversation_history.append({"role": "chat-gpt", "content": gpt_message})

            return gpt_message
        except Exception as e:
            logger.error(f"Error sending message: {e}")
            raise e

    @backoff.on_exception(backoff.expo, RateLimitError)
    async def send_payload(self, system_prompt, user_message):
        """
        Sends a custom payload with system and user messages.
        """
        try:
            self.conversation_history.append({"role": "system", "content": system_prompt})
            self.conversation_history.append({"role": "user", "content": user_message})

            response = await self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_message},
                ]
            )

            gpt_message = response.choices[0].message.content
            self.conversation_history.append({"role": "chat-gpt", "content": gpt_message})

            return gpt_message
        except Exception as e:
            logger.error(f"Error sending payload: {e}")
            raise e

    def get_conversation_history(self):
        """
        Returns the full conversation history as a list of messages.
        """
        return self.conversation_history

    def save_conversation_to_file(self, filepath=None):
        """
        Saves the conversation history to a JSON file.
        """
        if filepath is None:
            filepath = datetime.now().strftime("conversations/chat/conversation_%H_%M_%S_%d_%m_%Y.json")
        try:
            with open(filepath, "w") as f:
                json.dump(self.conversation_history, f, indent=4)
            logger.info(f"Conversation saved to {filepath}")
        except Exception as e:
            logger.error(f"Error saving conversation to file: {e}")
            raise e

    def pretty_print_conversation(self):
        """
        Prints the conversation history in a readable format.
        """
        for msg in self.conversation_history:
            role = "You" if msg["role"] == "user" else "Assistant"
            print(f"{role}: {msg['content']}")





########################################################################################################################
def print_log_file_to_console(log_dir):
    try:
        # Find the most recent log file in the directory
        log_files = [f for f in os.listdir(log_dir) if f.startswith("api_client") and f.endswith(".log")]
        if not log_files:
            print("No log files found.")
            return

        latest_log_file = max(log_files, key=lambda x: os.path.getmtime(os.path.join(log_dir, x)))
        log_path = os.path.join(log_dir, latest_log_file)

        with open(log_path, 'r', encoding='utf-8') as log_file:
            print(f"\n--- Contents of {latest_log_file} ---\n")
            print(log_file.read())
    except Exception as e:
        print(f"Error reading log file: {e}")


async def main():
    client = ChatAPIClient(model="gpt-4", prompt="The following is a conversation with an AI assistant. The assistant is helpful, creative, clever, and very friendly.")

    response = await client.send_message("Who is the current president of the United States?")
    print("Assistant:", response)

    response = await client.send_message("Tell me a joke about a falcon and a bear.")
    print("Assistant:", response)

    client.pretty_print_conversation()

    client.save_conversation_to_file()

if __name__ == "__main__":
    asyncio.run(main())
