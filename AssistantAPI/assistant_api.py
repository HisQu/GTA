import asyncio
from openai import AsyncOpenAI, RateLimitError
import backoff
import os
import json
import dotenv
import logging
from datetime import datetime

from openai.types.beta.threads import FileCitationAnnotation

logger = logging.getLogger(__name__)
logging.basicConfig(filename=datetime.now().strftime("logs/assistant_api_%H_%M_%S_%d_%m_%Y.log"), encoding='utf-8',
                    level=logging.DEBUG)

def show_json(data):
    """
    Prints JSON data in a human-readable format.
    """
    print(json.loads(data.model_dump_json()))

class AssistantAPIClient:
    def __init__(self, assistant_id):
        logger.info("Initializing APIClient")
        env_path = os.path.join(os.path.dirname(__file__), '.env')
        if not dotenv.load_dotenv(env_path):
            logger.warning("Failed to load .env file")

        self.api_key = os.getenv('OPENAI_API_KEY')
        if not self.api_key:
            logger.error("OPENAI_API_KEY not found. Please check your .env file.")
            raise ValueError("OPENAI_API_KEY is missing or not loaded properly.")

        self.client = AsyncOpenAI(api_key=self.api_key)
        self.thread_id = None
        self.run = None
        self.assistant_id = assistant_id
        logger.debug("Assistant ID (from env or None): %s", self.assistant_id)
        self.texts = {}
        self.assistant = None

    async def initialize(self):
        if self.assistant_id:
            try:
                self.assistant = await self.client.beta.assistants.retrieve(self.assistant_id)
                logger.info("Assistant successfully retrieved.")
            except Exception as e:
                logger.error(f"Failed to retrieve assistant: {e}")
                raise e
        else:
            logger.info("Skipping assistant retrieval; using direct model calls.")

    async def create_assistant(self, name, instructions, model):
        """
        Create an assistant and its first thread.

        Returns
        -------
        (assistant_obj, thread_obj)
            so callers that need the thread can keep using it.
        """
        try:
            assistant = await self.client.beta.assistants.create(
                name=name,
                instructions=instructions,
                model=model,
            )
            logger.debug("Assistant object: %s",
                json.dumps(assistant.model_dump(), ensure_ascii=False, indent=2))
            self.assistant_id = assistant.id
            self.save_assistant_id_to_env(self.assistant_id)
            logger.info(
                "Assistant created and ID saved to .env: %s", self.assistant_id
            )

            # create a dedicated thread right away
            thread = await self.create_thread()
            self.thread_id = thread.id

            return assistant, thread  
        except Exception as e: 
            logger.error("Error creating assistant: %s", e)
            raise

    def get_thread_id(self):
        """
        Convenience accessor so external code can fetch the current
        thread ID without touching internals.
        """
        return self.thread_id
        
    def save_assistant_id_to_env(self, assistant_id):
        """
        Saves the assistant_id to the .env file.

        Args:
            assistant_id (str): The ID of the assistant.

        Returns:
            None
        """
        logger.info("Saving assistant_id to .env file.")
        env_path = os.path.join(os.path.dirname(__file__), '.env')
        dotenv_file = dotenv.find_dotenv(env_path)

        if not dotenv_file:
            logger.warning(".env file not found. Creating a new one.")
            with open(env_path, "w") as f:
                f.write(f"ASSISTANT_ID={assistant_id}\n")
        else:
            # Update or append the ASSISTANT_ID variable
            dotenv.set_key(dotenv_file, "ASSISTANT_ID", assistant_id)

    async def create_thread(self):
        """
        Creates a new thread for conversations.

        Returns:
            The created thread object.
        """
        logger.info("Creating thread")
        try:
            thread = await self.client.beta.threads.create()
            self.thread_id = thread.id
            logger.info(thread)
            return thread
        except Exception as e:
            logger.error(f"Error creating thread: {e}")


    @backoff.on_exception(backoff.expo, RateLimitError)
    async def create_run(self, thread_id, model="gpt-4o"):
        """
        Creates a run for a conversation in the given thread.

        Args:
            thread_id (str): The ID of the thread.
            model (str): The model to use for the run.

        Returns:
            The created run object.
        """
        try:
            run = await self.client.beta.threads.runs.create(
                thread_id=thread_id,
                assistant_id=self.assistant_id,
                model=model
            )
            logger.info(run)
            self.run = run
            return run
        except Exception as e:
            logger.error(f"Error creating run: {e}")

    def get_run_status(self):
        """
        Retrieves the current status of the run.

        Returns:
            str: The status of the run.
        """
        return self.run.status if self.run else None

    @backoff.on_exception(backoff.expo, RateLimitError)
    async def submit_message_to_assistant(self, message):
        """
        Submits a user message to the assistant.

        Args:
            message (str): The message to send.

        Returns:
            The created run object.
        """
        try:
            await self.client.beta.threads.messages.create(
                thread_id=self.thread_id, role="user", content=message
            )
            self.texts[self.thread_id] = self.texts.get(self.thread_id, [])
            self.texts[self.thread_id] = [{"role": "user", "content": message, "timestamp": datetime.now().isoformat()}]

            return await self.create_run(self.thread_id)
        except Exception as e:
            logger.error(f"Error submitting message: {e}")

    @backoff.on_exception(backoff.expo, RateLimitError)
    async def get_response(self):
        """
        Retrieves all responses from the assistant for the current thread.

        Returns:
            A list of messages from the assistant.
        """
        try:
            messages = await self.client.beta.threads.messages.list(thread_id=self.thread_id, order="asc")

            self.texts[self.thread_id] = self.texts.get(self.thread_id, [])
            return messages
        except Exception as e:
            logger.error(f"Error retrieving response: {e}")

    async def wait_on_run(self, run, thread):
        """
        Waits for the given run to complete.

        Polls the run's status at regular intervals until it is no longer
        in the "queued" or "in_progress" states.

        Args:
            run: The run object to monitor.
            thread: The thread object associated with the run.

        Returns:
            The completed run object.
        """
        logger.debug("Initial run object: %s", run)
        while self.get_run_status() in ["queued", "in_progress"]:
            run = await self.client.beta.threads.runs.retrieve(
                thread_id=thread.id,
                run_id=run.id,
            )
            self.run = run 
            await asyncio.sleep(0.5)
        return run

    async def upload_file_to_assistant(self, path_to_file):
        """
        Uploads a file to the assistant.

        This method reads a file from the given path and uploads it
        to OpenAI's API for use with the assistant.

        Args:
            path_to_file (str): The file path of the file to upload.

        Returns:
            The uploaded file object on success.

        Raises:
            FileNotFoundError: If the specified file does not exist.
            Exception: For any other errors during the upload process.
        """
        try:
            with open(path_to_file, "rb") as file:
                return await self.client.files.create(file=file, purpose="assistants")
        except FileNotFoundError:
            logger.error(f"File not found: {path_to_file}")
        except Exception as e:
            logger.error(f"Error uploading file: {e}")

    async def update_assistant_files(self, assistant_id, tools_as_json, new_data):
        """
        Updates an assistant with new tools and data.

        Args:
            assistant_id (str): The ID of the assistant to update.
            tools_as_json (list): A list of tools (in JSON format) to associate with the assistant.
            new_data (object): The new data (e.g., a file) to associate with the assistant.

        Returns:
            None

        Raises:
            Exception: If the update fails for any reason.
        """
        try:
            self.assistant = await self.client.beta.assistants.update(
                assistant_id=assistant_id,
                tools=tools_as_json,
                file_ids=[new_data.id]
            )
        except Exception as e:
            logger.error(f"Error updating assistant: {e}")


    async def update_assistant_prompt(self, assistant_id, updated_system_message):
        """
            Extends the system message of a specified assistant by appending additional instructions.

            Parameters:
                assistant_id (str): The ID of the assistant to update.
                extension (str): The additional instructions to append to the existing system message.

            Returns:
                :param assistant_id:
                :param updated_system_message:
            """
        try:
            self.assistant = await self.client.beta.assistants.update(
                assistant_id=assistant_id,
                instructions=updated_system_message,
            )
            logger.info("Assistant %s system prompt updated.", assistant_id)
        except Exception as e:
            print(f"Error while updating assistant {assistant_id}: {e}")

    def get_messages(self, messages):
        """
        Extracts text content and annotations from a list of messages.

        Args:
            messages (list): A list of message objects to process.

        Returns:
            list: A list of tuples where each tuple contains the text and its annotations.
        """
        texts = []
        for m in messages:
            text = m.content[0].text.value
            annotations = m.content[0].text.annotations
            texts.append((text, annotations))

    def get_latest_message(self, messages):
        """
        Retrieves the content of the latest message in a list of messages.

        Args:
            messages (list): A list of message objects.

        Returns:
            str: The text content of the latest message.
        """
        return messages.data[-1].content[0].text.value

    def get_latest_annotations(self, messages):
        """
        Retrieves the annotations of the latest message in a list of messages.

        Args:
            messages (list): A list of message objects.

        Returns:
            list: The annotations of the latest message.
        """
        return messages.data[-1].content[0].text.annotations

    def add_gpt_answer_data(self, message, annotations):
        """
        Adds the assistant's response data to the conversation history.

        Args:
            message (str): The text content of the assistant's response.
            annotations (list): Annotations associated with the assistant's response.

        Returns:
            None
        """
        self.texts[self.thread_id] = self.texts.get(self.thread_id, [])
        self.texts[self.thread_id].append({"role": "assistant", "content": message, "annotations": annotations, "timestamp": datetime.now().isoformat()})

    def manage_gpt_answer(self, messages):
        """
        Processes and stores the latest response from the assistant.

        This method extracts the latest message and annotations from the provided
        messages, adds them to the conversation history, and returns the data.

        Args:
            messages (list): A list of message objects.

        Returns:
            tuple: A tuple containing the latest message content (str) and annotations (list).
        """
        latest_message = self.get_latest_message(messages)
        latest_annotations = self.get_latest_annotations(messages)
        self.add_gpt_answer_data(latest_message, latest_annotations)
        return latest_message, latest_annotations

    def save_conversation_to_file(self):
        """
        Dumps the in-memory conversation history to a JSON file
        in  conversations/assistant/  (folder tree auto-created).
        """
        out_dir = os.path.join("conversations", "assistant")
        os.makedirs(out_dir, exist_ok=True)
        filename = datetime.now().strftime(
            os.path.join(out_dir, "conversation_%H_%M_%S_%d_%m_%Y.json")
        )
        
        serialisable_texts = {
            key: (value.to_dict() if isinstance(value, FileCitationAnnotation) else value)
            for key, value in self.texts.items()
        }
        with open(filename, "w", encoding="utf-8") as f:
            json.dump(serialisable_texts, f, ensure_ascii=False, indent=2)

        logger.info("Conversation saved to %s", filename)

            
    async def delete_assistant(self):
        """
        Delete the assistant referenced by self.assistant_id.

        Returns:
            bool: True if the deletion request succeeded, False if
            no assistant ID was set.

        Raises:
            Exception: Any error returned by the OpenAI API.
        """
        if not self.assistant_id:
            logger.warning("delete_assistant called but assistant_id is None")
            return False

        try:
            await self.client.beta.assistants.delete(assistant_id=self.assistant_id)
            logger.info("Assistant %s deleted", self.assistant_id)
            self.assistant_id = None
            return True
        except Exception as e:  # noqa: BLE001  (keep broad to mirror other methods)
            logger.error("Error deleting assistant: %s", e)
            raise

########################################################################################################################

async def main():
    """
    The main function demonstrating how to use the AssistantAPIClient.
    """
    try:
        dotenv.load_dotenv(".env")
        client = AssistantAPIClient(assistant_id=os.getenv('ASSISTANT_ID'))
        await client.initialize()
        thread = await client.create_thread()

        user_message = "Was ist eine natürliche Person nach deiner Ontologie Definition?"
        run = await client.submit_message_to_assistant(user_message)
        if run:
            completed_run = await client.wait_on_run(run, thread)
            logger.info(f"Run status: {completed_run.status}")
        logger.info(f"User message submitted: {user_message}")

        response = await client.get_response()
        latest_message, latest_annotations = client.manage_gpt_answer(response)
        logger.info(f"Assistant's response: {response}")

        client.save_conversation_to_file()
        print("Conversation saved.")
    except Exception as e:
        logger.error(f"Error in main function: {e}")


if __name__ == "__main__":
    asyncio.run(main())






