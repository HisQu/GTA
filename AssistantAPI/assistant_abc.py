# assistant_abc.py
from abc import ABC, abstractmethod
from typing import Any, Optional, Tuple, List

# Define common type aliases
AssistantObject = Any
RunObject = Any
ThreadObject = Any
MessageObject = Any


class AssistantImplementation(ABC):
    """
    Abstract Base Class for a unified assistant implementation interface.

    This class defines the contract that any assistant implementation (e.g., for
    OpenAI, Gemini, etc.) must follow to be compatible with the AssistantAPIClient.
    """

    @property
    @abstractmethod
    def assistant_id(self) -> Optional[str]:
        """The unique identifier for the assistant."""
        ...

    @assistant_id.setter
    @abstractmethod
    def assistant_id(self, value: Optional[str]) -> None:
        ...

    @property
    @abstractmethod
    def thread_id(self) -> Optional[str]:
        """The unique identifier for the current conversation thread."""
        ...

    @thread_id.setter
    @abstractmethod
    def thread_id(self, value: Optional[str]) -> None:
        ...

    @abstractmethod
    async def initialize(self) -> None:
        """
        Initializes the implementation, for instance, by loading an
        existing assistant's configuration from a server.
        """
        pass

    @abstractmethod
    async def create_assistant(
        self, name: str, instructions: str, model: str
    ) -> tuple[AssistantObject, ThreadObject]:
        """
        Creates a new assistant and its initial thread.

        Returns:
            A tuple containing the assistant object (or its config) and the new thread object (or its ID).
        """
        pass

    @abstractmethod
    async def delete_assistant(self) -> bool:
        """
        Deletes the assistant from the backend or clears local config.

        Returns:
            True if deletion was successful or not needed, False otherwise.
        """
        pass

    @abstractmethod
    async def create_thread(self) -> ThreadObject:
        """
        Creates a new conversation thread.

        Returns:
            The thread object or its unique identifier.
        """
        pass

    @abstractmethod
    async def delete_thread(self, thread_id: str) -> bool:
        """
        Deletes a conversation thread from the backend or local state.

        Returns:
            True if deletion was successful, False otherwise.
        """
        pass

    @abstractmethod
    async def submit_message_to_assistant(
        self, message_content: str, thread_id: str
    ) -> RunObject:
        """
        Submits a user message to the assistant and starts a run.

        Returns:
            A run object (or a simulation of it) representing the execution.
        """
        pass

    @abstractmethod
    async def wait_on_run(self, run: RunObject, thread_id: str) -> RunObject:
        """
        Waits for a given run to complete.

        Returns:
            The completed run object.
        """
        pass

    @abstractmethod
    async def get_response_messages(self, thread_id: str) -> list[MessageObject]:
        """
        Retrieves all messages from a given thread.

        Returns:
            A list of message objects.
        """
        pass

    @abstractmethod
    async def update_assistant_prompt(self, new_prompt: str) -> AssistantObject:
        """
        Updates the system prompt or instructions for the assistant.

        Returns:
            The updated assistant object or its configuration.
        """
        pass

    @abstractmethod
    def get_latest_message_content(
        self, messages: list[MessageObject]
    ) -> Optional[tuple[str, list[Any]]]:
        """
        Extracts the content from the most recent message in a list.

        Returns:
            A tuple containing the message text and any annotations, or None.
        """
        pass

    @abstractmethod
    def save_conversation_to_file(
        self, thread_id: str, output_dir: str
    ) -> None:
        """
        Saves the conversation history of a thread to a file.
        """
        pass