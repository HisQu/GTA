# Chat Assistant API Project (GTA)
This project provides a Python-based client for interacting with OpenAI's Chat API. It includes two main scripts for sending messages to a conversational AI and managing the conversation history.

## Features
- **Asynchronous API Client** for interacting with OpenAI's Chat API using ```AsyncOpenAI```.
- **Assistant Management**: Create, update, and interact with assistants.
- **Conversation Management**: Save and print conversation history.
- **File Upload Support** for enabling tools and configurations.
- **Error Handling** with exponential backoff for rate-limited requests.

## Prerequisites
- Python 3.9 or newer.
- OpenAI API key (add it to a ```.env``` file in the root directory).

## Installation
### Using Poetry
1. Install Poetry if it's not already installed and follow the [Poetry installation guide](https://python-poetry.org/docs/#installation).
2. Clone the repository and navigate to the project directory.
   ```bash
   git clone https://gitlab.com/mephisto-jena/gta.git
   cd GTA
   ```
3. Install the project dependencies using Poetry.
   ```bash
   poetry install
   ```
4. Activate the virtual environment.
   ```bash
   poetry shell
   ```
5. Create a ```.env``` file in the root directory and add your OpenAI API key.
    ```bash
    OPENAI_API_KEY=your_openai_api_key
    ```
6. Run the chat client script.
    ```bash
    cd ChatAPI
    python chat_api.py
    ```
   Run the assistant client script in the poetry shell.
    ```bash
    cd AssistantAPI
    python assistant_api.py
    ```

### Using Pip
1. Clone the repository and navigate to the project directory.
   ```bash
   git clone https://gitlab.com/mephisto-jena/gta.git
   cd GTA
   ```
2. Create and activate a virtual environment.
   ```bash
   python -m venv venv
   source venv/bin/activate
   ```
3. Install the project dependencies using Pip.
   ```bash
    pip install -r requirements.txt
    ```
4. Create a ```.env``` file in the root directory and add your OpenAI API key.
    ```bash
    OPENAI_API_KEY=your_openai_api_key
    ```
5. Run the chat client script.
    ```bash
    cd ChatAPI
    python chat_api.py
    ```
    Run the assistant client script.
    ```bash
    cd AssistantAPI
    python assistant_api.py
    ```

## Scripts Overview 
### 1. ```chat_api.py```
This script initializes a ```ChatAPIClient```, sends user messages to the assistant, retrieves responses, and manages conversation history.
**Usage**:
```bash
cd ChatAPI
python chat_api.py
```

### 2. ```assistant_api.py```
This script provides advanced functionalities for managing OpenAI assistants, including creating assistants, starting conversation threads, uploading files, and updating assistants.

**Features**
- **Assistant Creation**: Initialize a new assistant with a name, instructions, and model.
- **Thread Management**: Start and retrieve threads to structure conversations.
- **File Uploading**: Upload files to the assistant to expand its knowledge or tools.
- **Conversation Handling**: Send messages to the assistant and retrieve responses.

**Usage**:
```bash
cd AssistantAPI
python assistant_api.py
```

## Configuration
### Environment Variables
The project requires an OpenAI API key. Create a ```.env``` file in the root directory with the following content:
```bash
OPENAI_API_KEY=your_openai_api_key
```
The usage of the ```assistant_api.py``` script requires additional environment variables for assistant retrieval and management:
```bash
ASSISTANT_ID=your_assistant_id
```
If you don't have an assistant ID, you can create a new assistant using the script. Then the assistant ID will be set directly in the script and saved in the ```.env``` file.

### Logging

Logs are saved in the ```logs``` directory with timestamps for debugging.

### Saved Conversations

Conversations are stored as JSON files in the ```conversations``` directory.

## Dependencies
- [OpenAI API](https://beta.openai.com/docs/api-reference/introduction): OpenAI's API for interacting with conversational models.
- [Python-dotenv](https://pypi.org/project/python-dotenv/): For loading environment variables from a ```.env``` file.
- [backoff](https://pypi.org/project/backoff/): For handling rate-limited requests with exponential backoff.
- [asyncio](https://docs.python.org/3/library/asyncio.html): For asynchronous API requests and event loops.
