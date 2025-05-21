# GPT Assistant (GTA)
Dieses Projekt stellt Python-basierte Clients für die Interaktion mit **OpenAIs GPT- und Googles Gemini-Modellen** bereit. Es bietet API-Clients für Chat-Vervollständigungen und komplexere assistentenähnliche Interaktionen.

GTA ist primär dafür gedacht, als Git-Submodul in übergeordnete Projekte integriert zu werden.

## Features
- **Dual Provider Support**: Einheitliche Schnittstelle für OpenAI (z. B. GPT-4o) und Google Gemini (z. B. Gemini 1.5 Pro) Modelle.
- **Asynchrone API-Clients** für effiziente Kommunikation.
- **OpenAI Assistant Funktionalität**: Vollständige Verwaltung von OpenAI Assistants (Erstellung, Threads, Runs, Dateien).
- **Gemini "Assistant" Simulation**: Konfiguration von Gemini-Modellen mit Systemanweisungen und Konversationsmanagement für assistentenähnliches Verhalten.
- **Chat-Funktionalität**: Direkte Chat-Interaktionen mit Modellen beider Anbieter.
- **Datei-Uploads**: Unterstützung für dateibasierte Interaktionen mit OpenAI Assistants und Gemini-Modellen.
- **Robuste Fehlerbehandlung** inklusive exponentiellem Backoff.
- **Konversationsmanagement**: Speichern und Laden von Gesprächsverläufen.

## Voraussetzungen
- Python 3.9 oder neuer.
- API-Schlüssel für OpenAI und/oder Google (generiert z.B. über Google AI Studio).

## Setup und Installation

### Als Git-Submodul (empfohlen)
1.  Fügen Sie GTA als Submodul zu Ihrem Projekt hinzu:
    ```bash
    git submodule add https://github.com/HisQu/GTA pfad/zu/gta_submodul
    git submodule update --init --recursive
    ```
2.  Stellen Sie sicher, dass die Abhängigkeiten aus `pfad/zu/gta_submodul/requirements.txt` in Ihrer Hauptumgebung installiert sind. Dies kann durch Aufnahme in die `requirements.txt` Ihres Hauptprojekts oder durch separate Installation geschehen:
    ```bash
    pip install -r pfad/zu/gta_submodul/requirements.txt
    ```
3.  Konfigurieren Sie die `.env`-Dateien wie im Abschnitt "Konfiguration" beschrieben.

### Für eigenständige Entwicklung/Tests von GTA
1.  Klonen Sie das Repository:
    ```bash
    git clone https://github.com/HisQu/GTA
    cd GTA
    ```
2.  Erstellen und aktivieren Sie eine virtuelle Umgebung:
    ```bash
    python -m venv .venv
    source .venv/bin/activate  # Unter Windows: .venv\Scripts\activate
    ```
3.  Installieren Sie die Abhängigkeiten:
    ```bash
    pip install -r requirements.txt
    ```
4.  Konfigurieren Sie die `.env`-Dateien wie im Abschnitt "Konfiguration" beschrieben.

## Skriptübersicht
Die Kernfunktionalität wird über zwei Haupt-API-Clients bereitgestellt, die sich in den Verzeichnissen `ChatAPI/` und `AssistantAPI/` befinden. Die Initialisierung dieser Clients mit spezifischen Modellnamen (z. B. "gpt-4o", "gemeni-1.5-pro") bestimmt, ob OpenAI- oder Google Gemini-Backends verwendet werden.

-   **`ChatAPI/chat_api.py`**: Für direkte Chat-Interaktionen.
-   **`AssistantAPI/assistant_api.py`**: Für komplexere, assistentenähnliche Interaktionen (OpenAI Assistants oder simulierte Gemini "Assistants").

Beispielaufrufe (aus dem GTA-Stammverzeichnis, nachdem die Clients in einem übergeordneten Projekt importiert oder für Tests direkt ausgeführt werden):
```python
# Beispiel: Verwendung des ChatAPIClient
from ChatAPI.chat_api import ChatAPIClient
# client = ChatAPIClient(model="gpt-4o") # oder "gemeni-1.5-pro"

# Beispiel: Verwendung des AssistantAPIClient
from AssistantAPI.assistant_api import AssistantAPIClient
# assistant_client = AssistantAPIClient(model_name_for_creation="gpt-4o")
```
*Passen Sie die `main`-Funktionen in den jeweiligen Skripten an, um verschiedene Modelle für Tests auszuwählen, wenn Sie die Skripte direkt ausführen.*

## Konfiguration
### API-Schlüssel in `.env`-Dateien
API-Schlüssel werden in `.env`-Dateien innerhalb der jeweiligen Client-Verzeichnisse erwartet:
-   `ChatAPI/.env`
-   `AssistantAPI/.env`

Erstellen Sie diese Dateien mit folgendem Inhalt (füllen Sie Ihre Schlüssel ein):
```# Inhalt für .env Dateien
# Für OpenAI-Modelle
OPENAI_API_KEY=your_openai_api_key

# Für Google Gemini-Modelle
GOOGLE_API_KEY=your_google_ai_studio_api_key

# Optional für AssistantAPI/.env bei Verwendung von OpenAI:
# ASSISTANT_ID=asst_your_openai_assistant_id
```
Wenn für OpenAI keine `ASSISTANT_ID` bereitgestellt wird, kann `AssistantAPI/assistant_api.py` einen neuen Assistenten erstellen und dessen ID in `AssistantAPI/.env` speichern.

### Modellauswahl
Die Auswahl des Modells (und damit des Anbieters) erfolgt bei der Instanziierung der API-Clients. Kurznamen werden automatisch aufgelöst. Eine Liste unterstützter Modelle finden Sie in `model_definitions.py`.

### Logging und gespeicherte Konversationen
-   **Logs**: Werden in `logs`-Unterverzeichnissen innerhalb von `ChatAPI/` und `AssistantAPI/` gespeichert.
-   **Konversationen**: Werden als JSON-Dateien in `conversations`-Unterverzeichnissen gespeichert.

## Abhängigkeiten
Alle notwendigen Pakete sind in `requirements.txt` aufgelistet. Hauptabhängigkeiten sind:
-   `openai` (für OpenAI API)
-   `google-generativeai` (für Google Gemini API)
-   `python-dotenv` (für Umgebungsvariablen)
-   `backoff` (für Wiederholungslogik bei API-Anfragen)


## Unterstützte Modelle
Die folgenden Modelle werden derzeit unterstützt und können bei der Client-Initialisierung entweder über ihren Kurznamen oder den vollständigen Namen angegeben werden. Die vollständigen Namen sind die, die intern an die jeweiligen APIs weitergegeben werden.

### OpenAI
**Kurznamen (Beispiele) & zugehörige vollständige Modellnamen:**
-   `o3-mini` oder `o3-mini-latest` -> `o3-mini-2025-01-31`
-   `gpt-4o` -> `gpt-4o-2024-08-06`
-   `gpt-4.1` -> `gpt-4.1-2025-04-14`
-   `4.1-nano` oder `4.1-nano-latest` -> `4.1-nano-latest`

**Vollständige Modellnamen direkt verwendbar:**
-   `o3-mini-2025-01-31`
-   `gpt-4o-2024-08-06`
-   `gpt-4.1-2025-04-14`
-   `4.1-nano-latest`

### Google Gemini
**Kurznamen (Beispiele) & zugehörige vollständige Modellnamen (API-Format):**
-   `gemeni-2.5-flash` -> `models/gemini-2.5-flash-preview-05-20`
-   `gemeni-2.5-pro` -> `models/gemini-2.5-pro-preview-05-06`

**Vollständige Modellnamen direkt verwendbar (Kurzform ohne `models/` Präfix wird auch aufgelöst):**
-   `gemini-2.5-flash-preview-05-20` (wird zu `models/gemini-2.5-flash-preview-05-20`)
-   `gemini-2.5-pro-preview-05-06` (wird zu `models/gemini-2.5-pro-preview-05-06`)

*Hinweis: Die Verfügbarkeit der Modelle hängt von Ihrem API-Zugang beim jeweiligen Anbieter ab. Die genaue Liste und Auflösungslogik finden Sie in der Datei `model_definitions.py`.*