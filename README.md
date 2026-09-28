pip # GPT Assistant (GTA)

Dieses Projekt stellt Python-basierte Clients für die Interaktion mit **OpenAIs GPT- (inkl. GPT-5)** und **Googles Gemini-Modellen (inkl. Gemini 3)** bereit. Es bietet API-Clients für Chat-Vervollständigungen und komplexere assistentenähnliche Interaktionen.

GTA ist modernisiert, um als installierbares Python-Paket (via `pyproject.toml`) genutzt zu werden, was die Integration als Git-Submodul oder Standalone-Bibliothek erleichtert.

## Features

-   **Multi Provider Support**: Einheitliche Schnittstelle für OpenAI (z. B. GPT-5.2, GPT-4o), Google Gemini (z. B. Gemini 3.0 Pro/Flash) und KISSKI/OpenAI-kompatible Modelle.
-   **Modernste APIs**: Nutzt die neue **OpenAI Responses API** (für effizientes Caching und State-Management) und das **Google GenAI SDK v1.0**.
-   **Robuste Retry-Logik**: Automatische Wiederholung bei transienten Fehlern (503, 429, Netzwerkprobleme) mit exponentiellem Backoff, konfigurierbar über `max_retries` und `retry_max_wait`.
-   **OpenAI Assistant Funktionalität**: Lokale Verwaltung von "Virtuellen Assistenten" (Systemanweisungen, Tools, Dateien), die mit der neuen stateless API kompatibel sind.
-   **Gemini Integration**: Volle Unterstützung für Gemini 3 Features (Reasoning, Flash Speed).
-   **KISSKI Integration**: OpenAI-kompatible Chat- und Assistant-Fassade über `https://chat-ai.academiccloud.de/v1`.
-   **Chat-Funktionalität**: Direkte Chat-Interaktionen mit Modellen beider Anbieter.
-   **Datei-Handling**: Automatisierte Injektion von Dateien in den Kontext bei Assistenten-Interaktionen.
-   **Kostenoptimierung**: Automatische Nutzung von OpenAI Prompt Caching (bei unterstützten Modellen).
-   **Silent Logging**: Die Bibliothek loggt nicht eigenmächtig; die kontrollierende Applikation bestimmt, wohin Logs geschrieben werden.

## Voraussetzungen

-   Python 3.10 oder neuer.
-   API-Schlüssel für OpenAI und/oder Google (Google GenAI).

## Setup und Installation

Das Projekt nutzt `pyproject.toml` für das Abhängigkeitsmanagement.

### 1. Repository Klonen
```bash
git clone https://github.com/HisQu/GTA
cd GTA
```

### 2. Virtuelle Umgebung erstellen
```bash
python -m venv .venv
source .venv/bin/activate  # Linux/Mac
# oder
.venv\Scripts\activate     # Windows
```

### 3. Installation (Editable Mode)
Dies ist der empfohlene Weg. Es installiert das Paket `gta` im "Editable"-Modus, sodass Änderungen am Code sofort wirksam werden, und installiert automatisch alle Abhängigkeiten (OpenAI SDK, Google GenAI SDK v1, etc.).

```bash
pip install -e .
```

Für Entwicklung und Tests:

```bash
pip install -e ".[test]"
```

Für KISSKI:

```bash
pip install -e ".[kisski]"
```

### 4. Konfiguration (.env)
Erstellen Sie eine `.env` Datei im **Stammverzeichnis** (`GTA/.env`).

```bash
# Inhalt von .env
OPENAI_API_KEY=sk-proj-...
GOOGLE_API_KEY=AIzaSy...
KISSKI_API_KEY=...
# Optional; Standard ist https://chat-ai.academiccloud.de/v1
KISSKI_BASE_URL=https://chat-ai.academiccloud.de/v1

```

## Verwendung

Nach der Installation können Sie die Clients direkt aus dem `gta` Paket importieren.

### Chat Client (Einfach)
```python
from gta.ChatAPI.chat_api import ChatAPIClient

# OpenAI (z.B. GPT-5 Mini)
client = ChatAPIClient(model="gpt-5-mini", provider="openai", prompt="Sei präzise.")
response = await client.send_message("Erkläre Quantenphysik in einem Satz.")

# Gemini (z.B. Gemini 3 Flash)
g_client = ChatAPIClient(model="models/gemini-flash-latest", provider="google")
response = await g_client.send_message("Hallo Gemini!")

# KISSKI (OpenAI-kompatibel)
k_client = ChatAPIClient(model="qwen3.6-35b-a3b", provider="kisski")
response = await k_client.send_message("Hallo KISSKI!")
```

### Assistant Client (Erweitert)
Der Assistant Client verwaltet Threads und Systemanweisungen.

```python
from gta.AssistantAPI.assistant_api import AssistantAPIClient

# Initialisierung mit explizitem Anbieter und roher Modell-ID
client = AssistantAPIClient(model_name_for_creation="gpt-5.4-pro", provider="openai")

# Assistent konfigurieren (Lokal verwalteter State)
await client.init_assistant(
    name="Mein Coding Helfer", 
    instructions="Du bist ein Experte für Python."
)

# Neuen Thread starten
thread_id = await client.start_new_thread()

# Nachricht senden & auf Antwort warten
await client.start_run("Schreibe ein Hello World in Python.")
await client.wait_for_run_completion()

# Antwort abrufen
antwort = await client.get_latest_response()
print(antwort)

# Aufräumen (Verbindungen schließen)
await client.cleanup_client()
```

### Retry-Konfiguration

Beide Clients (Chat und Assistant) enthalten eine eingebaute, automatische Retry-Logik für transiente API-Fehler (503 Service Unavailable, 429 Rate-Limit / Resource Exhausted, Netzwerkfehler). Diese Logik ist über Konstruktor-Parameter konfigurierbar.

| Parameter | Typ | Standard | Beschreibung |
| :--- | :--- | :--- | :--- |
| `max_retries` | `int` | Chat: `5`, Assistant: `3` | Maximale Gesamtzahl der Versuche (erster Versuch + Wiederholungen). `5` bedeutet: 1 Erstversuch + bis zu 4 Wiederholungen. |
| `retry_max_wait` | `float` | `60.0` | Maximale Wartezeit in Sekunden zwischen zwei Versuchen. |

**Retry-Verhalten nach Fehlertyp:**

| Fehler | Retry? |
| :--- | :--- |
| `503 Service Unavailable` | ✅ Ja (exponential backoff) |
| `429 Rate Limit / Resource Exhausted` | ✅ Ja (exponential backoff) |
| Netzwerkfehler / Connection Error | ✅ Ja |
| `401 Unauthorized` (ungültiger API Key) | ❌ Nein |
| `400 Bad Request` | ❌ Nein |

**Beispiele:**

```python
from gta.ChatAPI.chat_api import ChatAPIClient

# Aggressivere Retry-Konfiguration für instabile Netzwerkumgebungen
client = ChatAPIClient(
    model="models/gemini-flash-latest", provider="google",
    max_retries=8,       # Bis zu 8 Versuche insgesamt
    retry_max_wait=120.0 # Maximal 2 Minuten zwischen Versuchen
)

# Schnell aufgeben (z.B. für interaktive Anwendungen)
client_fast = ChatAPIClient(
    model="gpt4o", provider="openai",
    max_retries=2,       # Nur 1 Wiederholung
    retry_max_wait=5.0   # Maximal 5 Sekunden warten
)
```

```python
from gta.AssistantAPI.assistant_api import AssistantAPIClient

# Robuste Konfiguration für lang laufende Batch-Prozesse
client = AssistantAPIClient(
    model_name_for_creation="models/gemini-pro-latest", provider="google",
    max_retries=5,
    retry_max_wait=90.0
)
```

## Logging

Die GTA-Bibliothek folgt dem **"Silent Library"** Prinzip. Sie erstellt keine eigenen Log-Dateien oder Ordner mehr. Ihre Anwendung (oder Ihr Testskript) muss das Logging konfigurieren.

**Beispiel für die Konfiguration in Ihrer App:**

```python
import logging
import sys

# Konfiguriere das Root-Logging (fängt Logs von gta und Ihrer App)
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("mein_app_log.log", encoding='utf-8'),
        logging.StreamHandler(sys.stdout)
    ]
)

# Optional: GTA-Logs auf INFO lassen, aber App auf DEBUG stellen
logging.getLogger("gta").setLevel(logging.INFO)
```

## Tests

Das Projekt enthält eine umfassende Test-Suite, die den gesamten Lebenszyklus (Erstellung, Chat, Antwort, Cleanup) für verschiedene Modelle prüft.

**Tests ausführen:**
```bash
pip install -e ".[test]"
python -m unittest tests/test_gta_clients.py
```

Dies erstellt einen Log-Ordner unter `logs/test_runs/` und schreibt detaillierte Testprotokolle.

**Verfügbare Modelle prüfen:**
Es gibt Hilfsskripte, um zu sehen, auf welche Modelle Ihr API-Key Zugriff hat:
```bash
python tests/show_available_openai_models.py
python tests/show_available_gemini_models.py
python tests/show_available_kisski_models.py
```

**Assistant-/Chat-Live-Tests aktualisieren:**
Die live getesteten Modelle stehen in `tests/test_gta_clients.py`:

- `OPENAI_CHAT_MODELS` / `OPENAI_ASSISTANT_MODELS`
- `GEMINI_CHAT_MODELS` / `GEMINI_ASSISTANT_MODELS`
- `KISSKI_CHAT_MODELS` / `KISSKI_ASSISTANT_MODELS`

Nach Änderungen an diesen Listen:

```bash
python -m unittest tests/test_gta_clients.py
python -m pytest
```

## KISSKI-Modelle aktualisieren

KISSKI wird über die OpenAI-kompatible AcademicCloud API angesprochen. GTA verwaltet Modellnamen, Aufrufparameter und Capability-Limits in `src/gta/model_definitions.py` und `src/gta/capabilities.py`. Die Live-Verfügbarkeit wird über KISSKI `/v1/models` geprüft.

Nützliche Checks nach einer Modellaktualisierung:

```bash
python tests/show_available_kisski_models.py
python -m pytest tests/test_capabilities_light.py tests/test_kisski_assistant_impl.py
```

## Unterstützte Modelle (Auszug)

Die vollständigen Definitionen finden Sie in `src/gta/model_definitions.py`. Hier sind die wichtigsten Aliases:

### OpenAI (GPT-5 Family & Legacy)
*Neue Modelle unterstützen Prompt Caching (50% Kostenersparnis bei Input).*

| Kurzname | Vollständiger API-Name | Beschreibung |
| :--- | :--- | :--- |
| `gpt5-pro` | `gpt-5.2-pro` | **Flagship**. Maximale Intelligenz, Reasoning. Teuer. |
| `gpt5` | `gpt-5.2` | **Standard**. Beste Balance aus Leistung und Kosten. |
| `gpt5-mini`| `gpt-5-mini` | **Economy**. Schnell, hoher Durchsatz, günstig. |
| `gpt5-nano`| `gpt-5-nano` | **Ultra-Low**. Geringste Latenz, für einfache Tasks. |
| `codex` | `gpt-5.1-codex` | Spezialisiert auf Code & Tech-Doku. |
| `gpt4o` | `gpt-4o` | Zuverlässiges Legacy-Flagship. |
| `o3` | `o3-mini` | Schnelles Reasoning-Modell. |

### Google Gemini (Gemini 3 Family)
*Basiert auf Google GenAI SDK v1.0.*

| Kurzname | Vollständiger API-Name | Beschreibung |
| :--- | :--- | :--- |
| `gemini-pro` | `gemini-3-pro-preview` | **Gemini 3 Pro**. Agentic Workflows, Deep Reasoning. |
| `gemini-flash`| `gemini-3-flash-preview`| **Gemini 3 Flash**. Pro-Level Intelligenz, extrem schnell. |
| `gemini-image`| `gemini-3-pro-image-preview` | **Nano Banana**. State-of-the-Art Bildgenerierung. |
| `gemini-2.5-flash` | `gemini-2.5-flash` | Legacy Flash Modell. |

### KISSKI / AcademicCloud
*OpenAI-kompatible API; Modellmetadaten werden von GTA verwaltet.*

| Kurzname | Vollständiger API-Name | Beschreibung |
| :--- | :--- | :--- |
| `kisski` | `qwen3.6-35b-a3b` | GTA-Standardmodell für KISSKI. |
| `kisski-default` | `qwen3.6-35b-a3b` | Alias für den KISSKI-Standard. |
| `kisski-qwen` | `qwen3.6-35b-a3b` | Qwen Default. |
| `kisski-coder` | `qwen3-coder-next` | Coding-orientiertes Qwen Modell. |
| `kisski-llama` | `meta-llama-3.1-8b-instruct` | Llama 3.1 8B Instruct. |

### Dynamische Modellauswahl

`provider` ist bei beiden Clients erforderlich (`openai`, `google`, `kisski`).
Modell-IDs werden unver?ndert weitergegeben; fr?here Kurzformen entfallen.
Die Schl?ssel werden weiterhin aus den Umgebungsvariablen geladen.

```python
from gta import ChatAPIClient, list_available_models
from dotenv import load_dotenv

load_dotenv()
available = await list_available_models(provider="kisski")
# available["kisski"] als Dropdown anzeigen; die gew?hlte ID ?bernehmen.
selected_model = available["kisski"][0]  # Beispiel: erstes Modell, sofern vorhanden
async with ChatAPIClient(model=selected_model, provider="kisski") as client:
    print(await client.send_message("Hallo!"))
```

`get_model_capabilities(model, provider="kisski")` ben?tigt ebenfalls den Anbieter.
`list_registered_model_capabilities()` fragt jetzt die verf?gbaren Modelle live ab;
`prefer_live=False` betrifft nur deren Metadaten. Unbekannte Limits bleiben `None`.

Ein Fallback wird nicht automatisch ausgewaehlt. API-Nutzer koennen ihn fuer
einen Anbieter explizit konfigurieren:

```python
client = AssistantAPIClient(
    model_name_for_creation="gemini-2.5-pro",
    provider="google",
    fallback_model="gemini-2.5-flash",
)
```

Bei einem HTTP-429 wechselt der Client auf das angegebene Modell. Ohne
`fallback_model` bleibt die zuvor konfigurierte Modellauswahl unveraendert.
Das Fallback-Modell muss zum selben Anbieter gehoeren. Neue Implementierungen
koennen weitere provider-spezifische Umschaltbedingungen ergaenzen.
Die Assistant-Fassade w?hlt keinen automatischen Gemini-Fallback mehr.
