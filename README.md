# GPT Assistant (GTA)

Dieses Projekt stellt Python-basierte Clients für die Interaktion mit **OpenAIs GPT- (inkl. GPT-5)** und **Googles Gemini-Modellen (inkl. Gemini 3)** bereit. Es bietet API-Clients für Chat-Vervollständigungen und komplexere assistentenähnliche Interaktionen.

GTA ist modernisiert, um als installierbares Python-Paket (via `pyproject.toml`) genutzt zu werden, was die Integration als Git-Submodul oder Standalone-Bibliothek erleichtert.

## Features

-   **Dual Provider Support**: Einheitliche Schnittstelle für OpenAI (z. B. GPT-5.2, GPT-4o) und Google Gemini (z. B. Gemini 3.0 Pro/Flash).
-   **Modernste APIs**: Nutzt die neue **OpenAI Responses API** (für effizientes Caching und State-Management) und das **Google GenAI SDK v1.0**.
-   **OpenAI Assistant Funktionalität**: Lokale Verwaltung von "Virtuellen Assistenten" (Systemanweisungen, Tools, Dateien), die mit der neuen stateless API kompatibel sind.
-   **Gemini Integration**: Volle Unterstützung für Gemini 3 Features (Reasoning, Flash Speed).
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

### 4. Konfiguration (.env)
Erstellen Sie eine `.env` Datei im **Stammverzeichnis** (`GTA/.env`).

```bash
# Inhalt von .env
OPENAI_API_KEY=sk-proj-...
GOOGLE_API_KEY=AIzaSy...
```

## Verwendung

Nach der Installation können Sie die Clients direkt aus dem `gta` Paket importieren.

### Chat Client (Einfach)
```python
from gta.ChatAPI.chat_api import ChatAPIClient

# OpenAI (z.B. GPT-5 Mini)
client = ChatAPIClient(model="gpt5-mini", prompt="Sei präzise.")
response = await client.send_message("Erkläre Quantenphysik in einem Satz.")

# Gemini (z.B. Gemini 3 Flash)
g_client = ChatAPIClient(model="gemini-flash")
response = await g_client.send_message("Hallo Gemini!")
```

### Assistant Client (Erweitert)
Der Assistant Client verwaltet Threads und Systemanweisungen.

```python
from gta.AssistantAPI.assistant_api import AssistantAPIClient

# Initialisierung (Modellnamen werden automatisch aufgelöst)
client = AssistantAPIClient(model_name_for_creation="gpt5-pro")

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
python -m unittest tests/test_gta_clients.py
```

Dies erstellt einen Log-Ordner unter `logs/test_runs/` und schreibt detaillierte Testprotokolle.

**Verfügbare Modelle prüfen:**
Es gibt Hilfsskripte, um zu sehen, auf welche Modelle Ihr API-Key Zugriff hat:
```bash
python tests/show_available_openai_models.py
python tests/show_available_gemini_models.py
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
| `gemini-2.5-pro`   | `gemini-2.5-pro`   | Legacy Pro Modell.   |

---

## Model Capabilities API (Source of Truth für Token-Limits)

GTA ist die **zentrale Source of Truth** für Context-Window- und Token-Limits aller registrierten Modelle.
Consumer wie OPA oder datamodel-workflow sollen **keine eigenen hardcoded Maps** mehr pflegen, sondern diese API nutzen.

### Datenmodell

```python
@dataclass
class ModelCapabilities:
    model_name: str                    # Vollständiger API-Name
    context_window_tokens: int | None  # Max. Input-Token
    max_output_tokens: int | None      # Max. Output-Token
    supports_tools: bool | None        # Tool/Function Calling unterstützt?
    source: Literal[
        "provider_live",    # Live-Abfrage bei Provider erfolgreich
        "provider_static",  # GTA-gepflegte statische Tabelle
        "gta_fallback",     # Unbekanntes Modell – sichere Minimalwerte
    ]
    fetched_at: datetime               # UTC-Zeitstempel
    ttl_seconds: int                   # Cache-Lebenszeit
```

### Einzelnes Modell abfragen

```python
import asyncio
from gta import get_model_capabilities

async def main():
    # Kurzname oder vollständiger API-Name, beides möglich
    caps = await get_model_capabilities("gemini-2.5-pro")
    print(caps.context_window_tokens)   # 2000000
    print(caps.max_output_tokens)       # 65536
    print(caps.source)                  # "provider_live" oder "provider_static"

    # Budget-Prüfung: warnt automatisch per logging.WARNING wenn zu knapp
    caps.warn_if_exceeds(1_800_000, label="system + history")

asyncio.run(main())
```

### Alle Modelle auf einmal abfragen (für Capabilities-Tabelle)

```python
import asyncio
from gta import list_model_capabilities

async def build_limits_table():
    all_caps = await list_model_capabilities()
    for c in all_caps:
        print(f"{c.model_name:45s}  ctx={c.context_window_tokens:>10}  out={c.max_output_tokens:>7}  src={c.source}")

asyncio.run(build_limits_table())
```

### Über `AssistantAPIClient` (wenn bereits ein Client existiert)

```python
from gta import AssistantAPIClient

client = AssistantAPIClient(model_name_for_creation="gemini-2.5-flash")

# Capabilities des eigenen Modells
caps = await client.get_model_capabilities()

# Capabilities eines anderen Modells
caps_pro = await client.get_model_capabilities("gemini-2.5-pro")

# Alle Modelle
all_caps = await client.list_model_capabilities()
```

### Cache-Verhalten

| Parameter | Beschreibung |
|:---|:---|
| `refresh=False` (Default) | Cache-Eintrag wird genutzt, solange er nicht abgelaufen ist |
| `refresh=True` | Cache wird ignoriert, frischer Fetch wird erzwungen |
| `ttl_seconds=21600` (Default 6h) | Lebensdauer des Cache-Eintrags |

Der Cache ist **thread-safe** und **in-memory** (kein Redis/Disk). Er wird pro Prozess gehalten.

### Fallback-Strategie und Warnungen

Für **Gemini**-Modelle versucht GTA zunächst eine Live-Abfrage bei der Google API (`provider_live`).
Schlägt diese fehl (kein API-Key, Netzwerkfehler), wird die statische Tabelle in `capabilities.py` genutzt (`provider_static`).

Für **OpenAI**-Modelle gibt es keine öffentliche Limits-API; GTA nutzt immer `provider_static`.

Ist ein Modell weder in der statischen Tabelle noch im GTA-Registry bekannt, wird ein **WARNING** geloggt und ein sicherer Minimalwert zurückgegeben (`gta_fallback`, 8 192 context / 2 048 output).

```
WARNING gta.capabilities – Model 'unknown-model-xyz' is not in GTA's static limits table.
Returning gta_fallback values (context_window=8192, max_output=2048).
Add an entry to _STATIC_LIMITS in capabilities.py for accurate budgeting.
```

Budget-Überschreitungen werden ebenfalls per WARNING geloggt:

```
WARNING gta.capabilities – Token budget exceeded for model 'models/gemini-2.5-pro':
system + history uses 2100000 tokens but the context window is only 2000000 tokens
(100000 over limit, source='provider_static').
Consider trimming history or switching to a larger-context model.
```

### Bekannte Limits (Auszug)

| Modell | Context Window | Max Output | Tools |
|:---|---:|---:|:---:|
| `models/gemini-2.5-pro` | 2 000 000 | 65 536 | ✓ |
| `models/gemini-2.5-flash` | 1 000 000 | 65 536 | ✓ |
| `models/gemini-3-pro-preview` | 1 000 000 | 65 536 | ✓ |
| `models/gemini-3-flash-preview` | 1 000 000 | 65 536 | ✓ |
| `gpt-5.2-pro` | 1 000 000 | 128 000 | ✓ |
| `gpt-5.2` | 512 000 | 64 000 | ✓ |
| `gpt-4o` | 128 000 | 16 384 | ✓ |
| `o3-mini` | 200 000 | 100 000 | ✓ |

Die vollständige Tabelle befindet sich in `src/gta/capabilities.py` → `_STATIC_LIMITS`.