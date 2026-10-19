"""``gta schema export <dir>``: JSON Schema for every stdio request, response and event.

``contract.json`` indexes the methods, notifications, error codes and reserved
namespaces; each referenced ``*.schema.json`` is a self-contained JSON Schema
(draft 2020-12, as Pydantic emits it). Params are exported in validation mode
(what GTA accepts), results in serialization mode (what GTA sends).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

from pydantic import TypeAdapter

from gta.completion.events import CompletionEvent
from gta.completion.models import ContractModel

from . import contract

SCHEMA_DIALECT = "https://json-schema.org/draft/2020-12/schema"
SchemaMode = Literal["validation", "serialization"]


def _schema(model: type[ContractModel] | TypeAdapter[Any], name: str, mode: SchemaMode) -> dict[str, Any]:
    body = (model.json_schema(mode=mode) if isinstance(model, TypeAdapter)
            else model.model_json_schema(mode=mode))
    return {"$schema": SCHEMA_DIALECT, "$id": f"gta-contract/{contract.CONTRACT_VERSION}/{name}.schema.json",
            **body, "title": name}


def contract_schemas() -> dict[str, dict[str, Any]]:
    """File name -> JSON document, for the whole versioned contract."""
    files: dict[str, dict[str, Any]] = {}
    methods: dict[str, dict[str, str | None]] = {}

    def add(model: type[ContractModel], mode: SchemaMode) -> str:
        name = f"{model.__name__}.{'params' if mode == 'validation' else 'result'}"
        files[f"{name}.schema.json"] = _schema(model, name, mode)
        return f"{name}.schema.json"

    for method, (params, result) in contract.METHODS.items():
        methods[method] = {"params": add(params, "validation"),
                           "result": add(result, "serialization") if result is not None else None}
    notifications = {method: add(params, "serialization") for method, params in contract.NOTIFICATIONS.items()}
    files["CompletionEvent.schema.json"] = _schema(TypeAdapter(CompletionEvent), "CompletionEvent", "serialization")
    files["ErrorData.schema.json"] = _schema(contract.ErrorData, "ErrorData", "serialization")
    files["contract.json"] = {
        "contract_version": contract.CONTRACT_VERSION,
        "protocol": {"jsonrpc": contract.JSONRPC_VERSION, "framing": "newline-delimited JSON over stdio"},
        "methods": methods,
        "notifications": notifications,
        "events": "CompletionEvent.schema.json",
        "error_data": "ErrorData.schema.json",
        "error_codes": {
            "parse_error": contract.PARSE_ERROR, "invalid_request": contract.INVALID_REQUEST,
            "method_not_found": contract.METHOD_NOT_FOUND, "invalid_params": contract.INVALID_PARAMS,
            "internal_error": contract.INTERNAL_ERROR, "provider_error": contract.PROVIDER_ERROR,
            "not_initialized": contract.NOT_INITIALIZED, "request_cancelled": contract.REQUEST_CANCELLED,
        },
        "reserved": [namespace.to_dict() for namespace in contract.RESERVED_NAMESPACES],
    }
    return files


def export_schemas(folder: Path) -> list[Path]:
    folder.mkdir(parents=True, exist_ok=True)
    written = []
    for name, document in sorted(contract_schemas().items()):
        path = folder / name
        path.write_text(json.dumps(document, indent=2, sort_keys=False, ensure_ascii=False) + "\n",
                        encoding="utf-8", newline="\n")
        written.append(path)
    return written
