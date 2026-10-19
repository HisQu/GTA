"""The ``gta`` command: ``gta serve --stdio`` and ``gta schema export <dir>``."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="gta", description="GTA, the LLM provider layer.")
    commands = parser.add_subparsers(dest="command", required=True)
    serve = commands.add_parser("serve", help="Serve the completion contract to a non-Python caller.")
    serve.add_argument("--stdio", action="store_true", required=True,
                       help="JSON-RPC 2.0, newline-delimited JSON on stdin and stdout.")
    serve.add_argument("--cache-dir", type=Path, default=None,
                       help="Folder for the capability cache; discovery and probes need it.")
    schema = commands.add_parser("schema", help="Contract schemas.")
    schema_commands = schema.add_subparsers(dest="schema_command", required=True)
    export = schema_commands.add_parser("export", help="Write JSON Schema for the stdio contract.")
    export.add_argument("folder", type=Path)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    arguments = _parser().parse_args(argv)
    if arguments.command == "serve":
        from gta.serve.server import run_stdio

        return run_stdio(cache_dir=arguments.cache_dir)
    from gta.serve.schema import export_schemas

    for path in export_schemas(arguments.folder):
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
