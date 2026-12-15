"""LookIn package."""

import sys

from cli.__main__ import main

__all__ = ["main", "legacy_main", "mcp_main"]

LEGACY_COMMAND_WARNING = (
    "warning: the 'tensor-serve' command is deprecated and will be removed in a "
    "future release; use 'lookin' instead (pip install lookin-mcp)."
)


def legacy_main():
    """Entry point for the deprecated ``tensor-serve`` command.

    The warning goes to stderr so ``tensor-serve mcp`` over stdio keeps stdout
    clean for JSON-RPC.
    """
    print(LEGACY_COMMAND_WARNING, file=sys.stderr)
    main()


def mcp_main():
    """Entry point for the ``lookin-mcp`` command: the same as ``lookin mcp``.

    MCP clients that install from the registry run ``uvx lookin-mcp``, which
    needs an executable named after the package.
    """
    from api.mcp_server import main as run_mcp

    run_mcp(prog="lookin-mcp")
