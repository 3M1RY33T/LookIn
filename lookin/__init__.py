"""LookIn package."""

import sys

from cli.__main__ import main

__all__ = ["main", "legacy_main"]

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
