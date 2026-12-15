"""
Opt-in trace of the retrieval pipeline, one line per stage.

Without it an empty result set is the only thing the server says. Which tier of
the abstention gate rejected the question, what the lexical evidence and the
best cosine actually were, whether the cache answered instead of the index, and
whether reranking reordered anything are all invisible — so a retrieval that
found nothing cannot be told apart from a retrieval that was never run.

The trace is a null object unless verbose is on, so call sites report what they
decided without a branch each, and a server started without ``--verbose``
prints exactly what it printed before.

Output goes to stdout rather than through ``logging``: stdout is what the
desktop app reads from its child server process, so a trace line reaches the
app's log panel unchanged and without a client change.

The MCP server is the exception: over stdio, stdout *is* the protocol channel,
and one stray trace line corrupts the client's JSON-RPC stream. It calls
``set_default_stream(sys.stderr)`` at startup.
"""

import time
from contextlib import contextmanager
from typing import Optional

from api.env import getenv

VERBOSE_ENV = "LOOKIN_VERBOSE"
# Pre-0.4 name, still honoured with a deprecation warning.
LEGACY_VERBOSE_ENV = "TENSOR_SERVE_VERBOSE"

# Values accepted for VERBOSE_ENV, so `=true` and `=1` both work.
_TRUTHY = ("1", "true", "yes", "on")

# Where a trace with no explicit stream writes. None means sys.stdout, looked up
# at print time so pytest's capture and stdio redirection are honoured.
_default_stream = None


def set_default_stream(stream) -> None:
    """Send traces without an explicit stream to ``stream`` (None = stdout)."""
    global _default_stream
    _default_stream = stream


def _format(key, value):
    """Render one field: booleans bare, times in ms, scores to four places."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if value is None:
        # Printed, not dropped. "Not configured" and "measured zero" are
        # different facts, and only one of them is a reason to abstain.
        return "None"
    if isinstance(value, float):
        return f"{value:.1f}" if key == "ms" else f"{value:.4f}"
    return str(value)


class NullTrace:
    """The default trace: every step is discarded."""


    def step(self, name, **fields):
        pass

    @contextmanager
    def phase(self, name):
        """
        A timed step. The caller fills the yielded dict as it learns values.

        Yielding the dict rather than taking fields up front is what lets a
        caller report a count it only knows once the call inside the block has
        returned.
        """
        yield {}


class RetrievalTrace:
    """
    Writes ``[retrieval] step=<name> key=value ...`` to stdout.

    One line per ``print`` call, which is atomic enough not to tear, but the
    lines carry no per-request tag: two concurrent requests emit interleaved
    stage sequences. Trace one query at a time when following a confusing
    request; a request id is a follow-up if concurrent tracing matters.
    """


    def __init__(self, stream=None):
        self._stream = stream

    def step(self, name, **fields):
        parts = [f"[retrieval] step={name}"]
        parts.extend(f"{key}={_format(key, value)}" for key, value in fields.items())
        stream = self._stream if self._stream is not None else _default_stream
        print(" ".join(parts), file=stream, flush=True)

    @contextmanager
    def phase(self, name):
        started = time.perf_counter()
        fields = {}
        try:
            yield fields
        finally:
            # In `finally` so a stage that raised still names itself and its
            # elapsed time — that is the line you need when it dies.
            fields["ms"] = (time.perf_counter() - started) * 1000.0
            self.step(name, **fields)


def get_trace(override: Optional[bool] = None):
    """
    The trace for this call: forced by ``override``, else read from the env.

    Read per call rather than cached at import — uvicorn's reloader re-imports
    the app in a child process, and tests flip the variable with monkeypatch.
    """
    if override is True:
        return RetrievalTrace()
    if override is False:
        return NullTrace()
    if getenv(VERBOSE_ENV, LEGACY_VERBOSE_ENV, default="").strip().lower() in _TRUTHY:
        return RetrievalTrace()
    return NullTrace()
