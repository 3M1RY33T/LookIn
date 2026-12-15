"""Environment variables under the LookIn names, with the pre-0.4 names as fallbacks.

Tensor Serve was renamed LookIn in 0.4.0. Its ``TENSOR_*`` / ``TENSOR_SERVE_*``
variables still work, but a deprecation warning names the replacement.
"""

import os
import warnings
from typing import Optional


def getenv(new: str, *old: str, default: Optional[str] = None) -> Optional[str]:
    """Return ``$new``, else the first set legacy name in ``old``, else ``default``.

    A legacy hit emits a FutureWarning (shown by default, once per call site and
    name) on stderr, so stdio transports keep stdout clean.
    """
    value = os.environ.get(new)
    if value is not None:
        return value
    for name in old:
        value = os.environ.get(name)
        if value is not None:
            warnings.warn(
                f"{name} is deprecated since LookIn 0.4.0; set {new} instead.",
                FutureWarning,
                stacklevel=2,
            )
            return value
    return default
