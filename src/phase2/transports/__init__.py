"""Governed network transports (R22-5B1, user decision D-U3).

Real network transport lives HERE and never inside ``src/phase2/providers/``.

That separation is the point, not a filing convention. The provider package
carries an AST-scanned invariant that no module in it may import an HTTP
library, a socket, ``subprocess`` or ``os``
(``tests/phase2/test_v2_provider_scaffold.py``). If the OpenAI transport lived
in that package, closing the network seam would have required weakening the
invariant that keeps every OTHER provider module unable to reach the network or
the environment. Keeping the transport outside preserves both properties at
once: the provider package still cannot touch the network or a credential, and
a real dispatch path still exists -- reachable only by explicit injection.

Nothing in this package performs I/O at import time.
"""
from __future__ import annotations

__all__ = ["openai_chat_completions", "governed"]
