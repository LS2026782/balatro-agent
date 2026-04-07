"""Backward-compatible re-exports from the Joker handler registry.

The registry implementation has been consolidated into
``balatro.engine.jokers`` to eliminate the circular dependency that
previously existed between these two modules.  This facade preserves
backward compatibility for existing imports.

See AUDIT_REMEDIATION_GUIDE.md § "Circular Dependencies in the Joker
Resolution Chain".
"""

from balatro.engine.jokers import (  # noqa: F401
    JOKER_HANDLERS,
    JokerHandler,
    create_joker_handler,
    register_joker,
)

__all__ = [
    "JOKER_HANDLERS",
    "JokerHandler",
    "create_joker_handler",
    "register_joker",
]
